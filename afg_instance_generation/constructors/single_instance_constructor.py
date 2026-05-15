"""Entry point for constructing a single baseline Afghanistan case study instance.

Instance construction proceeds in five sequential stages, each writing one or more files to the instance output directory:

1. Customers  – affected individuals are sampled from population raster data and  aggregated into 1 km² customer nodes
                with HEB demands (<inst_name>_customers.csv)
2. Facilities – helicopter landing site candidates are identified from terrain data, filtered against the road network,
                clustered, and reduced to a representative subset; coverage relationships are stored alongside
                (<inst_name>_coverings.json, <inst_name>_facilities.csv)
3. Depots     – airports and heliports within the specified distance range are selected as helicopter departure points;
                depots that are not the closest depot for any facility node are removed due to suboptimality
                (<inst_name>_depots.csv)
4. Costs      – haversine routing costs and road-network-based covering costs are computed and written to disk
                (<inst_name>_costs.json, <inst_name>_distances.json, <inst_name>_covering_costs.json, <inst_name>_covering_dists.json)
5. General    – instance-level parameters (fleet size, vehicle capacity, route-length limit, etc.) are written to a single
                summary file (<inst_name>_general.json)

This script constructs the baseline instance only. All other instances in the set are derived from the baseline by
instance_set_constructor.batch_create_instances(), which reads the baseline files and adjusts them according to the
desired parameter combination (e.g., different beneficiary scaling factors, covering durations, or fleet sizes) without
re-running the expensive terrain and road-network computations.
Note that, due to this simplification, this script can not be used to construct instances with a service threshold !=
maximum covering duration.
"""

import os
import shutil

from afg_instance_generation.constructors.cost_dist_constructor import construct_cost_and_dist_json
from afg_instance_generation.constructors.customer_constructor import construct_customer_dict
from afg_instance_generation.constructors.depot_constructor import construct_depot_dict
from afg_instance_generation.constructors.facility_constructor import construct_facility_dict
from afg_instance_generation.constructors.general_constructor import construct_general_dict
from afg_instance_generation.utils.visualizations import create_map


def create_instance(base_path, version, rng, demand_in_kg, province_whitelist,
                    max_covering_distance, min_cover_cnt, facil_capacity, aircraft_capacity,
                    p, aircraft_range, event_name, out_path, road_dist_inflation_factor,
                    ground_speed, max_covering_duration, elevation_grid, lat_grid, lng_grid,
                    forbidden_grid, max_snapping_dist, dist_to_forbidden_terrain,
                    dist_to_water_terrain, min_slope_threshold, max_slope_threshold,
                    max_elevation, curvature_threshold, cluster_cnt, reps_per_cluster,
                    province_string, no_vehicles, household_size, visualize_results,
                    inst_name, landing_site_size, nearby_facils_dur_threshold,
                    min_depot_dist, max_depot_dist):
    """Construct a single baseline Afghanistan case study instance and write all output  files to disk.

    See the module docstring for an overview of the five construction stages and the files each stage produces.
    All output files are written to <out_path>/<version>/<inst_name>/.
    If that directory already contains files, the user is prompted to confirm whether to wipe it before proceeding.

    Parameters
    ----------
    base_path : str
        Root directory of the Afghanistan input data
    version : str
        Version label used as an intermediate subdirectory in the output path
    rng : np.random.Generator
        Seeded random generator; passed through to customer sampling for reproducibility
    demand_in_kg : float
        Daily HEB demand per individual in kg
    province_whitelist : list
        Province names to include in the instance
    max_covering_distance : float
        Maximum road-network distance in km for facility-customer coverings
    min_cover_cnt : int
        Minimum number of facilities each customer must be coverable by
    facil_capacity : float
        Maximum capacity in kg for a single landing site
    aircraft_capacity : float
        Maximum payload in kg for a single helicopter
    p : int
        Maximum number of facility stops per helicopter route
    aircraft_range : float
        Maximum helicopter range in km per route
    event_name : str
        Disaster event name as it appears in the affected-individuals CSV
    out_path : str
        Root output directory; instance files are written under <out_path>/<version>/<inst_name>/
    road_dist_inflation_factor : float
        Factor applied to road distances to account for non-straight ground travel
    ground_speed : float
        Ground travel speed in km/h
    max_covering_duration : float
        Maximum ground travel duration in hours for a customer to reach a landing site
    elevation_grid : np.ndarray
        2-D array of elevation values in metres
    lat_grid : np.ndarray
        1-D array of latitudes corresponding to elevation_grid rows
    lng_grid : np.ndarray
        1-D array of longitudes corresponding to elevation_grid columns
    forbidden_grid : np.ndarray
        Boolean 2-D mask; True where terrain is unsuitable for landing
    max_snapping_dist : float
        Maximum road-network snapping distance in metres for facility candidates
    dist_to_forbidden_terrain : int
        Minimum cell distance a candidate must maintain from any forbidden terrain cell (1 cell = 1arcsec ~ 33m)
    dist_to_water_terrain : int
        Minimum cell distance a candidate must maintain from any water body cell (1 cell = 1arcsec ~ 33m)
    min_slope_threshold : float
        Slope (%) below which a candidate passes the slope check unconditionally
    max_slope_threshold : float
        Slope (%) above which a candidate is also accepted (values between the two thresholds are rejected; values above
        max_slope_threshold pass due to unreliable data)
    max_elevation : float
        Maximum elevation in metres for helicopter operability
    curvature_threshold : float
        Local curvature below which a cell is classified as flood-prone and rejected
    cluster_cnt : int
        Number of KMeans clusters for facility selection
    reps_per_cluster : int
        Number of representative facilities selected per KMeans cluster
    province_string : str
        Province identifier used to locate the preprocessed road network .npz file
    no_vehicles : int
        Maximum fleet size (number of helicopters) for the instance
    household_size : int
        Number of individuals per household; used to compute covering cost weights
    visualize_results : bool
        If True, generate an interactive Folium map of the final instance
    inst_name : str
        Instance name; used as a filename prefix for all output files
    landing_site_size : int
        Edge length in grid cells of the submatrix used to assess landing site suitability
    nearby_facils_dur_threshold : float
        Ground travel duration threshold in hours below which two facilities are
        considered redundant and one is removed
    min_depot_dist : float
        Minimum haversine distance in km from a depot candidate to the nearest customer
    max_depot_dist : float
        Maximum haversine distance in km from a depot candidate to the nearest customer
    """
    # 0. Set up the output directory; prompt the user before overwriting any existing files
    to_path = f"{out_path}/{version}/{inst_name}"
    os.makedirs(to_path, exist_ok=True)

    if os.listdir(to_path):
        while True:
            response = input("Target directory is not empty. Wipe contents and rebuild from scratch? (y/n): ").strip().lower()
            if response in {"y", "n"}:
                break
            print("Invalid input. Please enter 'y' or 'n'.")
        if response == "y":
            shutil.rmtree(to_path)
            os.makedirs(to_path)
            print("Target directory wiped. Building instance from scratch.")
        else:
            print("Wipe aborted. Resuming with existing contents.")

    # 1. Customers: sample affected individuals and aggregate into customer nodes
    print("=" * 70)
    print("Stage 1/5: constructing customer nodes...")
    print("=" * 70)
    customer_df, district_whitelist = construct_customer_dict(base_path, rng, province_whitelist, event_name, demand_in_kg,
                                                              to_path, inst_name)

    # 2. Facilities: identify and select landing site candidates, compute coverings
    print("=" * 70)
    print("Stage 2/5: constructing facility nodes and coverage relationships...")
    print("=" * 70)
    facility_df, coverings, precomputed_dists = construct_facility_dict(base_path, to_path, inst_name, customer_df,
                                                                        min_cover_cnt, max_covering_distance,
                                                                        facil_capacity, district_whitelist, max_covering_duration,
                                                                        road_dist_inflation_factor, elevation_grid, lat_grid,
                                                                        lng_grid, forbidden_grid, max_snapping_dist,
                                                                        dist_to_forbidden_terrain, dist_to_water_terrain,
                                                                        min_slope_threshold, max_slope_threshold, max_elevation,
                                                                        curvature_threshold, cluster_cnt, reps_per_cluster,
                                                                        province_string, ground_speed, landing_site_size,
                                                                        nearby_facils_dur_threshold)

    # 3. Depots: select airports and heliports within the specified distance range
    print("=" * 70)
    print("Stage 3/5: constructing depot nodes...")
    print("=" * 70)
    depot_df = construct_depot_dict(base_path, customer_df, facility_df, min_depot_dist, max_depot_dist, to_path, inst_name)

    # 4. Costs: compute routing and covering costs and distances, write JSON files
    print("=" * 70)
    print("Stage 4/5: computing costs and distances...")
    print("=" * 70)
    construct_cost_and_dist_json(to_path, inst_name, facility_df, depot_df, customer_df, base_path,coverings, precomputed_dists,
                                 province_string, household_size, max_covering_distance)

    # 5. General: write instance-level parameters to a summary JSON
    print("=" * 70)
    print("Stage 5/5: writing general instance parameters...")
    print("=" * 70)
    construct_general_dict( depot_df, facility_df, aircraft_capacity, aircraft_range, road_dist_inflation_factor,
                            household_size, p, no_vehicles, ground_speed, max_covering_duration, facil_capacity, to_path, inst_name)

    # 6. Optional: render an interactive map of the final instance
    if visualize_results:
        district_names = list(customer_df["District"].unique())
        create_map(customer_df, to_path, "Customers and facilities post-removal",facility_df,
                   f"{base_path}/Customer Input Data", district_names, depot_df)

    print("Instance construction complete.")