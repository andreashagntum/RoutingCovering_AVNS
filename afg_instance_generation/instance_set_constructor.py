"""Batch construction of Afghanistan case study instances from a single baseline.

The workflow has two stages:

    1. Baseline construction  – create_baseline_instance() calls single_instance_constructor.create_instance() with
       parameters chosen so that every customer is coverable (max covering duration = service threshold = 4 h,
       affected individual factor = 1). The result is a rich baseline stored on disk that encodes the full candidate
       set of customers, facilities, depots, distances, and coverings at maximum permissiveness.

    2. Batch derivation  – batch_create_instances() reads the baseline files and, for each desired parameter combination,
       calls construct_instance() to derive a new instance by:
         (a) excluding customers whose closest facility exceeds the service threshold
         (b) restricting coverings to the target covering duration
         (c) removing facilities that can now cover no customers
         (d) scaling individual counts and demands by the affected-individual factor
         (e) recomputing costs for the given routing cost scaling factor
         (f) writing the adjusted instance files to disk

    Batch derivation is parallelized across all available CPU cores (minus two). After all instances are written,
    summarize_instances() collects size and parameter metadata into a single summary CSV for use by the solver pipeline.
"""

import itertools
import json
from multiprocessing import Pool, RLock, current_process
import numpy as np
from tqdm import tqdm
from afg_instance_generation.constructors.single_instance_constructor import create_instance
from afg_instance_generation.utils.visualizations import create_map
from afg_instance_generation.utils.auxiliarly_fctns import *
from afg_instance_generation.utils.instance_adaptor import *



def construct_instance(base_inst_path, inst_path, data_path, base_inst_name,
                       visualize_results, affected_individual_factor, facil_capacity,
                       max_covering_duration, service_threshold, no_vehicles,
                       routing_cost_scaling, p):
    """Derive a single instance from the baseline by applying a specific parameter combination.

    Reads all baseline files, applies the filtering and scaling steps described in the
    module docstring, then writes the resulting instance files to disk. Returns
    immediately if the output directory already exists and contains more than two files,
    indicating the instance was already built in a previous run.

    Parameters
    ----------
    base_inst_path : str
        Directory containing the baseline instance files
    inst_path : str
        Root output directory; derived instance is written to <inst_path>/<inst_name>/
    data_path : str
        Root input data directory; used only for optional Folium map generation
    base_inst_name : str
        Filename prefix of the baseline instance
    visualize_results : bool
        If True, generate an interactive Folium map of the derived instance
    affected_individual_factor : float
        Multiplier applied to individual counts and demands
    facil_capacity : float
        Hard upper bound on facility capacity in kg
    max_covering_duration : float
        Maximum ground travel duration in hours
    service_threshold : float
        Customers whose closest facility exceeds this duration are excluded
    no_vehicles : int
        Fleet size (number of helicopters)
    routing_cost_scaling : float
        Multiplicative scaling factor for routing costs
    p : int
        Maximum number of facility stops per route

    Returns
    -------
    out_inst_name : str
        Name of the derived instance
    """
    # 0. Round parameters and check whether this instance already exists
    (affected_individual_factor, facil_capacity, max_covering_duration, service_threshold,
     no_vehicles, routing_cost_scaling, p) = round_input(affected_individual_factor, facil_capacity, max_covering_duration,
                                                         service_threshold, no_vehicles, routing_cost_scaling, p)
    out_inst_name = get_instance_name(affected_individual_factor, max_covering_duration,
                                      service_threshold, no_vehicles, routing_cost_scaling)
    out_path = f"{inst_path}/{out_inst_name}"

    # 1. Load all baseline data structures (costs excluded; they will be recomputed)
    cust_df = pd.read_csv(f"{base_inst_path}/{base_inst_name}_customers.csv", sep=";", decimal=",")
    facil_df = pd.read_csv(f"{base_inst_path}/{base_inst_name}_facilities.csv", sep=";", decimal=",")
    depot_df = pd.read_csv(f"{base_inst_path}/{base_inst_name}_depots.csv", sep=";", decimal=",")
    general_df = pd.read_csv(f"{base_inst_path}/{base_inst_name}_general.csv", sep=";", decimal=",")

    with open(f"{base_inst_path}/{base_inst_name}_covering_dists.json") as f:
        covering_dists = json.load(f)
    with open(f"{base_inst_path}/{base_inst_name}_coverings.json") as f:
        coverings = json.load(f)
    with open(f"{base_inst_path}/{base_inst_name}_distances.json") as f:
        routing_dists = json.load(f)

    # 1.1 Derive distance thresholds from duration parameters and stored general metadata
    ground_speed = general_df.at[0, "ground_speed"]
    inflation = general_df.at[0, "road_dist_inflation_factor"]
    household_size = int(general_df.at[0, "household_size"])
    max_covering_distance = max_covering_duration * ground_speed / inflation
    service_threshold_distance = service_threshold * ground_speed / inflation

    # 1.2 Convert string JSON keys to tuples for easier manipulation
    covering_dists, routing_dists = keys_to_tuples(covering_dists, routing_dists)

    # 2. Update general_df: vehicle counts, p, and some other auxiliary data
    general_df = update_general_df(general_df, no_vehicles, p, routing_cost_scaling, max_covering_duration,
                                   service_threshold, affected_individual_factor)

    # 3. update max. covering duration and service threshold
    facil_df, cust_df, coverings, covering_dists, routing_dists = update_cd_and_st(facil_df, cust_df, coverings, covering_dists,
                                                                                   routing_dists, service_threshold_distance,
                                                                                   max_covering_distance)


    # 4. Update affected individuals and demands
    cust_df = update_affected_individs_demands(cust_df, affected_individual_factor)

    # 5. Update facility capacities
    facil_df = update_facil_caps(cust_df, facil_df, coverings, facil_capacity)

    # 6. Update routing and covering costs
    routing_costs, covering_costs = update_costs(coverings, covering_dists, routing_dists, routing_cost_scaling, cust_df,
                                                 depot_df, household_size)

    # 7. Update depot capacities (to dummy values)
    depot_df = update_depot_caps(depot_df, cust_df)


    # 8. Sanity checks
    for cust, facils in coverings.items():
        if not facils:
            raise Exception(f"Customer {cust} is uncoverable after filtering")
    covered_by = {f: [] for f in facil_df["Name"]}
    for cust, facils in coverings.items():
        for f in facils:
            covered_by[f].append(cust)
    for f in facil_df["Name"]:
        if not covered_by[f]:
            raise Exception(f"Facility {f} covers no customers after filtering")

    # 9. Convert tuple keys back to strings for JSON serialization
    keys_to_strings([routing_costs, covering_costs, routing_dists, covering_dists])


    # 10. Write all output files
    os.makedirs(out_path, exist_ok=True)
    cust_df.to_csv(f"{out_path}/{out_inst_name}_customers.csv", sep=";", decimal=",", index=False)
    facil_df.to_csv(f"{out_path}/{out_inst_name}_facilities.csv", sep=";", decimal=",", index=False)
    depot_df.to_csv(f"{out_path}/{out_inst_name}_depots.csv", sep=";", decimal=",", index=False)
    general_df.to_csv(f"{out_path}/{out_inst_name}_general.csv", sep=";", decimal=",", index=False)
    json_outputs = {
        f"{out_inst_name}_coverings.json": coverings,
        f"{out_inst_name}_covering_costs.json": covering_costs,
        f"{out_inst_name}_covering_dists.json": covering_dists,
        f"{out_inst_name}_distances.json": routing_dists,
        f"{out_inst_name}_costs.json": routing_costs,
    }
    for filename, data in json_outputs.items():
        with open(f"{out_path}/{filename}", "w") as f:
            json.dump(data, f)

    # 11. Optional Folium map
    if visualize_results:
        district_names = list(cust_df["District"].unique())
        create_map(cust_df, out_path, "Customers and facilities post-removal", facil_df,
                   f"{data_path}/Customer Input Data", district_names, depot_df)

    return out_inst_name


# Parallelisation wrapper

def _instance_batch_parallel(instances):
    """Worker function for parallel batch construction.

    Receives a slice of the full instance list and processes it sequentially with a per-process tqdm progress bar.

    Parameters
    ----------
    instances : list
        Each element is the full argument tuple for construct_instance()
    """
    process_id = current_process()._identity[0]
    for args in tqdm(instances, desc=f"Thread {process_id}", position=process_id, leave=True):
        construct_instance(*args)


# Batch orchestration

def batch_create_instances(base_inst_path, inst_path, data_path, base_inst_name,
                           visualize_results, affected_individual_factors, facil_caps, max_covering_durations,
                           service_thresholds, vehicle_cnts, routing_cost_scaling_factors, ps):
    """Derive the full instance set from the baseline over all parameter combinations.

    Combinations where service_threshold > max_covering_duration are skipped (guaranteed infeasible).
    Already-existing instance directories are also skipped. Derivation is parallelized across cpu_count - 2 worker processes.
     After all instances are written, a summary CSV is generated by summarize_instances().

    Parameters
    ----------
    base_inst_path : str
        Directory containing the baseline instance files
    inst_path : str
        Root output directory for all derived instances
    data_path : str
        Root input data directory
    base_inst_name : str
        Filename prefix of the baseline instance
    visualize_results : bool
        If True, generate Folium maps for each derived instance
    affected_individual_factors : list
        Multipliers applied to individual counts and demands
    facil_caps : List
        Hard upper bounds on facility capacity in kg
    max_covering_durations : list
        Maximum ground travel durations in hours
    service_thresholds : list
        Customers whose closest facility exceeds this duration are excluded
    vehicle_cnts : list
        Fleet sizes (number of helicopters)
    routing_cost_scaling_factors : list
        Multiplicative scaling factors for routing costs
    ps : list
        Maximum numbers of facility stops per route
    """

    # 1. Build the list of instances that still need to be constructed
    instances = []
    for ai, fcap, max_cd, st, vcnt, rcs, p in itertools.product(affected_individual_factors, facil_caps,
                                                                max_covering_durations, service_thresholds, vehicle_cnts,
                                                                routing_cost_scaling_factors, ps):
        if st > max_cd:
            continue  # at least one customer would be guaranteed uncoverable
        # Round input to avoid float mismatches/inconsistent namings
        ai_r, fcap_r, max_cd_r, st_r, vcnt_r, rcs_r, p_r = round_input(ai, fcap, max_cd, st, vcnt, rcs, p)
        out_name = get_instance_name(ai_r, max_cd_r, st_r, vcnt_r, rcs_r)
        # Population instance set if instance does not exist yet
        if not os.path.isfile(f"{inst_path}/{out_name}/{out_name}_costs.json"): # *_costs.json is written last
            instances.append((base_inst_path, inst_path, data_path, base_inst_name,
                               visualize_results, ai, fcap, max_cd, st, vcnt, rcs, p))

    # 2. Distribute instances evenly across worker processes
    n_workers = max(1, os.cpu_count() - 2)
    chunk_size = math.ceil(len(instances) / n_workers)
    chunks = [c for c in(instances[i * chunk_size:(i + 1) * chunk_size] for i in range(n_workers))if c]

    # 3. Run parallelized construction
    if chunks:
        tqdm.set_lock(RLock())
        with Pool() as pool:
            pool.map(_instance_batch_parallel, chunks)

    # 3. Write the instance summary CSV for the solver pipeline
    summarize_instances(inst_path, baseline_instance=base_inst_name)




# Baseline construction

def create_baseline_instance(afg_version, data_path, base_path, rng):
    """Construct the baseline instance used as the source for all derived instances.

    All parameters are fixed at values that ensure every customer is coverable
    (max covering duration = service threshold = 4 h, affected individual factor = 1). The parameters that vary across
    derived instances are set to their most permissive values here and overridden per-instance during batch derivation.
    INFO: You can, in theory, use this script to construct instances for different case studies too. However, all values
    that are set in this function eventually propagate to all subsequently batch-constructed instance.
    For instance, if the selected service threshold in this function is set too conservative, customers will be excluded,
    which will also translate to ALL instance subsequently created by batch_create_instances.

    Parameters
    ----------
    afg_version : str
        Version label used as a subdirectory in the output path
    data_path : str
        Root directory of the Afghanistan input data
    base_path : str
        Root output directory; baseline files are written to <base_path>/<afg_version>/baseline_instance/
    rng : np.random.Generator
        Seeded random generator for reproducible customer sampling
    """

    # ── Disaster event ────────────────────────────────────────────────────────
    event_name = "Flood May 10-11 2024"

    # ── Aircraft parameters (Mil Mi-8 AMT) ───────────────────────────────────
    aircraft_model = "Mi-8"
    aircraft_data = pd.read_csv(
        f"{data_path}/General Input Data/Aircraft data {aircraft_model}.csv",
        sep=";", decimal=","
    )
    aircraft_capacity = float(
        aircraft_data.loc[aircraft_data["Type"] == "Maximum Payload (in kg)", "Data"].iloc[0]
    )
    aircraft_range = float(
        aircraft_data.loc[aircraft_data["Type"] == "Range (in km)", "Data"].iloc[0]
    )

    # ── Study region ──────────────────────────────────────────────────────────
    province_whitelist = ["Baghlan"]
    province_string = "".join(sorted(province_whitelist))

    # ── Precomputed terrain grids ─────────────────────────────────────────────
    elevation_grid = np.load(f"{data_path}/Facility Input Data/elevation_grid_{province_string}.npy")
    lat_grid = np.load(f"{data_path}/Facility Input Data/latitudes_{province_string}.npy")
    lng_grid = np.load(f"{data_path}/Facility Input Data/longitudes_{province_string}.npy")
    forbidden_grid = np.load(f"{data_path}/Facility Input Data/forbidden_mask_{province_string}.npy")

    # ── Customer demand ───────────────────────────────────────────────────────
    # One day's supply of high-energy biscuits (HEBs) per individual:
    # 2100 kcal daily intake / (450 kcal per 100 g) ~ 0.467 kg
    base_daily_intake = 2100    # kcal; minimally adequate per IPC guidelines
    calorie_per_kg = 450 * 10   # kcal/kg (450 kcal per 100 g)
    demand_in_kg = round(base_daily_intake / calorie_per_kg, 3)

    # ── Coverage and travel parameters ────────────────────────────────────────
    road_dist_inflation_factor = 1.2  # road distances are increased by ~20% to model necessary detours
    ground_speed = 4                  # km/h (walking speed on rough terrain)
    max_covering_duration = 4         # hours; ensures no customer is excluded a priori
    max_covering_distance = math.ceil(ground_speed / road_dist_inflation_factor * max_covering_duration)

    # ── Facility selection parameters ─────────────────────────────────────────
    min_cover_cnt = 3                 # each customer must be reachable from at least this many facilities
    facil_capacity = 200              # kg per landing site
    cluster_cnt = 500                 # no. of clusters to be identified by KMeans during facility construction
    reps_per_cluster = 1              # no. of representatives per clusters to be identified by KMeans
    max_snapping_dist = 1000          # metres; facility candidates with a larger snapping distances to the road network are discarded
    dist_to_forbidden_terrain = 2     # min. distance to forbidden [mountanious, dense vegetation, ...] terrains (in cells, 1 cell = 1arcsec~33m)
    dist_to_water_terrain = 5         # min. distance to waterbodies (in cells, 1 cell = 1arcsec~33m)
    curvature_threshold = -0.005      # cells below this are considered flood-prone valleys
    min_slope_threshold = 7           # % slope; cells below this pass unconditionally
    max_slope_threshold = 30          # % slope; cells above this also pass (data unreliable)
    max_elevation = 5400              # metres; Mi-8 AMT operational ceiling at max payload
    landing_site_size = 3             # size in cells (1 cell = 1arcsec~33m), minimum landing site edge length
    nearby_facils_dur_threshold = 0.2 # in hours; facilities closer than this are considered redundant

    # ── Depot parameters ──────────────────────────────────────────────────────
    min_depot_dist = 40               # km; minimum haversine distance to nearest customer (depot pre-filter)
    max_depot_dist = 150              # km; maximum haversine distance to nearest customer (depot pre-filter)

    # ── Fleet and route parameters ────────────────────────────────────────────
    no_vehicles = 4                   # maximum fleet size for the baseline
    p = 28                            # max stops per route (derived from 8 h operating window, 170km/h avg. speed and 10 minutes per stop)

    # ── Household and output parameters ──────────────────────────────────────
    household_size = 6                # average Baghlan household size (NSIA 2025)
    visualize_results = True
    instance_name = "baseline_instance"

    create_instance(data_path, afg_version, rng, demand_in_kg,province_whitelist, max_covering_distance, min_cover_cnt,
                    facil_capacity, aircraft_capacity, p, aircraft_range, event_name, base_path,road_dist_inflation_factor,
                    ground_speed, max_covering_duration, elevation_grid, lat_grid, lng_grid, forbidden_grid, max_snapping_dist,
                    dist_to_forbidden_terrain, dist_to_water_terrain, min_slope_threshold, max_slope_threshold, max_elevation,
                    curvature_threshold, cluster_cnt, reps_per_cluster, province_string, no_vehicles, household_size,
                    visualize_results, instance_name, landing_site_size, nearby_facils_dur_threshold, min_depot_dist,
                    max_depot_dist
    )



if __name__ == "__main__":
    # -------------------------------------------------------------------------
    # Parameter specification
    # -------------------------------------------------------------------------

    # 1. Seed used by KMeans
    seed = 29572
    rng = np.random.default_rng(seed=seed)

    # 2. Specify instance version
    afg_version = "v1"

    # 3. Specify paths and filenames
    base_path = "path/to/output" # base path
    inst_path = f"{base_path}/{afg_version}" # where instances are going to be stored
    data_path = f"{base_path}/input_data"  # where input data lies
    base_inst_name = "baseline_instance" # name of baseline instance
    base_inst_path = f"{inst_path}/{base_inst_name}" # directory where baseline instance will be stored

    # 4. visualize_results: if True, a folium plot of each instance will be created (Note: these can be several MB
    # large; so for larger test instance sets, this should be set to False)
    visualize_results = True

    # 5. Specify full parameter grid for batch instance construction
    affected_individual_factors = [0.5, 0.75, 1, 1.25, 1.5]
    facil_caps = [200]
    max_covering_durations = [1, 2, 3, 4]
    service_thresholds = [1, 2, 3, 4]
    vehicle_cnts  = [1, 2, 3, 4]
    routing_cost_scaling_factors = [0.1, 1, 3, 5, 7]
    ps = [28]

    # (for debugging/testing purposes: reduced grid)
    debug = False
    if debug:
        affected_individual_factors = [0.5, 1.25]
        facil_caps = [200]
        max_covering_durations = [2, 4]
        service_thresholds = [2, 4]
        vehicle_cnts = [2]
        routing_cost_scaling_factors = [0.1, 7]
        ps = [28]


    # -------------------------------------------------------------------------
    # Instance construction
    # -------------------------------------------------------------------------

    # 1. Build baseline if it does not exist yet
    if not os.path.isfile(f"{base_path}/{afg_version}/baseline_instance/baseline_instance_general.csv"):
        create_baseline_instance(afg_version, data_path, base_path, rng)

    # 2. Use baseline instance to batch-create all target instances (parallelized to save time)
    batch_create_instances(base_inst_path, inst_path, data_path, base_inst_name, visualize_results,
                           affected_individual_factors, facil_caps, max_covering_durations, service_thresholds,
                           vehicle_cnts, routing_cost_scaling_factors, ps)