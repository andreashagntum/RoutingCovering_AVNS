"""Functions to identify helicopter landing site candidates, select a representative subset via KMeans clustering,
and build the facility CSV for the Afghanistan case study instances.

The main entry point for external callers is create_facility_dict(). The pipeline proceeds
as follows:
    1. find_facility_candidates     – scan the elevation grid for geometrically suitable sites and remove those too far
                                      from the road network
    2. snap_custs_and_facils        – snap customers and candidates to road network nodes
    3. map_candidates_to_road_network – deduplicate candidates to one per snapped node
    4. precompute_coverings         – compute road-network distances and build coverage data
    5. cluster_candidates_kmeans    – select a compact representative subset via KMeans
    6. add_reps_to_facility_dict    – register selected facilities in the facility dict
    7. extract_needed_coverings     – populate coverings_json from precomputed distances
    8. add_facilities_for_coverage  – greedily add extra facilities until every customer is covered by at least
                                      min_cover_cnt facilities
    9. remove_nearby_facils         – remove redundant facilities that are too close together
"""

from collections import defaultdict
import warnings
import math
import gc
import igraph as ig
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from afg_instance_generation.utils.geodata import *
from afg_instance_generation.utils.road_graph import batch_snap
from afg_instance_generation.utils.visualizations import *


# Road-network snapping helpers

def snap_custs_and_facils(customer_df, facility_candidates, transformer, kdtree, max_snapping_dist):
    """Snap customer nodes and landing site candidates to their nearest road network nodes.

    Customers are snapped without a distance limit; candidates are filtered by max_snapping_dist (candidates that
    cannot be reached within this distance are assigned node -1 by batch_snap).

    Parameters
    ----------
    customer_df : pd.DataFrame
        Customer nodes with columns "Name", "Latitude", "Longitude"
    facility_candidates : dict
        Maps candidate index to (lat, lon)
    transformer : pyproj.Transformer
        Coordinate transformer from WGS84 to the projected CRS used by the road network
    kdtree : scipy.spatial.cKDTree
        KD-tree built from road network node coordinates for nearest-neighbor lookup
    max_snapping_dist : float
        Maximum allowed snapping distance in metres for landing site candidates

    Returns
    -------
    customer_nodes : dict
        Maps customer name to its snapped road network node index
    customer_snapping_dists : dict
        Maps customer name to its snapping distance in metres
    facility_nodes : dict
        Maps candidate index to its snapped road network node index (-1 if too far)
    facility_snapping_dists : dict
        Maps candidate index to its snapping distance in metres
    """
    customer_nodes, customer_snapping_dists = batch_snap(customer_df, transformer, kdtree)

    # batch_snap expects a DataFrame, so convert the candidates dict to one
    facility_df_temp = pd.DataFrame({
        "Name": list(facility_candidates.keys()),
        "Latitude": [v[0] for v in facility_candidates.values()],
        "Longitude": [v[1] for v in facility_candidates.values()],
    })
    facility_nodes, facility_snapping_dists = batch_snap(
        facility_df_temp, transformer, kdtree, max_snapping_dist=max_snapping_dist
    )

    return customer_nodes, customer_snapping_dists, facility_nodes, facility_snapping_dists


def map_candidates_to_road_network(facility_nodes, facility_snapping_dists, facility_candidates):
    """Reduce the candidate set to one representative landing site per snapped road network node.

    Multiple candidates may snap to the same road network node. This function retains only the candidate whose snapping
    distance is closest to the group mean, then re-indexes the surviving candidates sequentially starting at 1.

    Parameters
    ----------
    facility_nodes : dict
        Maps candidate index to snapped road network node index
    facility_snapping_dists : dict
        Maps candidate index to snapping distance in metres
    facility_candidates : dict
        Maps candidate index to (lat, lon)

    Returns
    -------
    facility_candidates : dict
        Filtered and re-indexed candidate dict (one entry per unique snapped node)
    candidates_to_snapped_facil_nodes : dict
        Maps new candidate index to its snapped road network node
    snapped_facil_nodes_to_candidates : dict
        Maps snapped road network node to the representative candidate index
    snapped_facil_nodes_to_latlng : dict
        Maps snapped road network node to the representative candidate's (lat, lon)
    """
    # Get representative candidate for each snapped-to network node
    candidates_to_snapped_facil_nodes, snapped_facil_nodes_to_candidates, snapped_facil_nodes_to_latlng = \
        get_representative_facilities_vectorized(facility_nodes, facility_snapping_dists, facility_candidates)

    # Keep only the representative candidate for each snapped node
    facility_candidates = {cand_idx: facility_candidates[cand_idx]
                           for cand_idx in candidates_to_snapped_facil_nodes}

    # Reindex sequentially starting at 1 for clean downstream naming
    facility_candidates = {i + 1: facility_candidates[k]
                           for i, k in enumerate(sorted(facility_candidates))}

    # Rebuild the candidate->node mapping to match the new sequential IDs
    old_to_new = {old: new for new, old in enumerate(sorted(candidates_to_snapped_facil_nodes), start=1)}
    candidates_to_snapped_facil_nodes = {
        old_to_new[old]: snapped
        for old, snapped in candidates_to_snapped_facil_nodes.items()
    }

    return (facility_candidates, candidates_to_snapped_facil_nodes,
            snapped_facil_nodes_to_candidates, snapped_facil_nodes_to_latlng)


# Coverage precomputation

def precompute_coverings(customer_df, customer_nodes, facility_candidates, max_covering_distance,
                         min_cover_cnt, candidates_to_snapped_facil_nodes, customer_snapping_dists,
                         facility_snapping_dists, snapped_facil_nodes_to_candidates, G):
    """Compute road-network distances between all customer–facility pairs that could plausibly fall within the
    maximum covering distance.

    Uses haversine distances as a coarse pre-filter (cheaper than road-network queries), then computes exact road-network
    distances for the surviving pairs. Snapping distances of both customer and facility are added to the road-network distance.

    Parameters
    ----------
    customer_df : pd.DataFrame
        Customer nodes with columns "Name", "Latitude", "Longitude"
    customer_nodes : dict
        Maps customer name to its snapped road network node index
    facility_candidates : dict
        Maps candidate index to (lat, lon)
    max_covering_distance : float
        Maximum haversine pre-filter distance in km (subsequently increased by a buffer)
    min_cover_cnt : int
        Minimum number of facilities each customer must be reachable from; used by the sparse coverage matrix to force
        inclusion of the closest facilities
    candidates_to_snapped_facil_nodes : dict
        Maps candidate index to snapped road network node index
    customer_snapping_dists : dict
        Maps customer name to snapping distance in metres
    facility_snapping_dists : dict
        Maps candidate index to snapping distance in metres
    snapped_facil_nodes_to_candidates : dict
        Maps snapped road network node to representative candidate index
    G : igraph.Graph
        Road network graph; edge weights are distances in metres

    Returns
    -------
    coverings_per_snapped_node : dict
        Maps each snapped facility node to a list of (customer_name, dist_km) tuples for all customers reachable from it
        (road-network distance including snapping)
    all_candidates_per_customer : dict
        Maps each customer name to a list of (snapped_node, dist_km) tuples, sorted ascending by distance;
        used by add_facilities_for_coverage
    min_cover_dist_per_cust : dict
        Maps each customer name to the distance (km, including snapping) to its closest reachable facility candidate
    precomputed_dists : dict
        Maps (min_node, max_node) pairs to road-network distance in km (without snapping); reused during cost and
        distance computation in downstream steps
    """
    # 1. Haversine pre-filter: build a sparse customer×candidate coverage matrix
    # Note: road-network coverings would be too expensive to compute for all candidates
    # upfront, so haversine distance + buffer is used as a conservative pre-filter
    cover_matrix, customer_name_to_idx = get_covering_possibilities_sparse(customer_df, facility_candidates,
                                                                           max_covering_distance + 10, min_cover_cnt)

    # 2. Translate candidate-level coverings to snapped-node-level coverings
    print("Mapping haversine coverings to snapped road network nodes...")
    row_nz = cover_matrix.nonzero()
    coverings_per_customer = {}
    for r, c in zip(*row_nz):
        coverings_per_customer.setdefault(r + 1, set()).add(candidates_to_snapped_facil_nodes[c + 1])
    print("Done.")

    # 3. For each customer: compute exact road-network distances to all pre-filtered facility nodes
    print("Calculating customer-facility road-network distances...")
    all_candidates_per_customer = {cust: [] for cust in customer_nodes}
    min_cover_dist_per_cust = {}
    coverings_per_snapped_node = {}
    precomputed_dists = {}

    for cust in tqdm(customer_nodes, "Customers treated"):
        cnode = customer_nodes[cust]
        cust_idx = customer_name_to_idx[cust] + 1  # 1-based index used in coverings_per_customer

        # 3.1 Query road-network distances from this customer to all candidate snapped nodes
        target_nodes = list(coverings_per_customer[cust_idx])
        dists_raw = G.distances(source=[cnode], target=target_nodes, weights="weight")[0]
        dist_dict = dict(zip(target_nodes, dists_raw))  # node -> distance in metres (no snapping)

        # 3.2 Add snapping distances for both customer and facility
        dist_dict_with_snapping = {fnode: dist_dict[fnode] + customer_snapping_dists[cust]
                                          + facility_snapping_dists[snapped_facil_nodes_to_candidates[fnode]]
                                   for fnode in dist_dict}

        # 3.3 Populate the output data structures for each reachable facility node
        for fnode in sorted(dist_dict, key=lambda x: dist_dict[x]):
            dist_km = dist_dict[fnode] / 1000
            dist_km_with_snapping = dist_dict_with_snapping[fnode] / 1000

            coverings_per_snapped_node.setdefault(fnode, []).append((cust, dist_km_with_snapping))
            all_candidates_per_customer[cust].append((fnode, dist_km_with_snapping))

            # Store the pure road-network distance (no snapping) for downstream cost calculations
            key = (min(cnode, fnode), max(cnode, fnode))
            precomputed_dists[key] = dist_km

        min_cover_dist_per_cust[cust] = min(dist_dict_with_snapping.values()) / 1000

        # 3.4 Sort by distance so add_facilities_for_coverage can iterate greedily
        all_candidates_per_customer[cust].sort(key=lambda x: x[1])

    return coverings_per_snapped_node, all_candidates_per_customer, min_cover_dist_per_cust, precomputed_dists


# Facility dict setup and update helper functions

def _empty_facility_row(name, lat, lng):
    """Return a dict of column values for a single new facility row.

    Parameters
    ----------
    name : str
        Facility name, e.g. "facil_1"
    lat : float
        WGS84 latitude
    lng : float
        WGS84 longitude

    Returns
    -------
    dict
        Column-value pairs ready to be appended to the facility dict
    """
    return {
        "Name": name, "Latitude": lat, "Longitude": lng,
        "Capacity": None, "Cost": 0,
        "Type": "greenfield",
    }


def _append_facility(facility_dict, row):
    """Append a single facility row dict to the facility_dict of lists in-place.

    Parameters
    ----------
    facility_dict : dict
        The facility dict of lists being built
    row : dict
        Column-value pairs produced by _empty_facility_row
    """
    for col, val in row.items():
        facility_dict[col].append(val)


def add_reps_to_facility_dict(rep_cands, facility_dict, snapped_facil_nodes_to_latlng):
    """Register the KMeans representative landing sites in the facility dict and build
    the associated lookup mappings.

    Parameters
    ----------
    rep_cands : list
        Snapped road network node IDs of the selected representative candidates,
        as returned by cluster_candidates_kmeans_dists
    facility_dict : dict
        Facility dict of lists (modified in-place)
    snapped_facil_nodes_to_latlng : dict
        Maps snapped road network node to (lat, lon)

    Returns
    -------
    facility_dict : dict
        Updated facility dict
    facil_to_snapped_facil : dict
        Maps facility name to its snapped road network node
    facil_to_latlng : dict
        Maps facility name to (lat, lon)
    lat_lng_to_facil_name : dict
        Maps (lat, lon) to facility name; used for fast duplicate checks
    snapped_facil_to_facil : dict
        Maps snapped road network node to facility name
    facil_idx_counter : int
        Next available facility index after inserting all representatives
    """
    facil_to_snapped_facil = {}
    facil_to_latlng = {}
    lat_lng_to_facil_name = {}
    snapped_facil_to_facil = {}
    facil_idx_counter = 1

    for snapped_facil in rep_cands:
        lat, lng = snapped_facil_nodes_to_latlng[snapped_facil]
        name = f"facil_{facil_idx_counter}"
        _append_facility(facility_dict, _empty_facility_row(name, lat, lng))
        facil_to_snapped_facil[name] = snapped_facil
        facil_to_latlng[name] = (lat, lng)
        lat_lng_to_facil_name[(lat, lng)] = name
        snapped_facil_to_facil[snapped_facil] = name
        facil_idx_counter += 1

    return (facility_dict, facil_to_snapped_facil, facil_to_latlng,
            lat_lng_to_facil_name, snapped_facil_to_facil, facil_idx_counter)


def extract_needed_coverings(coverings_json, facil_to_snapped_facil, coverings_np,
                             road_dist_inflation_factor, ground_speed, max_covering_duration):
    """Populate coverings_json by filtering the precomputed distances against the maximum covering duration for each
    facility in facil_to_snapped_facil.

    Parameters
    ----------
    coverings_json : dict
        Maps each customer name to its list of covering facility names; updated in-place
    facil_to_snapped_facil : dict
        Maps facility name to its snapped road network node
    coverings_np : dict
        Maps snapped road network node to (customers_array, distances_array)
    road_dist_inflation_factor : float
        Road distance inflation factor to account for non-straight ground travel
    ground_speed : float
        Ground travel speed in km/h
    max_covering_duration : float
        Maximum ground travel duration in hours

    Returns
    -------
    coverings_json : dict
        Updated coverings_json
    """
    print("Computing coverings_json...")
    for facil, fnode in facil_to_snapped_facil.items():
        custs, dists = coverings_np[fnode]
        for cust, dist_km in zip(custs, dists):
            if road_dist_inflation_factor * dist_km / ground_speed <= max_covering_duration:
                coverings_json[cust].append(facil)
    return coverings_json


def _rename_facilities(facility_dict, facil_to_snapped_facil, coverings_json):
    """Rename all facilities sequentially (facil_1, facil_2, ...) after removals and update coverings_json to reflect
    the new names.

    Parameters
    ----------
    facility_dict : dict
        Facility dict of lists; "Name" column is updated in-place
    facil_to_snapped_facil : dict
        Mapping from facility name to snapped node; updated in-place with new names
    coverings_json : dict
        Customer coverings; facility names inside lists are updated in-place

    Returns
    -------
    None
        All three inputs are modified in-place.
    """
    # 1. set up mapping of old names to new names/indices and rename entries in facility_dict
    old_to_new = {}
    new_facil_to_snapped = {}
    for new_idx, old_name in enumerate(facility_dict["Name"]):
        old_num = int(old_name.split("_")[1])
        new_name = f"facil_{new_idx + 1}"
        facility_dict["Name"][new_idx] = new_name
        old_to_new[old_num] = new_name
        new_facil_to_snapped[new_name] = facil_to_snapped_facil[old_name]

    # 2. Update key structure of facil_to_snapped_facil
    facil_to_snapped_facil.clear()
    facil_to_snapped_facil.update(new_facil_to_snapped)

    # 3. Same for coverings_json
    for cust in coverings_json:
        coverings_json[cust] = [
            old_to_new[int(f.split("_")[1])]
            for f in coverings_json[cust]
            if int(f.split("_")[1]) in old_to_new
        ]



def remove_nearby_facils(facility_dict, coverings_json, max_covering_duration, ground_speed,
                         road_dist_inflation_factor, facil_to_snapped_facil, min_cover_cnt, G,
                         nearby_facils_dur_threshold):
    """Remove redundant facilities that are very close to another facility and whose removal would not leave any
    customer with fewer than min_cover_cnt coverings.

    A facility is a removal candidate if:
    (a) it covers no customers at all, OR
    (b) another facility exists within nearby_facils_dur_threshold hours of ground travel AND no customer would drop
        below min_cover_cnt coverings after removal.

    After removal, facilities and coverings_json are renamed sequentially.

    Parameters
    ----------
    facility_dict : dict
        Facility dict of lists; modified in-place
    coverings_json : dict
        Customer coverings; modified in-place
    max_covering_duration : float
        Maximum covering duration in hours; used to derive the haversine (and subsequent road-network) proximity threshold
    ground_speed : float
        Ground travel speed in km/h
    road_dist_inflation_factor : float
        Road distance inflation factor
    facil_to_snapped_facil : dict
        Maps facility name to its snapped road network node; modified in-place
    min_cover_cnt : int
        Minimum number of coverings each customer must retain
    G : igraph.Graph
        Road network graph; edge weights are distances in metres
    nearby_facils_dur_threshold : float
        Facilities within this ground travel duration (hours) of another facility are
        considered nearby and are candidates for removal
    """
    # 1. Build pairwise haversine distance lookup for all facilities
    facility_distances = {facil: {} for facil in facility_dict["Name"]}
    for idx_i in tqdm(range(len(facility_dict["Name"]) - 1), "Computing inter-facility distances"):
        facil_i = facility_dict["Name"][idx_i]
        lat_i, lng_i = facility_dict["Latitude"][idx_i], facility_dict["Longitude"][idx_i]
        for idx_j in range(idx_i + 1, len(facility_dict["Name"])):
            facil_j = facility_dict["Name"][idx_j]
            lat_j, lng_j = facility_dict["Latitude"][idx_j], facility_dict["Longitude"][idx_j]
            dist = haversine_vectorized(lat_i, lng_i, lat_j, lng_j)[0][0]
            facility_distances[facil_i][facil_j] = dist
            facility_distances.setdefault(facil_j, {})[facil_i] = dist

    # 2. Build facility→customer reverse index
    facility_customer_coverings = {
        facil: [cust for cust in coverings_json if facil in coverings_json[cust]]
        for facil in facility_dict["Name"]
    }

    # 3. Haversine proximity threshold: 4% of the max covering duration expressed as km
    # This is a conservative upper bound — road-network distance is checked precisely in step 4.3 + 4.4
    max_dist_km = math.ceil(0.04 * max_covering_duration * ground_speed / road_dist_inflation_factor)

    # 4. Identify facilities to remove
    idxs_to_remove = []
    for idx in tqdm(range(len(facility_dict["Name"])), "Checking facilities for removal"):
        facil = facility_dict["Name"][idx]
        fnode = facil_to_snapped_facil[facil]


        # 4.1 Remove facilities that cover no customers regardless of neighbors
        if facil in facility_distances and not facility_customer_coverings[facil]:
            idxs_to_remove.append(idx)
            del facility_distances[facil]
            del facility_customer_coverings[facil]
            continue

        # 4.2 Check if any facility is within the haversine proximity threshold
        nearby_facils = [f for f, d in facility_distances.get(facil, {}).items() if d < max_dist_km]
        if not nearby_facils:
            continue

        # 4.3 Refine with road-network distance
        unique_snapped = {facil_to_snapped_facil[f] for f in nearby_facils}
        dists_rn = G.distances(source=[fnode], target=list(unique_snapped), weights="weight")[0]
        min_duration = road_dist_inflation_factor * (min(dists_rn) / 1000) / ground_speed

        # 4.4 Do not remove facility is next-nearest facility is too far away via road network
        if min_duration >= nearby_facils_dur_threshold:
            continue

        # 4.5 Only remove if all covered customers remain sufficiently covered
        is_removable = all(len(coverings_json[cust]) > min_cover_cnt for cust in facility_customer_coverings[facil])
        if is_removable:
            idxs_to_remove.append(idx)
            for cust in facility_customer_coverings[facil]:
                coverings_json[cust].remove(facil)
            del facility_distances[facil]
            del facility_customer_coverings[facil]

    # 5. Remove flagged facilities (reverse order to keep indices valid during pop)
    for idx in sorted(idxs_to_remove, reverse=True):
        facil_name = facility_dict["Name"][idx]
        del facil_to_snapped_facil[facil_name]
        for col in facility_dict:
            facility_dict[col].pop(idx)

    # 6. Sanity check: no customer should be left uncoverable
    for cust, coverings in coverings_json.items():
        if not coverings:
            raise Exception(f"Customer {cust} is uncoverable after removing nearby facilities")

    # 7. Rename sequentially
    _rename_facilities(facility_dict, facil_to_snapped_facil, coverings_json)


# Main orchestration function

def construct_facility_dict(base_path, to_path, inst_name, customer_df, min_cover_cnt,
                         max_covering_distance, facil_capacity,
                         district_whitelist, max_covering_duration, road_dist_inflation_factor,
                         elevation_grid, lat_grid, lng_grid, forbidden_grid, max_snapping_dist,
                         dist_to_forbidden_terrain, dist_to_water_terrain,
                         min_slope_threshold, max_slope_threshold, max_elevation,
                         curvature_threshold, cluster_cnt, reps_per_cluster, province_string,
                         ground_speed, landing_site_size, nearby_facils_dur_threshold):
    """Build the facility CSV and coverings JSON for a single instance.

    Orchestrates the full landing site selection pipeline: candidate generation, road-network snapping,
    KMeans-based selection, coverage enforcement, redundancy removal, and capacity assignment. The resulting coverings
    JSON is written to disk; the facility DataFrame is returned to the caller.

    Parameters
    ----------
    base_path : str
        Root directory of the Afghanistan input data
    to_path : str
        Output directory; the coverings JSON is written here
    inst_name : str
        Instance name; used as the base filename for the coverings JSON
    customer_df : pd.DataFrame
        Customer nodes with columns "Name", "Latitude", "Longitude", "Demand"
    min_cover_cnt : int
        Minimum number of facilities each customer must be coverable by
    max_covering_distance : float
        Maximum road-network distance in km for a customer node to be coverable by a facility node
    facil_capacity : float
        Maximum capacity (kg) for a single landing site
    district_whitelist : list
        Affected district names; candidates outside these districts are discarded
    max_covering_duration : float
        Maximum ground travel duration in hours for a customer to reach a landing site
    road_dist_inflation_factor : float
        Road distance inflation factor (road distance = haversine × factor)
    elevation_grid : np.ndarray
        2-D array of elevation values (metres) aligned with lat_grid and lng_grid
    lat_grid : np.ndarray
        1-D array of latitude values corresponding to elevation_grid rows
    lng_grid : np.ndarray
        1-D array of longitude values corresponding to elevation_grid columns
    forbidden_grid : np.ndarray
        Boolean 2-D mask; True where terrain is unsuitable (steep slopes, dense vegetation, etc.)
    max_snapping_dist : float
        Maximum road-network snapping distance in metres; facility candidates that exceed this are discarded
    dist_to_forbidden_terrain : int
        Minimum cell distance a candidate must maintain from any forbidden terrain cell (1 cell = 1arcsec ~ 33m)
    dist_to_water_terrain : int
        Minimum cell distance a candidate must maintain from any water body cell (1 cell = 1arcsec ~ 33m)
    min_slope_threshold : float
        Slope (%) below which a candidate is accepted without further slope checks
    max_slope_threshold : float
        Slope (%) above which a candidate is also accepted (values between the two thresholds are rejected; values above
        max_slope_threshold pass due to unreliable data)
    max_elevation : float
        Maximum elevation (metres) for helicopter operability
    curvature_threshold : float
        Local curvature below which a cell is considered a flood-prone valley and rejected
    cluster_cnt : int
        Number of KMeans clusters
    reps_per_cluster : int
        Number of representatives selected per KMeans cluster
    province_string : str
        Province identifier used to locate the preprocessed road network file
    ground_speed : float
        Ground travel speed in km/h
    landing_site_size : int
        Edge length (in grid cells) of the square submatrix used to assess landing site suitability
    nearby_facils_dur_threshold : float
        Ground travel duration threshold (hours) below which two facilities are considered redundant

    Returns
    -------
    facility_df : pd.DataFrame
        Facility DataFrame with one row per selected landing site
    coverings_json : dict
        Maps each customer name to its list of covering facility names
    precomputed_dists : dict
        Maps (min_node, max_node) node pairs to road-network distance in km;
        reused during cost and distance computation
    """
    # 1. Initialize empty facility dict and coverings
    facility_dict = {"Name": [], "Latitude": [], "Longitude": [], "Capacity": [], "Cost": [], "Type": []}
    coverings_json = {cust: [] for cust in customer_df["Name"]}

    # 2. Find all geometrically suitable landing site candidates and remove those too far
    # from the road network
    print("Collecting landing site candidates...")
    G, kdtree, transformer, facility_candidates = find_facility_candidates( elevation_grid, lat_grid, lng_grid,
                                                                            forbidden_grid, base_path, district_whitelist,
                                                                            dist_to_forbidden_terrain, dist_to_water_terrain,
                                                                            min_slope_threshold, max_slope_threshold,
                                                                            max_elevation, curvature_threshold,
                                                                            [landing_site_size, landing_site_size],
                                                                            province_string, max_snapping_dist)
    print(f">>>>>>> Done. Candidates passing all filters: {len(facility_candidates)}")

    # 3. Snap customers and candidates to road network nodes
    customer_nodes, customer_snapping_dists, facility_nodes, facility_snapping_dists = \
        snap_custs_and_facils(customer_df, facility_candidates, transformer, kdtree, max_snapping_dist)
    print(f">>>>>>> Unique snapped-to nodes for candidates: {len(set(facility_nodes.values()))}")

    # 4. Deduplicate candidates to one representative per snapped node
    (facility_candidates, candidates_to_snapped_facil_nodes,
     snapped_facil_nodes_to_candidates, snapped_facil_nodes_to_latlng) = \
        map_candidates_to_road_network(facility_nodes, facility_snapping_dists, facility_candidates)

    # 5. Precompute road-network distances for all plausible customer–facility pairs
    (coverings_per_snapped_node, all_candidates_per_customer,
     min_cover_dist_per_cust, precomputed_dists) = precompute_coverings(customer_df, customer_nodes, facility_candidates,
                                                                        max_covering_distance, min_cover_cnt,
                                                                        candidates_to_snapped_facil_nodes, customer_snapping_dists,
                                                                        facility_snapping_dists, snapped_facil_nodes_to_candidates,
                                                                        G)

    # 6. Select a compact, representative subset of candidates via KMeans
    print("Applying KMeans clustering to select facilities...")
    rep_cands, coverings_np = cluster_candidates_kmeans_dists(coverings_per_snapped_node, snapped_facil_nodes_to_latlng,
                                                              list(customer_df["Name"]), customer_nodes, precomputed_dists,
                                                              cluster_cnt=cluster_cnt, reps_per_cluster=reps_per_cluster,
                                                              svd_components=50, mbk_batch_size=4096
                                                              )

    # 7. Register selected facilities in the facility dict and lookup mappings
    (facility_dict, facil_to_snapped_facil, facil_to_latlng, lat_lng_to_facil_name,
     snapped_facil_to_facil, facil_idx_counter) = add_reps_to_facility_dict(rep_cands, facility_dict, snapped_facil_nodes_to_latlng)

    # 8. Populate coverings_json from the precomputed distance data
    coverings_json = extract_needed_coverings( coverings_json, facil_to_snapped_facil, coverings_np, road_dist_inflation_factor,
                                               ground_speed, max_covering_duration)

    # 9. Greedily add extra facilities until every customer has at least min_cover_cnt coverings
    print(f"Adding facilities to guarantee each customer has at least {min_cover_cnt} coverings...")
    facility_dict, coverings_json, facil_idx_counter = add_facilities_for_coverage(coverings_json, min_cover_cnt,
                                                                                   all_candidates_per_customer,
                                                                                   snapped_facil_nodes_to_latlng,
                                                                                   lat_lng_to_facil_name, facil_idx_counter,
                                                                                   max_covering_duration, customer_nodes,
                                                                                   coverings_np, facility_dict, facil_to_snapped_facil,
                                                                                   facil_to_latlng, road_dist_inflation_factor,
                                                                                   ground_speed, min_cover_dist_per_cust)

    # 10. Remove redundant nearby facilities and sanity-check the result
    remove_nearby_facils( facility_dict, coverings_json, max_covering_duration, ground_speed, road_dist_inflation_factor,
                          facil_to_snapped_facil, min_cover_cnt, G, nearby_facils_dur_threshold)

    # 11. Sanity check: no facility should cover zero customers after all post-processing
    print("Sanity-checking: verifying all facilities cover at least one customer...")
    customers_per_facility = {f: [] for f in facility_dict["Name"]}
    for cust, facils in coverings_json.items():
        for facil in facils:
            customers_per_facility[facil].append(cust)
    for facil in facility_dict["Name"]:
        if not customers_per_facility[facil]:
            raise Exception(f"Facility {facil} covers no customers")

    # 12. Assign capacities: min(total coverable demand + epsilon, facil_capacity)
    print("Calculating facility capacities...")
    cust_demands = {customer_df.at[idx, "Name"]: customer_df.at[idx, "Demand"] for idx in customer_df.index}
    max_demand_per_facil = {name: 0.0 for name in facility_dict["Name"]}
    for cust, facils in coverings_json.items():
        for facil in facils:
            max_demand_per_facil[facil] += cust_demands[cust]
    for idx, facil_name in enumerate(facility_dict["Name"]):
        facility_dict["Capacity"][idx] = min(round(max_demand_per_facil[facil_name], 3) + 0.1, facil_capacity)

    # 13. Write coverings JSON and build the output DataFrame
    print("Storing coverings JSON and building facility DataFrame...")
    with open(f"{to_path}/{inst_name}_coverings.json", "w") as f:
        json.dump(coverings_json, f)

    facility_df = pd.DataFrame.from_dict(facility_dict)

    # 14. Store results
    facility_df.to_csv(f"{to_path}/{inst_name}_facilities.csv", sep=";", decimal=",", index=False)

    print(f"Done. No. of facilities: {facility_df.shape[0]}")
    return facility_df, coverings_json, precomputed_dists


# ──────────────────────────────────────────────────────────────────────────────
# Sparse coverage matrix
# ──────────────────────────────────────────────────────────────────────────────

def get_covering_possibilities_sparse(customer_df, facility_candidates, max_covering_distance,
                                      min_cover_cnt, chunk_size=500):
    """Compute a sparse customer x candidate coverage matrix using haversine distances.

    Each entry (i, j) is 1 if the road-network distance between customer i and candidate j is at most max_covering_distance.
    Additionally, the min_cover_cnt nearest candidates for each customer are forced into the matrix even if they exceed
    max_covering_distance, ensuring the downstream road-network distance step always has at least min_cover_cnt
    candidates to evaluate per customer. If the latter occurs, a warning is shown as this behavior might be, depending on
    the use case/application, not desired.

    Parameters
    ----------
    customer_df : pd.DataFrame
        Customer nodes with columns "Name", "Latitude", "Longitude"
    facility_candidates : dict
        Maps candidate index to (lat, lon)
    max_covering_distance : float
        Maximum road-network distance in km for a customer node to be coverable by a facility node
    min_cover_cnt : int
        Minimum number of candidates to include per customer regardless of distance
    chunk_size : int
        Number of candidates processed per batch to limit peak memory usage

    Returns
    -------
    cover_matrix : scipy.sparse.csr_matrix
        Sparse coverage matrix of shape (n_customers, n_candidates)
    customer_name_to_idx : dict
        Maps customer name to its 0-based row index in cover_matrix
    """
    node_coords = customer_df[["Latitude", "Longitude"]].to_numpy(dtype=np.float64)
    n_customers = node_coords.shape[0]

    facility_ids = np.array(list(facility_candidates.keys()))
    n_facilities = len(facility_ids)

    rows, cols = [], []
    nearest_facils_per_customer = [[] for _ in range(n_customers)]
    nearest_dists_per_customer = [[] for _ in range(n_customers)]

    for start in tqdm(range(0, n_facilities, chunk_size), desc="Computing haversine coverages"):
        end = min(start + chunk_size, n_facilities)
        chunk_ids = facility_ids[start:end]
        fac_chunk = np.array([facility_candidates[fid] for fid in chunk_ids], dtype=np.float64)

        distances = haversine_vectorized(
            node_coords[:, 0], node_coords[:, 1],
            fac_chunk[:, 0], fac_chunk[:, 1]
        )

        # Mark all pairs within the distance threshold
        covered = np.where(distances <= max_covering_distance)
        if covered[0].size > 0:
            rows.extend(covered[0])
            cols.extend(start + covered[1])

        # Track the min_cover_cnt closest candidates per customer for forced inclusion
        for i in range(n_customers):
            all_dists = nearest_dists_per_customer[i] + distances[i].tolist()
            all_ids = nearest_facils_per_customer[i] + list(range(start, end))
            if len(all_dists) > min_cover_cnt:
                top_k = np.argpartition(all_dists, min_cover_cnt)[:min_cover_cnt]
                nearest_dists_per_customer[i] = [all_dists[j] for j in top_k]
                nearest_facils_per_customer[i] = [all_ids[j] for j in top_k]
            else:
                nearest_dists_per_customer[i] = all_dists
                nearest_facils_per_customer[i] = all_ids

        del fac_chunk, distances
        gc.collect()

    # Build the initial sparse matrix
    data = np.ones(len(rows), dtype=np.uint8)
    cover_matrix = csr_matrix((data, (rows, cols)), shape=(n_customers, n_facilities))

    # Force-include the min_cover_cnt nearest candidates for any under-covered customer
    warning_shown = False # set to True once a warning that facilities outside covering range were added was shown
    if min_cover_cnt > 0:
        cover_matrix_lil = cover_matrix.tolil()
        for i in range(n_customers):
            if len(cover_matrix_lil.rows[i]) < min_cover_cnt:
                if not warning_shown:
                    warnings.warn("Facilities outside max. covering duration have been added to guaranteed coverage of"
                                  f"each customer node by at least {min_cover_cnt} facilities. Only proceed if this is "
                                  f"desired behavior.")
                for j in nearest_facils_per_customer[i]:
                    cover_matrix_lil[i, j] = 1
        cover_matrix = cover_matrix_lil.tocsr()
        del cover_matrix_lil
        gc.collect()

    customer_name_to_idx = {name: i for i, name in enumerate(customer_df["Name"])}
    return cover_matrix, customer_name_to_idx


# ──────────────────────────────────────────────────────────────────────────────
# Representative facility selection
# ──────────────────────────────────────────────────────────────────────────────

def get_representative_facilities_vectorized(facility_nodes, dists, facility_candidates):
    """For each road network node that has at least one snapped candidate, select the
    candidate whose snapping distance is closest to the group mean.

    Parameters
    ----------
    facility_nodes : dict
        Maps candidate index to snapped road network node index
    dists : dict
        Maps candidate index to snapping distance in metres
    facility_candidates : dict
        Maps candidate index to (lat, lon)

    Returns
    -------
    candidates_to_snapped_facil_nodes : dict
        Maps representative candidate index to its snapped node
    snapped_facil_nodes_to_candidates : dict
        Maps snapped node to its representative candidate index
    snapped_facil_nodes_to_latlng : dict
        Maps snapped node to the representative candidate's (lat, lon)
    """
    df = pd.DataFrame({
        "candidate": list(facility_nodes.keys()),
        "snapped_node": list(facility_nodes.values()),
        "dist": [dists[c] for c in facility_nodes.keys()],
    })

    means = df.groupby("snapped_node")["dist"].transform("mean")
    df["abs_diff"] = (df["dist"] - means).abs()
    rep_idx = df.groupby("snapped_node")["abs_diff"].idxmin()
    reps = df.loc[rep_idx, ["snapped_node", "candidate"]].copy()
    reps["latlng"] = reps["candidate"].map(facility_candidates)

    candidates_to_snapped_facil_nodes = dict(zip(reps["candidate"], reps["snapped_node"]))
    snapped_facil_nodes_to_candidates = dict(zip(reps["snapped_node"], reps["candidate"]))
    snapped_facil_nodes_to_latlng = dict(zip(reps["snapped_node"], reps["latlng"]))

    return candidates_to_snapped_facil_nodes, snapped_facil_nodes_to_candidates, snapped_facil_nodes_to_latlng


def cluster_candidates_kmeans_dists(coverings_per_snapped_node, snapped_facil_nodes_to_latlng,
                                    customer_list, customer_nodes, precomputed_dists,
                                    cluster_cnt, reps_per_cluster, svd_components=50,
                                    mbk_batch_size=4096, proj_epsg_from="epsg:4326",
                                    proj_epsg_to="epsg:32642", max_dist_value=9999.0,
                                    only_latlng=False):
    """Select representative landing site candidates by KMeans clustering on a combined feature vector of projected
    spatial coordinates and road-network distance similarity.

    The distance feature matrix (candidate x customer) is compressed via TruncatedSVD before clustering to make the
    computation tractable for large candidate sets. Up to reps_per_cluster candidates closest to each cluster centroid
    are selected as representatives.

    Parameters
    ----------
    coverings_per_snapped_node : dict
        Maps snapped node to list of (customer_name, dist_km) pairs
    snapped_facil_nodes_to_latlng : dict
        Maps snapped node to (lat, lon)
    customer_list : list
        Ordered list of all customer names; defines the columns of the distance matrix
    customer_nodes : dict
        Maps customer name to snapped road network node index
    precomputed_dists : dict
        Maps (min_node, max_node) to road-network distance in km
    cluster_cnt : int
        Number of KMeans clusters
    reps_per_cluster : int
        Number of representatives selected per cluster
    svd_components : int
        Number of SVD components for dimensionality reduction of the distance matrix
    mbk_batch_size : int
        Batch size for MiniBatchKMeans
    proj_epsg_from : str
        Source CRS for coordinate projection
    proj_epsg_to : str
        Target projected CRS for coordinate projection
    max_dist_value : float
        Placeholder distance assigned when no road-network distance is available
    only_latlng : bool
        If True, cluster purely on spatial coordinates, ignoring distance features

    Returns
    -------
    representative_candidates : list
        Snapped node IDs of the selected representative facilities
    coverings_np : dict
        Maps snapped node to (customers_array, distances_array); built as a side-effect and reused by extract_needed_coverings
         and add_facilities_for_coverage
    """
    # 1. Convert coverings_per_snapped_node to numpy arrays for fast downstream lookups
    coverings_np = {
        fnode: (
            np.array([cust for cust, _ in pairs]),
            np.array([dist for _, dist in pairs], dtype=object)
        )
        for fnode, pairs in coverings_per_snapped_node.items()
    }
    customers_per_snapped_node = {fnode: coverings_np[fnode][0] for fnode in coverings_np}

    candidates = sorted(customers_per_snapped_node.keys())  # sort for deterministic behavior
    n_candidates = len(candidates)
    n_customers = len(customer_list)

    if n_candidates == 0:
        return [], coverings_np
    if n_candidates <= cluster_cnt:
        # Fewer candidates than requested clusters; return all of them
        return candidates, coverings_np

    # 2. Build dense distance matrix (candidates × customers) and convert to similarity
    X_dist = np.full((n_candidates, n_customers), max_dist_value, dtype=np.float32)
    for i, cand in enumerate(candidates):
        for j, cust in enumerate(customer_list):
            key = (min(cand, customer_nodes[cust]), max(cand, customer_nodes[cust]))
            if key in precomputed_dists:
                X_dist[i, j] = precomputed_dists[key]
    X_sim = np.nan_to_num(1.0 / (1.0 + X_dist), nan=0.0)

    # 3. Dimensionality reduction on the similarity matrix
    svd_k = min(svd_components, max(1, n_customers - 1), max(1, n_candidates - 1))
    X_reduced = TruncatedSVD(n_components=svd_k, random_state=42).fit_transform(X_sim)

    # 4. Project spatial coordinates to metric CRS
    proj = Transformer.from_crs(proj_epsg_from, proj_epsg_to, always_xy=True)
    coords = np.array([
        proj.transform(snapped_facil_nodes_to_latlng[c][1], snapped_facil_nodes_to_latlng[c][0])
        for c in candidates
    ], dtype=np.float32)

    # 5. Standardize both feature blocks and concatenate
    X_cov_scaled = StandardScaler().fit_transform(X_reduced)
    X_coords_scaled = StandardScaler().fit_transform(coords)
    X_final = X_coords_scaled if only_latlng else np.hstack([X_cov_scaled, X_coords_scaled])

    # 6. Cluster and select the reps_per_cluster candidates closest to each centroid
    mbk = MiniBatchKMeans(n_clusters=cluster_cnt, batch_size=mbk_batch_size,
                          reassignment_ratio=0.01, random_state=42)
    labels = mbk.fit_predict(X_final)
    centers = mbk.cluster_centers_

    clusters_to_members = defaultdict(list)
    for idx, lab in enumerate(labels):
        clusters_to_members[int(lab)].append(idx)

    representative_candidates = []
    for lab in range(cluster_cnt):
        members = clusters_to_members.get(lab, [])
        if not members:
            continue
        member_feats = X_final[members]
        dists_to_center = np.linalg.norm(member_feats - centers[lab], axis=1)
        for local_idx in np.argsort(dists_to_center)[:reps_per_cluster]:
            representative_candidates.append(candidates[members[local_idx]])

    return representative_candidates, coverings_np


# Coverage gap filler function

def add_facilities_for_coverage(coverings_json, min_cover_cnt, all_candidates_per_customer,
                                snapped_facil_nodes_to_latlng, lat_lng_to_facil_name, counter,
                                max_covering_duration, customer_nodes, coverings_np,
                                facility_dict, facil_to_snapped_facil, facil_to_latlng,
                                road_dist_inflation_factor, ground_speed, min_cover_dist_per_cust):
    """Greedily add landing sites until every customer is covered by at least min_cover_cnt facilities within the
    maximum covering duration.

    Iterates over customers sorted by ascending coverage count. For each under-covered customer, the closest
    not-yet-selected candidate is evaluated; if it is within the maximum covering duration it is opened, and all other
    customers reachable from it receive additional coverage as a side effect.

    Parameters
    ----------
    coverings_json : dict
        Customer coverings; updated in-place
    min_cover_cnt : int
        Target minimum coverage count per customer
    all_candidates_per_customer : dict
        Maps customer name to a distance-sorted list of (snapped_node, dist_km) pairs
    snapped_facil_nodes_to_latlng : dict
        Maps snapped node to (lat, lon)
    lat_lng_to_facil_name : dict
        Maps (lat, lon) to facility name; used to detect already-opened facilities
    counter : int
        Next available facility index (continues from add_reps_to_facility_dict)
    max_covering_duration : float
        Maximum ground travel duration in hours
    customer_nodes : dict
        Maps customer name to snapped road network node index
    coverings_np : dict
        Maps snapped node to (customers_array, distances_array)
    facility_dict : dict
        Facility dict of lists; updated in-place
    facil_to_snapped_facil : dict
        Maps facility name to snapped node; updated in-place
    facil_to_latlng : dict
        Maps facility name to (lat, lon); updated in-place
    road_dist_inflation_factor : float
        Road distance inflation factor
    ground_speed : float
        Ground travel speed in km/h
    min_cover_dist_per_cust : dict
        Maps customer name to the distance (km) to its closest candidate

    Returns
    -------
    facility_dict : dict
        Updated facility dict
    coverings_json : dict
        Updated coverings_json
    counter : int
        Updated facility index counter
    """
    uncovered = sorted(
        [c for c in coverings_json if len(coverings_json[c]) < min_cover_cnt],
        key=lambda x: len(coverings_json[x])
    )
    additional_facils_added = 0
    cand_ptr = {cust: 0 for cust in uncovered}  # next candidate to try for each customer

    while uncovered:
        cust = uncovered[0]

        if len(coverings_json[cust]) >= min_cover_cnt:
            break

        # No more candidates left for this customer
        if cand_ptr[cust] == len(all_candidates_per_customer[cust]):
            uncovered.pop(0)
            continue

        fnode, _ = all_candidates_per_customer[cust][cand_ptr[cust]]
        lat, lng = snapped_facil_nodes_to_latlng[fnode]

        if (lat, lng) in lat_lng_to_facil_name:
            facil_name = lat_lng_to_facil_name[(lat, lng)]
            facil_already_exists = True
            # If this facility already covers the customer, skip it
            if facil_name in coverings_json[cust]:
                cand_ptr[cust] += 1
                continue
        else:
            facil_name = f"facil_{counter}"
            facil_already_exists = False

        # Skip candidates outside the covering duration when a closer one is feasible
        custs_arr, dists_arr = coverings_np[fnode]
        cust_pos = np.where(custs_arr == cust)[0][0]
        dist_to_cust = dists_arr[cust_pos]
        cust_reachable = road_dist_inflation_factor * min_cover_dist_per_cust[cust] / ground_speed <= max_covering_duration
        if cust_reachable and road_dist_inflation_factor * dist_to_cust / ground_speed > max_covering_duration:
            uncovered.pop(0)
            continue

        # Open the facility (or reuse the existing one) and record coverage
        coverings_json[cust].append(facil_name)

        if not facil_already_exists:
            # Compute coverage for all other customers reachable within the duration limit
            for cust_i, dist_km in zip(custs_arr, dists_arr):
                if cust_i == cust:
                    continue
                if road_dist_inflation_factor * dist_km / ground_speed <= max_covering_duration:
                    coverings_json[cust_i].append(facil_name)

            # Register the new facility
            _append_facility(facility_dict, _empty_facility_row(facil_name, lat, lng))
            facil_to_snapped_facil[facil_name] = fnode
            facil_to_latlng[facil_name] = (lat, lng)
            lat_lng_to_facil_name[(lat, lng)] = facil_name
            additional_facils_added += 1
            counter += 1

        cand_ptr[cust] += 1
        uncovered = sorted([c for c in uncovered if len(coverings_json[c]) < min_cover_cnt],
                           key=lambda x: len(coverings_json[x]))

    return facility_dict, coverings_json, counter


# Candidate generation

def find_facility_candidates(elevation_grid, lat_grid, lng_grid, forbidden_grid, base_path,
                             district_whitelist, dist_to_forbidden_terrain, dist_to_water_terrain,
                             min_slope_threshold, max_slope_threshold, max_elevation,
                             curvature_threshold, landing_site_shape, province_string,
                             max_snapping_dist):
    """Scan the elevation grid for geometrically suitable helicopter landing sites and remove candidates that cannot
    be reached from the road network within max_snapping_dist.

    A grid cell (or submatrix of cells) is accepted as a candidate only if it satisfies all of the following:
    - located inside the buffered boundaries of the whitelisted districts
    - no NaN elevation values
    - maximum elevation ≤ max_elevation
    - slope in range [min_slope_threshold, max_slope_threshold] (the upper cap allows
      cells where elevation data may be unreliable due to treetop artifacts to pass)
    - minimum distance of dist_to_forbidden_terrain cells to forbidden terrain
    - minimum distance of dist_to_water_terrain cells to water bodies
    - snapping distance to the nearest road network node <= max_snapping_dist

    Also loads the road network graph, KD-tree, and coordinate transformer, which are returned to avoid reloading them
    in subsequent pipeline steps.

    Parameters
    ----------
    elevation_grid : np.ndarray
        2-D array of elevation values in metres
    lat_grid : np.ndarray
        1-D array of latitudes for elevation_grid rows
    lng_grid : np.ndarray
        1-D array of longitudes for elevation_grid columns
    forbidden_grid : np.ndarray
        Boolean 2-D mask; True where terrain is unsuitable (steep, dense vegetation, etc.)
    base_path : str
        Root directory of the Afghanistan input data
    district_whitelist : list
        Affected district names; candidates outside these districts (plus an 8 km buffer)
        are discarded
    dist_to_forbidden_terrain : int
        Minimum cell distance to any forbidden terrain cell
    dist_to_water_terrain : int
        Minimum cell distance to any water body cell
    min_slope_threshold : float
        Slope (%) below which the cell passes the slope check
    max_slope_threshold : float
        Slope (%) above which a candidate is also accepted (values between the two thresholds are rejected; values above
        max_slope_threshold pass due to unreliable data)
    max_elevation : float
        Maximum elevation in metres for helicopter operability
    curvature_threshold : float
        Local curvature below which a cell is classified as a flood-prone valley and rejected
    landing_site_shape : list
        [h, w] dimensions (in grid cells) of the submatrix used to assess each candidate
    province_string : str
        Province identifier used to locate the preprocessed road network .npz file
    max_snapping_dist : float
        Maximum road-network snapping distance in metres; candidates exceeding this are removed

    Returns
    -------
    G : igraph.Graph
        Road network graph (edge weights in metres)
    kdtree : scipy.spatial.cKDTree
        KD-tree of road network nodes for nearest-neighbor snapping
    transformer : pyproj.Transformer
        Coordinate transformer from WGS84 to the projected CRS used by the road network
    facility_candidates : dict
        Maps candidate index (1-based) to (lat, lon)
    """
    # 1. Load district boundaries, buffer by 8 km, and build a rasterized district mask
    districts_geojson = gpd.read_file(f"{base_path}/Customer Input Data/geoBoundaries-AFG-ADM2.geojson")
    districts_geojson = (districts_geojson
                         .to_crs(epsg=32642)
                         .assign(geometry=lambda d: d.buffer(8000))
                         .to_crs(epsg=4326))
    districts = districts_geojson[districts_geojson["shapeName"].isin(district_whitelist)].to_crs(epsg=4326)
    district_mask = rasterize_districts(districts, elevation_grid, lat_grid, lng_grid)

    # 2. Precompute slope grid and extend the forbidden terrain mask with flood-prone valleys
    slope_grid = compute_slope_matrix_from_latlon(elevation_grid, lat_grid, lng_grid)
    curvature = compute_curvature_geo(elevation_grid, lat_grid, lng_grid, smooth_sigma=1)
    extended_forbidden_grid = np.logical_or(forbidden_grid, curvature < curvature_threshold)

    # 3. Scan the elevation grid and collect all passing candidates
    h, w = landing_site_shape
    n_rows, n_cols = elevation_grid.shape
    facility_candidates = {}
    cand_iter = 1

    for i in tqdm(range(0, n_rows - h + 1, h), f"Shape {landing_site_shape}"):
        for j in range(0, n_cols - w + 1, w):
            if not district_mask[i, j]:
                continue
            submatrix = elevation_grid[i:i + h, j:j + w]
            if np.isnan(submatrix).any():
                continue
            if submatrix.max() > max_elevation:
                continue
            slope_sub = slope_grid[i:i + h, j:j + w]
            if min_slope_threshold < slope_sub.max() <= max_slope_threshold:
                continue
            submatrix_forbidden = extended_forbidden_grid[
                i - dist_to_forbidden_terrain: i + h + dist_to_forbidden_terrain,
                j - dist_to_forbidden_terrain: j + w + dist_to_forbidden_terrain
            ]
            if submatrix_forbidden.any():
                continue
            submatrix_water = extended_forbidden_grid[
                i - dist_to_water_terrain: i + h + dist_to_water_terrain,
                j - dist_to_water_terrain: j + w + dist_to_water_terrain
            ]
            if submatrix_water.any():
                continue
            facility_candidates[cand_iter] = (lat_grid[i], lng_grid[j])
            cand_iter += 1

    # 4. Load road network and remove candidates too far from the nearest road node
    data = np.load(
        f"{base_path}/Facility Input Data/osm_graph_data_with_terrain_{province_string}.npz",
        allow_pickle=True
    )
    G = ig.Graph(edges=data["edges"], directed=False)
    G.es["weight"] = data["weights"]
    nodes_list = data["nodes"].tolist()
    kdtree = cKDTree(nodes_list)
    transformer = Transformer.from_crs("epsg:4326", "epsg:32642", always_xy=True)

    facility_df_temp = pd.DataFrame({
        "Name": list(facility_candidates.keys()),
        "Latitude": [v[0] for v in facility_candidates.values()],
        "Longitude": [v[1] for v in facility_candidates.values()],
    })
    facility_nodes, _ = batch_snap(facility_df_temp, transformer, kdtree,
                                   max_snapping_dist=max_snapping_dist)

    too_far = [idx for idx, node in facility_nodes.items() if node == -1]
    print(f"Candidates removed due to excessive snapping distance: {len(too_far)}")
    for idx in too_far:
        del facility_candidates[idx]

    # Reindex sequentially starting at 1
    facility_candidates = {i + 1: v for i, (_, v) in enumerate(sorted(facility_candidates.items()))}

    return G, kdtree, transformer, facility_candidates