"""Functions to compute routing and covering costs and distances for the Afghanistan case study instances, and to write
the results to disk as JSON files.

Routing costs and distances are based on haversine distances between facilities and depots.
Covering costs and distances are based on road-network distances between customers and facilities, using precomputed
distances from the facility construction pipeline.

The main entry point for external callers is construct_cost_and_dist_json(). The remaining functions are internal helpers
called by construct_cost_and_dist_json().
"""

import json
import math
import igraph as ig
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
from afg_instance_generation.utils.geodata import haversine_vectorized
from afg_instance_generation.utils.road_graph import batch_snap


def prepare_data(base_path, province_string, facility_df, customer_df):
    """Load the road network and snap facility and customer nodes to their nearest road network nodes.

    Parameters
    ----------
    base_path : str
        Root directory of the Afghanistan input data
    province_string : str
        Province identifier used to locate the preprocessed road network .npz file
    facility_df : pd.DataFrame
        Facility nodes with columns "Name", "Latitude", "Longitude"
    customer_df : pd.DataFrame
        Customer nodes with columns "Name", "Latitude", "Longitude"

    Returns
    -------
    facility_nodes : dict
        Maps facility name to its snapped road network node index
    facil_snapping_dists : dict
        Maps facility name to its snapping distance in metres
    customer_nodes : dict
        Maps customer name to its snapped road network node index
    cust_snapping_dists : dict
        Maps customer name to its snapping distance in metres
    """
    # 1. Load the preprocessed road network
    data = np.load(
        f"{base_path}/Facility Input Data/osm_graph_data_with_terrain_{province_string}.npz",
        allow_pickle=True
    )
    G = ig.Graph(edges=data["edges"], directed=False)
    G.es["weight"] = data["weights"]  # edge weights are distances in metres

    # 2. Build a KD-tree and coordinate transformer for nearest-node snapping
    kdtree = cKDTree(data["nodes"].tolist())
    transformer = Transformer.from_crs("epsg:4326", "epsg:32642", always_xy=True)

    # 3. Snap facilities and customers to their nearest road network nodes
    facility_nodes, facil_snapping_dists = batch_snap(facility_df, transformer, kdtree)
    customer_nodes, cust_snapping_dists = batch_snap(customer_df, transformer, kdtree)

    return facility_nodes, facil_snapping_dists, customer_nodes, cust_snapping_dists


def compute_routing_cost_dists(facility_df, depot_df):
    """Compute haversine-based routing distances and costs for all facility–facility and
    depot–facility arc pairs.

    Routing distances equal the haversine distance between nodes. Routing costs equal the
    haversine distance plus a fixed constant term for any arc incident to a depot. The
    constant term is derived from the maximum facility–facility and depot–facility distances
    (see Appendix B of Hagn et al. (2026)) and ensures that splitting one route into two
    always increases total routing cost, i.e., fewer routes are always preferred.

    Facility–facility arc costs equal their haversine distances (no constant term).
    Depot–depot arcs are included with zero distance and zero cost.

    Parameters
    ----------
    facility_df : pd.DataFrame
        Facility nodes with columns "Name", "Latitude", "Longitude"
    depot_df : pd.DataFrame
        Depot nodes with columns "Name", "Latitude", "Longitude"

    Returns
    -------
    routing_costs : dict
        Maps "node_i, node_j" arc keys to routing cost in km
    routing_dists : dict
        Maps "node_i, node_j" arc keys to haversine distance in km
    """
    print("Computing routing distances and costs...")

    facility_names = facility_df["Name"].to_numpy()
    depot_names = depot_df["Name"].to_numpy()
    lat_fac, lon_fac = facility_df["Latitude"].to_numpy(), facility_df["Longitude"].to_numpy()
    lat_dep, lon_dep = depot_df["Latitude"].to_numpy(), depot_df["Longitude"].to_numpy()

    # 1. Facility–facility distances: costs equal distances (no constant term)
    fac_fac_dists = haversine_vectorized(lat_fac, lon_fac, lat_fac, lon_fac)
    fac_fac_dict = {
        f"{fac_i}, {fac_j}": round(fac_fac_dists[i, j], 3)
        for i, fac_i in enumerate(facility_names)
        for j, fac_j in enumerate(facility_names)
        if i != j
    }
    routing_costs = dict(fac_fac_dict)
    routing_dists = dict(fac_fac_dict)

    # 2. Depot–facility distances (symmetric; stored in both directions)
    dep_fac_dists = haversine_vectorized(lat_dep, lon_dep, lat_fac, lon_fac)
    dep_fac_dist_dict = {
        f"{depot_names[i]}, {facility_names[j]}": round(dep_fac_dists[i, j], 3)
        for i in range(len(depot_names))
        for j in range(len(facility_names))
    }
    dep_fac_dist_dict.update({
        f"{facility_names[j]}, {depot_names[i]}": round(dep_fac_dists[i, j], 3)
        for i in range(len(depot_names))
        for j in range(len(facility_names))
    })
    # Depot–depot arcs are zero-distance (helicopters return to the same depot)
    dep_fac_dist_dict.update({f"{d}, {d}": 0 for d in depot_names})
    routing_dists.update(dep_fac_dist_dict)

    # 3. Depot–facility costs: add the constant term that penalises route splitting
    # The term upper-bounds the savings from splitting any single route into two
    # (see Appendix B of Hagn et al. (2026) for the derivation)
    add_term = math.ceil(0.5 * (fac_fac_dists.max() + 2 * dep_fac_dists.max()))
    dep_fac_cost_dict = {
        f"{depot_names[i]}, {facility_names[j]}": round(add_term + dep_fac_dists[i, j], 3)
        for i in range(len(depot_names))
        for j in range(len(facility_names))
    }
    dep_fac_cost_dict.update({
        f"{facility_names[j]}, {depot_names[i]}": round(add_term + dep_fac_dists[i, j], 3)
        for i in range(len(depot_names))
        for j in range(len(facility_names))
    })
    dep_fac_cost_dict.update({f"{d}, {d}": 0 for d in depot_names})
    routing_costs.update(dep_fac_cost_dict)

    return routing_costs, routing_dists


def compute_covering_costs_dists(base_path, province_string, facility_df, customer_df,
                                 coverings, precomputed_dists, household_size):
    """Compute road-network-based covering distances and household-weighted covering costs
    for all customer–facility pairs in coverings.

    Road-network distances are fetched from precomputed_dists (computed during facility construction) and increased by
    the snapping distances of both the customer and the facility node. Covering costs equal the distance multiplied by
    the number of households represented by the customer node, serving as a proxy for total beneficiary ground
    travel burden.

    Parameters
    ----------
    base_path : str
        Root directory of the Afghanistan input data
    province_string : str
        Province identifier used to locate the preprocessed road network .npz file
    facility_df : pd.DataFrame
        Facility nodes with columns "Name", "Latitude", "Longitude"
    customer_df : pd.DataFrame
        Customer nodes with columns "Name", "Latitude", "Longitude",
        "No. of modeled individuals"
    coverings : dict
        Maps each customer name to its list of covering facility names
    precomputed_dists : dict
        Maps (min_node, max_node) road network node pairs to distance in km; produced by create_facility_dict()
    household_size : int
        Number of individuals per household; used to convert individual counts to household counts for cost weighting

    Returns
    -------
    covering_costs : dict
        Maps "customer, facility" keys to household-weighted covering cost in km
    covering_dists : dict
        Maps "customer, facility" keys to covering distance in km
    """
    facility_nodes, facil_snapping_dists, customer_nodes, cust_snapping_dists = (
        prepare_data(base_path, province_string, facility_df, customer_df)
    )

    # Customer weight = number of households the node represents
    cust_weights = customer_df.set_index("Name")["No. of modeled individuals"].to_dict()
    cust_weights = {c: math.ceil(n / household_size) for c, n in cust_weights.items()}

    covering_costs = {}
    covering_dists = {}
    for cust, facils in coverings.items():
        for facil in facils:
            fnode = facility_nodes[facil]
            cnode = customer_nodes[cust]
            # Fetch precomputed road-network distance and add both snapping offsets;
            # snapping distances are in metres, so divide by 1000 to convert to km
            key = (min(cnode, fnode), max(cnode, fnode))
            dist_km = (precomputed_dists[key]
                       + (facil_snapping_dists[facil] + cust_snapping_dists[cust]) / 1000)
            covering_dists[f"{cust}, {facil}"] = round(dist_km, 3)
            covering_costs[f"{cust}, {facil}"] = round(dist_km * cust_weights[cust], 3)

    return covering_costs, covering_dists


def construct_cost_and_dist_json(to_path, inst_name, facility_df, depot_df, customer_df,
                              base_path, coverings, precomputed_dists, province_string,
                              household_size, max_covering_distance):
    """Compute all routing and covering costs and distances for a single instance and write them to disk as four JSON files.

    The four output files written to to_path are:
    - <inst_name>_costs.json          – routing costs (facility–facility and depot–facility)
    - <inst_name>_distances.json      – routing distances
    - <inst_name>_covering_costs.json – household-weighted covering costs
    - <inst_name>_covering_dists.json – covering distances

    A sanity check verifies that no covering distance exceeds max_covering_distance
    before writing any output.
    Note: while file <inst_name>_covering_dists.json is not needed to solve the instance, it can be used to ex-post
    analyze results (e.g., empirical distributions of travel distances for customer-facility coverings that were
    selected by a given solution)

    Parameters
    ----------
    to_path : str
        Output directory for the four JSON files
    inst_name : str
        Instance name; used as the base filename for all output files
    facility_df : pd.DataFrame
        Facility nodes with columns "Name", "Latitude", "Longitude"
    depot_df : pd.DataFrame
        Depot nodes with columns "Name", "Latitude", "Longitude"
    customer_df : pd.DataFrame
        Customer nodes with columns "Name", "Latitude", "Longitude", "No. of modeled individuals"
    base_path : str
        Root directory of the Afghanistan input data
    coverings : dict
        Maps each customer name to its list of covering facility names
    precomputed_dists : dict
        Maps (min_node, max_node) road network node pairs to distance in km
    province_string : str
        Province identifier used to locate the preprocessed road network .npz file
    household_size : int
        Number of individuals per household
    max_covering_distance : float
        Maximum permitted covering distance in km; used for the sanity check
    """
    # 1. Routing costs and distances (haversine-based)
    routing_costs, routing_dists = compute_routing_cost_dists(facility_df, depot_df)

    # 2. Covering costs and distances (road-network-based)
    covering_costs, covering_dists = compute_covering_costs_dists(base_path, province_string, facility_df, customer_df,
                                                                  coverings, precomputed_dists, household_size)

    # 3. Sanity check: no covering distance may exceed the maximum covering distance
    print("Sanity check: verifying no covering distance exceeds the maximum...")
    max_dist = max(covering_dists.values())
    if max_dist > max_covering_distance:
        raise Exception(
            f"At least one covering distance exceeds the maximum: "
            f"{max_dist} > {max_covering_distance} km"
        )

    # 4. Write all four JSON files to disk
    print("Storing JSON files...")
    outputs = {
        f"{inst_name}_costs.json": routing_costs,
        f"{inst_name}_distances.json": routing_dists,
        f"{inst_name}_covering_costs.json": covering_costs,
        f"{inst_name}_covering_dists.json": covering_dists,
    }
    for filename, data in outputs.items():
        with open(f"{to_path}/{filename}", "w") as f:
            json.dump(data, f)

    print("Cost and distance JSON files written.")