"""Functions to adjust several characteristics of a given input (i.e., baseline instance) to target parameters.
The following parameters can be adjusted by the functions implemented in this script:

1. routing costs: can be rescaled by a route cost scaling factor using update_cost()
2. facility capacities: can be bounded from above by a target maximum facility capacity via update_facil_caps()
3. affected individuals: are rescaled via update_affected_individs_demands()
4. service_threshold: customers whose closest covering is beyond service_threshold are removed in update_cd_and_st()
5. maximum covering duration: coverings that exceed max_covering_duration are removed in update_cd_and_st()
6. vehicle counts: updated in *_general.csv via update_general_df()
7. p: updated in *_general.csv via update_general_df()



"""
import math


def update_affected_individs_demands(cust_df, affected_individual_factor):
    """Update the number of affected individuals and their demand by rescaling the baseline values with
    affected_individuals_factor.
    Parameters
    ----------
    cust_df : pd.DataFrame
        Customer DataFrame; an updated copy is returned
    affected_individual_factor : float
        Multiplier applied to individual counts and demands

    Returns
    -------
    cust_df : pd.DataFrame
    """
    demand_per_individual = cust_df["Demand"].sum() / cust_df["No. of modeled individuals"].sum()
    for idx in cust_df.index:
        scaled = math.ceil(cust_df.at[idx, "No. of modeled individuals"] * affected_individual_factor)
        cust_df.at[idx, "No. of modeled individuals"] = scaled
        cust_df.at[idx, "Demand"] = demand_per_individual * scaled

    return cust_df

def update_cd_and_st(facil_df, cust_df, coverings, covering_dists, routing_dists, service_threshold_distance,
                     max_covering_distance):
    """Update the service threshold and maximum covering duration. First, all coverings that exceed the target max.
    covering duration are removed, and the list of coverings for all customers that lie outside the service threshold
    is emptied. Then, all uncoverable customers are removed, and all facilities that can no longer cover any customers
    are also removed.
    Parameters
    ----------
    facil_df : pd.DataFrame
        Facility DataFrame; an updated copy is returned
    cust_df : pd.DataFrame
        Customer DataFrame; an updated copy is returned
    coverings : dict
        Maps customer name to list of covering facility names; modified in-place
    covering_dists : dict
        Maps (customer, facility) tuples to road-network distance in km; modified in-place
    routing_dists : dict
        Maps (facility, facility/depot) tuples to haversine distance in km; modified in-place
    service_threshold_distance : float
        Customers whose closest facility exceeds this road-network distance are excluded
    max_covering_distance : float
        Maximum ground travel distance in km (derived from max_covering_duration and road_dist_inflation_factor)

    Returns
    -------
    facil_df : pd.DataFrame
    cust_df : pd.DataFrame
    coverings : dict
    covering_dists : dict
    routing_dists : dict
    """
    # 1. Update coverings.json and covering_dists.json: remove customers outside service threshold, and remove
    # customer-facility coverings outside max. covering duration
    # 1.1 Service threshold filter: mark customers whose closest facility is too far (deletion from coverings will be performed later)
    for cust in coverings:
        if min(covering_dists[cust, f] for f in coverings[cust]) > service_threshold_distance:
            for f in coverings[cust]:
                del covering_dists[cust, f]
            # Set to empty list so remove_uncoverable_customers handles deletion
            coverings[cust] = []

    # 1.2 Covering duration filter: remove customer–facility pairs beyond the duration limit
    pairs_to_remove = [k for k, v in covering_dists.items() if v > max_covering_distance]
    for k in pairs_to_remove:
        del covering_dists[k]
        coverings[k[0]].remove(k[1])

    # 2. Remove now-uncoverable customers and rename the remainder sequentially
    cust_df, coverings, covering_dists = remove_uncoverable_customers(cust_df, coverings, covering_dists)

    # 3. Remove facilities that no longer cover any customer and rename sequentially
    facil_df, coverings, covering_dists, routing_dists = remove_empty_facils(facil_df, coverings, covering_dists,
                                                                             routing_dists)

    return facil_df, cust_df, coverings, covering_dists, routing_dists


def remove_uncoverable_customers(cust_df, coverings, covering_dists):
    """Remove customers whose covering list is empty and rename the remainder sequentially.

    A customer's list becomes empty after service threshold or covering duration filtering
    has removed all its facility pairings.

    Parameters
    ----------
    cust_df : pd.DataFrame
        Customer DataFrame; a filtered copy is returned
    coverings : dict
        Maps customer name to list of covering facility names; modified in-place
    covering_dists : dict
        Maps (customer, facility) tuples to road-network distance in km; modified in-place

    Returns
    -------
    cust_df : pd.DataFrame
    coverings : dict
    covering_dists : dict
    """
    custs_to_remove = [c for c in coverings if not coverings[c]]
    cust_df = cust_df[~cust_df["Name"].isin(custs_to_remove)].copy()
    for c in custs_to_remove:
        del coverings[c]

    # Rename sequentially so IDs remain contiguous after removal
    new_names = {old: f"cust_{i + 1}" for i, old in enumerate(cust_df["Name"])}
    cust_df["Name"] = cust_df["Name"].map(new_names)
    cust_df.reset_index(drop=True, inplace=True)
    coverings = {new_names[k]: v for k, v in coverings.items()}
    covering_dists = {(new_names[k[0]], k[1]): v for k, v in covering_dists.items()}

    return cust_df, coverings, covering_dists


def remove_empty_facils(facil_df, coverings, covering_dists, routing_dists):
    """Remove facilities that cover no customers and rename the remainder sequentially.

    Facilities become empty after covering duration filtering removes all their
    customer–facility pairs. Empty facilities must also be purged from routing_dists
    so the solver never generates routes that visit them.
    Note: we update routing_dists, but not routing_costs, because the latter will be re-computed from scratch
    downstream anyway.

    Parameters
    ----------
    facil_df : pd.DataFrame
        Facility DataFrame; a filtered copy is returned
    coverings : dict
        Maps customer name to list of covering facility names; modified in-place
    covering_dists : dict
        Maps (customer, facility) tuples to road-network distance in km; modified in-place
    routing_dists : dict
        Maps (facility, facility/depot) tuples to haversine distance in km; modified in-place

    Returns
    -------
    facil_df : pd.DataFrame
    coverings : dict
    covering_dists : dict
    routing_dists : dict
    """
    nonempty = {f for facils in coverings.values() for f in facils}
    empty = set(facil_df["Name"]) - nonempty

    facil_df = facil_df[facil_df["Name"].isin(nonempty)].copy()
    routing_dists = {k: v for k, v in routing_dists.items()
                     if k[0] not in empty and k[1] not in empty}

    new_names = {old: f"facil_{i + 1}" for i, old in enumerate(facil_df["Name"])}
    facil_df["Name"] = facil_df["Name"].map(new_names)
    facil_df.reset_index(drop=True, inplace=True)
    coverings = {k: [new_names[f] for f in v] for k, v in coverings.items()}
    covering_dists = {(k[0], new_names[k[1]]): v for k, v in covering_dists.items()}
    routing_dists = {(new_names.get(k[0], k[0]), new_names.get(k[1], k[1])): v
                     for k, v in routing_dists.items()}

    return facil_df, coverings, covering_dists, routing_dists


def update_facil_caps(cust_df, facil_df, coverings, facil_capacity):
    """Recompute facility capacities from the current set of coverable customers.

    Each facility's capacity is set to the minimum of facil_capacity and the total
    demand of all customers it covers (plus a small epsilon for numerical stability).
    Must be called after covering duration filtering so that only valid pairings contribute.

    Parameters
    ----------
    cust_df : pd.DataFrame
        Customer DataFrame with current (already scaled) demands
    facil_df : pd.DataFrame
        Facility DataFrame; Capacity column is updated in-place
    coverings : dict
        Maps customer name to list of covering facility names
    facil_capacity : float
        Hard upper bound on facility capacity in kg

    Returns
    -------
    facil_df : pd.DataFrame
    """
    cust_demands = cust_df.set_index("Name")["Demand"].to_dict()
    max_demand = {name: 0.0 for name in facil_df["Name"]}
    for cust, facils in coverings.items():
        for f in facils:
            max_demand[f] += cust_demands[cust]
    for idx in facil_df.index:
        name = facil_df.at[idx, "Name"]
        facil_df.at[idx, "Capacity"] = min(facil_capacity, round(max_demand[name], 3) + 0.1)
    return facil_df


def update_depot_caps(depot_df, cust_df):
    """Set all depot capacities to the ceiling of total customer demand.

    Depots are uncapacitated in the model; this value is a safe upper bound that
    ensures no depot constraint ever binds.

    Parameters
    ----------
    depot_df : pd.DataFrame
        Depot DataFrame; Capacity column is updated in-place
    cust_df : pd.DataFrame
        Customer DataFrame used to compute total demand

    Returns
    -------
    depot_df : pd.DataFrame
    """
    depot_df["Capacity"] = math.ceil(cust_df["Demand"].sum())
    return depot_df


def update_costs(coverings, covering_dists, routing_dists, routing_cost_scaling,
                 cust_df, depot_df, household_size):
    """Recompute routing and covering costs for the given routing cost scaling factor.

    Routing costs equal the scaled distance plus, for depot-incident arcs, a fixed
    constant term that ensures fewer routes are always preferred over more routes (see
    Appendix B of Hagn et al. (2026)). Covering costs equal the covering distance
    multiplied by the number of households the customer node represents.

    Parameters
    ----------
    coverings : dict
        Maps customer name to list of covering facility names
    covering_dists : dict
        Maps (customer, facility) tuples to road-network distance in km
    routing_dists : dict
        Maps (facility, depot/facility) tuples to haversine distance in km
    routing_cost_scaling : float
        Multiplicative scaling applied to all routing costs
    cust_df : pd.DataFrame
        Customer DataFrame with "No. of modeled individuals" column
    depot_df : pd.DataFrame
        Depot DataFrame with "Name" column; used to zero out depot–depot costs
    household_size : int
        Number of individuals per household; used to weight covering costs

    Returns
    -------
    routing_costs : dict
        Maps (node_i, node_j) tuples to routing cost
    covering_costs : dict
        Maps (customer, facility) tuples to covering cost
    """
    # 1. Separate depot-incident arcs from facility-only arcs and compute max distances
    depot_edges, facil_edges = [], []
    max_depot_dist = max_facil_dist = 0.0
    for k, v in routing_dists.items():
        if k[0].startswith("depot") or k[1].startswith("depot"):
            depot_edges.append(k)
            max_depot_dist = max(max_depot_dist, v)
        else:
            facil_edges.append(k)
            max_facil_dist = max(max_facil_dist, v)

    # Constant term upper-bounds the savings from splitting any single route into two,
    # ensuring the solver always prefers fewer, longer routes (see Appendix B)
    add_term = math.ceil(0.5 * (max_facil_dist + 2 * max_depot_dist))

    routing_costs = {}
    for k in depot_edges:
        routing_costs[k] = round(routing_cost_scaling * (routing_dists[k] + add_term), 3)
    for k in facil_edges:
        routing_costs[k] = round(routing_cost_scaling * routing_dists[k], 3)
    for depot in depot_df["Name"]:
        routing_costs[(depot, depot)] = 0  # depot–depot arcs always have zero cost

    # 2. Covering costs = distance × number of households the node represents
    cust_weights = {
        name: math.ceil(n / household_size)
        for name, n in cust_df.set_index("Name")["No. of modeled individuals"].items()
    }
    covering_costs = {
        (cust, f): round(covering_dists[(cust, f)] * cust_weights[cust], 3)
        for cust, facils in coverings.items()
        for f in facils
    }

    return routing_costs, covering_costs

def update_general_df(general_df, no_vehicles, p, routing_cost_scaling, max_covering_duration, service_threshold,
                      affected_individual_factor):
    """Update dataframe containing general instance information to reflect the current instance.

    Parameters
    ----------
    general_df : pd.DataFrame
        Contains general instance information (of a given baseline instance)
    no_vehicles : int
        Fleet size (number of helicopters)
    p : int
        Maximum number of facility stops per route
    routing_cost_scaling : float
        Multiplicative scaling factor for routing costs
    max_covering_duration : float
        Maximum ground travel duration in hours
    service_threshold : float
        Customers whose closest facility exceeds this duration are excluded
    affected_individual_factor : float
        Multiplier applied to individual counts and demands

    Returns
    -------
    general_df : pd.DataFrame
        Updated general instance information (reflecting the current instance)
    """
    general_df = general_df.astype({
        "routing_cost_scaling_factor": float,
        "max_covering_duration": float,
        "service_threshold": float,
        "affected_individuals_factor": float,
    })
    general_df.at[0, "No. of vehicles"] = no_vehicles
    general_df.at[0, "p"] = p
    general_df.at[0, "routing_cost_scaling_factor"] = routing_cost_scaling
    general_df.at[0, "max_covering_duration"] = max_covering_duration
    general_df.at[0, "service_threshold"] = service_threshold
    general_df.at[0, "affected_individuals_factor"] = affected_individual_factor

    return general_df