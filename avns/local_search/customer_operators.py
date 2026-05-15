"""
Facility string replacement operators for customer route reassignment and local search improvement.

This module implements facility string replacement (also known as greedy string) local search heuristics
that improve solutions iteratively by removing contiguous facility strings from routes, reassigning
affected customers to alternative facilities, and potentially inserting new facility strings to cover
those customers.

Key features of the facility string replacement operators:
- Iteratively removes facility strings and reassigns customers greedily to other facilities
- Uses a simulated annealing criterion (initialized with the current AVNS temperature) to accept
  non-improving moves
- Performs a sequence of moves rather than a single move, unlike traditional local search operators
- Never returns non-changing moves (preserves solution diversity in adaptive heuristics)
- Handles both capacity and accessibility constraints during customer reassignment
- Uses a heap-based priority queue for efficient customer-facility reassignment, where reassignments that have a larger
  potential for cost reduction are evaluated first
- Recomputes insertion positions for closed facilities dynamically as new facilities are opened

All operators assume starting from a feasible solution and follow a common signature for consistency
with the adaptive variable neighborhood search framework. They support multiple string sizes (1, 3, 5)
for flexibility in local search depth.

Call signature
--------------
Every operator follows the shared signature::

    do_facility_string_replacement_move_sizeX(route_datas, dm, cm, p, q, d,
                                              v_cap, node_cap,
                                              ff, cc, cd, fc, ca, ccc, indices, of,
                                              rng, strategy,
                                              curr_temperature, max_moves_per_string)

Parameters
----------
route_datas : list of RouteData
    Current routes representing the solution. Each RouteData exposes:
    - route   : list of node indices, starting and ending at a depot index.
    - cost    : current total route cost (routing + covering costs).
    - distance: current total route distance (equals cost when dm is None).
    - demand  : total demand served by the route.
dm : array-like or None
    Distance matrix. When None, cm is used for both cost and distance evaluations.
cm : array-like
    Cost matrix; cm[i, j] is the traversal cost between nodes i and j.
p : int
    Maximum number of facilities per route.
q : float
    Maximum allowed route distance.
d : array-like
    Demand vector where d[i] is the current demand of node i (facility or depot).
    Updated throughout the operator as facilities are opened/closed and customers reassigned.
v_cap : float
    Vehicle capacity. Required for capacity constraints.
node_cap : array-like
    Per-node capacity array; node_cap[i] is the maximum demand that facility/depot i can handle.
ff : set of int
    "Forced facilities" - facilities that must remain open because they are the only providers
    for certain customers. These facilities cannot be removed by any operator.
cc : dict
    Customer covering information; cc[c] is a set of facility indices that can cover customer c.
cd : array-like
    Customer demand vector; cd[c] is the demand of customer c.
fc : dict
    Facility covering information; fc[f] is a set of customer indices that facility f can cover.
ca : dict
    Customer-facility assignments; ca[f] is a set of customer indices assigned to facility f.
    Modified during the operator.
ccc : dict
    Customer covering costs; ccc[c][f] is the cost of assigning customer c to facility f.
indices : dict
    Index sets for problem nodes. Typically contains:
    - indices['f'] : set of all facility indices
    - indices['d'] : set of all depot indices
of : set of int
    Open facilities (currently active/deployed). Updated during the operator as facilities
    are opened when needed and closed when their strings are removed.
rng : numpy.random.Generator
    Random number generator for stochastic decisions (simulated annealing acceptance).
strategy : LSOPT
    LSOPT.FIRST_ACCEPT returns after finding the first improving move;
    LSOPT.BEST_ACCEPT searches all moves and returns the best one.
curr_temperature : float or None
    Current temperature for simulated annealing criterion. When None, only improving moves
    are accepted (no non-improving acceptance).
max_moves_per_string : dict
    Maximum number of accepted moves per facility string, indexed by string size.
    Used to prevent cyclic behavior where the same string is repeatedly removed.

Returns
-------
Each operator returns a 4-tuple:
    (ca_changes, (route_list, depot_deltas, reduced_depots, total_delta))

- ca_changes : list of (facility, customer_set) or None
    Changed customer assignments. Each tuple contains a facility index and the updated
    set of customers assigned to it. None when no improving move was found.
- route_list : list of RouteData or None
    Updated routes with None entries for unchanged routes. Only changed routes are included
    (or None if no move was found).
- depot_deltas : list of (depot_index, demand_delta) or None
    Signed demand changes per depot resulting from all accepted moves.
- reduced_depots : set or None
    Set of depots whose demand decreased (used for facility opening cost bookkeeping).
- total_delta : float or None
    Total objective improvement achieved by the sequence of moves (negative means cost reduction).

When no move is found, (None, (None, None, None, None)) is returned.
"""
from typing import Any
from copy import deepcopy, copy
from numpy import exp
from avns.data_structures.ls_route_classes import RouteData
from avns.local_search.decorators import LSOPT
from avns.local_search.decorators import receivesroutedatasinput, changescustomerassignments
from avns.eps_config import S_EPS, C_EPS, LARGE_NUM
from avns.utils.route_util import route_objf_only_routing
import heapq


def get_solution_hash(route_datas, ca, delta_route_datas, delta_ca, indices):
    """
    Calculate hash of a solution for non-changing move detection.

    Creates a canonical hash from route data objects and customer assignments to detect
    when a move sequence returns to the input solution, enabling rejection of such moves.

    Parameters
    ----------
    route_datas : list of RouteData
        Original route objects.
    ca : dict
        Original customer-facility assignments.
    delta_route_datas : dict
        Changed routes indexed by route index; keys are route indices with modifications.
    delta_ca : dict
        Changed assignments indexed by facility index; keys are facilities with modifications.
    indices : dict
        Index sets containing indices['f'] (facility indices) and indices['d'] (depot indices).

    Returns
    -------
    int
        Hash value representing the solution state (combination of routes and assignments).
    """
    # 1. Calculate unique identifiers of all routes
    route_identifiers = []
    for idx in range(len(route_datas)):
        if idx in delta_route_datas:
            route = delta_route_datas[idx]
        else:
            route = route_datas[idx]
        route_identifiers.append(route.unique_identifier())

    # 2. Calculate unique identifier for customer assignments
    canonical_ca_copy = {}
    for facil_idx in indices["f"]:
        if facil_idx in delta_ca:
            canonical_ca_copy[facil_idx] = sorted(delta_ca[facil_idx])
        else:
            canonical_ca_copy[facil_idx] = sorted(ca[facil_idx])
    ca_identifyer = hash(tuple(sorted((k, tuple(v)) for k, v in canonical_ca_copy.items())))

    # 3. Concatenate to obtain overall identifier
    route_hashes_sorted = set(sorted(route_identifiers))
    route_hashes_sorted.add(ca_identifyer)
    sol_hash = hash(tuple(route_hashes_sorted))

    return sol_hash


def do_iterated_greedy_string(STRING_SIZE,
                              route_datas, dm, cm, p, q, d,
                              v_cap, node_cap,  # constraints
                              ff, cc, cd, fc, ca, ccc, indices, of, rng,
                              strategy, curr_temperature, max_moves_per_string):
    """
    Perform facility string replacement with a given string size.

    Orchestrates the iterative application of facility string replacement moves,
    managing state across multiple iterations and aggregating improvements.

    Parameters
    ----------
    STRING_SIZE : int
        Target size of facility strings to remove (1, 3, or 5).

    (Other parameters as documented in the script docstring)

    Returns
    -------
    (See script docstring for details)
    """
    # 1. Initialization
    facility_route_index: dict[int, Any] = {f: i for i in range(len(route_datas)) for f in route_datas[i].route[1:-1]}
    route_datas_update = [False for _ in range(len(route_datas))]
    changed_facilities = set()
    # 1.1 Create copies of data structures (shallow copies mostly sufficient because inputs are mostly lists of integers)
    route_datas_copy = deepcopy(route_datas)
    ca_copy = ca.copy()
    d_copy = d.copy()
    of_copy = of.copy()
    depot_demand_deltas = []

    # 1.2 Compute hash of input solution (used to reject moves that would return the input solution, i.e., nonchanging move sequences)
    sol_hash_input = get_solution_hash(route_datas_copy, ca_copy, {}, {}, indices)

    # 2. Perform facility string replacement operator with the given strategy
    (change_applied, new_delta, delta_route_datas, delta_ca_copy, depot_demand_deltas,
     route_datas_update, changed_facilities) = facility_string_replacement_once(STRING_SIZE,
                                                   route_datas, dm, cm, p, q,
                                                   v_cap, node_cap,  # constraints
                                                   ff, cc,  cd, fc, ccc, indices,   # covering information
                                                   facility_route_index, route_datas_update, changed_facilities,
                                                   route_datas_copy, ca_copy, d_copy, of_copy, depot_demand_deltas,
                                                   curr_temperature, sol_hash_input, rng, strategy, max_moves_per_string)
    best_delta = new_delta

    # 3. Implement route and ca changes described by delta_route_datas and delta_ca_copy
    for ri in delta_route_datas:
        route_datas_copy[ri] = delta_route_datas[ri]
    for ca in delta_ca_copy:
        ca_copy[ca] = delta_ca_copy[ca]

    # 4. If any route was updated, return changes
    if any(route_datas_update):
        # 4.1 Construct return list with None entries except for the changed route at index i
        return_list = [route_datas_copy[i] if route_datas_update[i] else None for i in range(len(route_datas))]

        # 4.2 Compute depots with reduced demands
        d_demand_delta_total = {dep: 0 for dep, _ in depot_demand_deltas if dep in indices['d']}
        for dep, demand_delta in depot_demand_deltas:
            if dep in indices['d']:
                d_demand_delta_total[dep] += demand_delta
        reduced_demand_depots = {dep for dep, d_delta in d_demand_delta_total.items() if d_delta < 0}

        ca_changes = [(f, ca_copy[f]) for f in changed_facilities]

        return ca_changes, (return_list,
                            depot_demand_deltas,
                            reduced_demand_depots,
                            best_delta)
    return None, (None, None, None, None)


def compute_cheapest_insertion_points(cm, connect_current_string, closed_facilities):
    """
    Compute the cheapest insertion point for each closed facility into the current route structure.

    Parameters
    ----------
    cm : array-like
        Cost matrix; cm[i, j] is the traversal cost between nodes i and j.
    connect_current_string : list of int
        Current facility string including depot boundaries: [depot, facil_1, ..., facil_k, depot].
    closed_facilities : list of int
        Facilities not currently in the route (candidates for insertion).

    Returns
    -------
    dict
        Dictionary mapping each closed facility to [insertion_position, insertion_cost_delta],
        where insertion_position is the index in connect_current_string where the facility should
        be inserted, and insertion_cost_delta is the cost change from the insertion.
    """
    cheapest_insertion_points = {}  # keys: facility indices, values: [insertion_position, cost_delta]
    insertion_points = {}  # temporary storage for all insertion positions per facility
    for new_f in closed_facilities:
        insertion_points[new_f] = {i: (- cm[connect_current_string[i - 1], connect_current_string[i]]
                            + cm[connect_current_string[i - 1], new_f]
                            + cm[new_f, connect_current_string[i]])
                           for i in range(1, len(connect_current_string))}
        min_insertion_pos, min_insertion_cost = min(insertion_points[new_f].items(), key = lambda x: x[1])
        cheapest_insertion_points[new_f] = [min_insertion_pos, min_insertion_cost]

    return cheapest_insertion_points


def compute_scores(node_cap, fc, cc, cd, ccc, string, reassign_customers, ca_copy, delta_ca_copy, potential_open_facilities,
                  same_route_open_facilities, other_route_facilities, closed_facilities, cheapest_insertion_points,
                            route_datas_copy, delta_route_datas,
                            try_route_demand_deltas):
    """
    Compute assignment scores for each customer-facility pair during reassignment.

    Scores consist of two components: (1) covering cost delta (difference between old and new
    assignment costs) and (2) for closed facilities only, demand-weighted share of facility
    insertion costs. These weighted scores prioritize assignments that minimize both covering
    costs and facility opening costs.

    Parameters
    ----------
    node_cap : array-like
        Per-node capacity; node_cap[i] is max demand that facility/depot i can accommodate.
    fc : dict
        Facility covering information; fc[f] is a set of customer indices that facility f can cover.
    cc : dict
        Customer covering information; cc[c] is a set of facility indices that can cover customer c.
    cd : array-like
        Customer demand vector; cd[c] is the demand of customer c.
    ccc : dict
        Customer covering costs; ccc[c][f] is the cost of assigning customer c to facility f.
    string : list of int
        Facilities being removed from the route.
    reassign_customers : set of int
        Customers currently assigned to string facilities and requiring reassignment.
    ca_copy : dict
        Original customer-facility assignments.
    delta_ca_copy : dict
        Changed assignments indexed by facility; keys are facilities with modifications.
    potential_open_facilities : set of int
        Facilities not yet open (candidates for opening during reassignment).
    same_route_open_facilities : set of int
        Open facilities in the same route (can accept additional customers).
    other_route_facilities : set of int
        Open facilities in other routes (can accept customers with depot/vehicle capacity permitting).
    closed_facilities : list of int
        Facilities not currently in the route (potential_open_facilities as a list).
    cheapest_insertion_points : dict
        Precomputed insertion costs for each closed facility; maps facility to [position, cost_delta].
    route_datas_copy : list of RouteData
        Original route objects.
    delta_route_datas : dict
        Changed routes indexed by route index; keys are route indices with modifications.
    try_route_demand_deltas : dict
        Accumulated demand changes for each route during reassignment.

    Returns
    -------
    dict
        Dictionary mapping each customer c to a dictionary of (facility, score) pairs,
        where score is a float combining covering cost and insertion cost components.
    """
    # 1. Initialization
    cost_delta_scores = {}
    # 1.1 For each closed facility: pre-calculate the maximum demand coverable by the facility, given the set of
    # customers that needs to be reassigned (used to weight facility opening costs downstream)
    maximum_coverable_demand = {}
    for alt_f in potential_open_facilities:
        if alt_f in closed_facilities:
            maximum_coverable_demand[alt_f] = min(node_cap[alt_f], sum([cd[c_alt] for c_alt in
                                                                        reassign_customers.intersection(fc[alt_f])]))

    # 1.2 Precompute current demand for each route index
    curr_demand_per_ridx = {}
    for ridx in range(len(route_datas_copy)):
        if ridx in delta_route_datas:
            route_data = delta_route_datas[ridx]
        else:
            route_data = route_datas_copy[ridx]
        curr_demand_per_ridx[ridx] = route_data.demand + try_route_demand_deltas[ridx]

    # 2. Compute scores for each customer currently assigned to a to-be-removed facility and each facility
    for fr in string:
        # 2.1 Get customer assignments of to-be-removed facility
        if fr in delta_ca_copy:
            # Customer assignments changed -> get assignment info from delta_ca_copy
            relevant_ca_copy = delta_ca_copy
        else:
            relevant_ca_copy = ca_copy
        # 2.2 Compute scores
        for c in relevant_ca_copy[fr]:
            cost_delta_scores[c] = {}
            # 2.2.1 Get all facilities to which c might be reassigned (i.e., all facils that can cover c)
            relevant_facils = cc[c].intersection(other_route_facilities.union(same_route_open_facilities).union(potential_open_facilities))
            for alt_f in relevant_facils:
                # 2.2.2 Compute scores: differentiate between open and closed facilities
                # a) Facility is closed: score = customer covering cost savings + demand-weighted share of facility opening costs
                if alt_f in closed_facilities:
                    cost_delta_scores[c][alt_f] = cheapest_insertion_points[alt_f][1] * (cd[c] / maximum_coverable_demand[alt_f])
                    # Add customer covering costs
                    cost_delta_scores[c][alt_f] += ccc[c][alt_f] - ccc[c][fr]

                # b) Facility is open: score = customer covering cost savings
                else:
                    cost_delta_scores[c][alt_f] = ccc[c][alt_f] - ccc[c][fr]

    return cost_delta_scores


def check_assignment_feasibility(cd, dm, d_copy, v_cap, node_cap, p, q, C_EPS, c, new_f, open_facils_c,
                                 other_route_facilities_c, closed_facilities, try_demand_deltas, delta_route_datas, try_route_demand_deltas,
                                 route_datas_copy,  facility_route_index, connect_current_string, skeleton_route_length,
                                 skeleton_route_dist, route_idx, route, cheapest_insertion_points):
    """
    Check if a customer can be reassigned to a facility without violating constraints.

    Validates facility capacity, vehicle capacity, depot capacity, and route length/distance constraints
    depending on whether the target facility is already open, open in another route, or closed.

    Parameters
    ----------
    cd : array-like
        Customer demand vector; cd[c] is the demand of customer c.
    dm : array-like or None
        Distance matrix. When None, cost matrix (cm) is used instead.
    d_copy : array-like
        Current demand vector (facilities and depots).
    v_cap : float
        Vehicle capacity.
    node_cap : array-like
        Per-node capacity; node_cap[i] is max demand that facility/depot i can accommodate.
    p : int
        Maximum number of facilities per route.
    q : float
        Maximum allowed route distance.
    C_EPS : float
        Capacity tolerance for floating-point comparisons.
    c : int
        Customer index being checked for reassignment.
    new_f : int
        Facility to which customer c would be assigned.
    open_facils_c : set of int
        Open facilities that can cover customer c.
    other_route_facilities_c : set of int
        Open facilities in other routes that can cover customer c.
    closed_facilities : list of int
        Facilities not currently in the route (potential insertions).
    try_demand_deltas : dict
        Accumulated demand changes during current reassignment.
    delta_route_datas : dict
        Changed routes indexed by route index.
    try_route_demand_deltas : dict
        Accumulated demand changes for each route.
    route_datas_copy : list of RouteData
        Original route objects.
    facility_route_index : dict
        Maps each open facility to its route index.
    connect_current_string : list of int
        Current facility string including depot boundaries.
    skeleton_route_length : int
        Current number of facilities in the route skeleton (before string insertion).
    skeleton_route_dist : float
        Current routing distance of the route skeleton.
    route_idx : int
        Index of the route containing the removed string.
    route : list of int
        Current route sequence.
    cheapest_insertion_points : dict
        Precomputed insertion positions and costs for closed facilities.

    Returns
    -------
    tuple
        (feasible, route_index, depot, insertion_pos, insertion_dist, facility_type)
        - feasible : bool - Whether the assignment is feasible.
        - route_index : int or None - Route index where customer would be served.
        - depot : int or None - Depot serving this route.
        - insertion_pos : int or None - Position in route for closed facilities (None for open).
        - insertion_dist : float or None - Distance cost for closed facility insertion (None for open).
        - facility_type : str or None - One of {"open_same_route", "open_other_route", "closed"}.
    """
    # 1. Base case: new_f is already open => need to check everything except q constraint
    if new_f in open_facils_c:
        # 1.1 Always check facility capacity
        if cd[c] + d_copy[new_f] + try_demand_deltas[new_f] - C_EPS > node_cap[new_f]:
            return False, None, None, None, None, None
        # 1.2 If new_f is in other route: also check depot and vehicle capacity
        if new_f in other_route_facilities_c:
            ftype = "open_other_route"
            # 1.2.1 Get route info
            ridx = facility_route_index[new_f]
            if ridx in delta_route_datas:
                route2_data = delta_route_datas[ridx]
            else:
                route2_data = route_datas_copy[ridx]
            rdep = route2_data.depot
            # 1.2.2 Check depot capacity and vehicle capacity
            if (cd[c] + route2_data.demand + try_route_demand_deltas[ridx] - C_EPS > v_cap or
                    cd[c] + d_copy[rdep] + try_demand_deltas[rdep] - C_EPS > node_cap[rdep]):
                return False, None, None,  None, None, None
        # 1.3 For same route facilities: define some auxiliary info required downstream
        else:
            ftype = "open_same_route"
            ridx = route_idx
            rdep = route[0]
        # 1.4 Set additional dummy values
        min_pos = None
        min_routing_dist = None

    # 2. New_f is currently closed => only need to validate q constraint
    # Note: we do not need to check vehicle capacity, because closed facilities are inserted at the position of the
    # previously removed string and thus, the demand of the corresponding route will not exceed its prior level
    elif new_f in closed_facilities:
        ftype = "closed"
        # 2.1 Get insertion cost and position of new facility (note: cheapest_insertion_points is always kept up to date!)
        (min_pos, min_routing_cost) = cheapest_insertion_points[new_f]
        if dm is None:
            min_routing_dist = min_routing_cost
        else:
            min_routing_dist = (- dm[connect_current_string[min_pos - 1], connect_current_string[min_pos]]
                                + dm[connect_current_string[min_pos - 1], new_f]
                                + dm[new_f, connect_current_string[min_pos]])

        # 2.2 Check p and q constraints
        if skeleton_route_length + 1 > p:
            return False, None, None, None, None, None
        if skeleton_route_dist + min_routing_dist > q:
            return False, None, None, None, None, None
        # 2.3 Get auxiliary info
        ridx = route_idx
        rdep = route[0]

    else:
        # Sanity check
        raise Exception(f"Facility {new_f} is neither open nor closed")

    return True, ridx, rdep, min_pos, min_routing_dist, ftype


def compute_string_cost(cm, dm, start, end, new_string, best_new_string_cost, best_delta_per_route,
                        best_delta_routing_per_route, best_delta_dist_per_route, string_cost_routing, string_cost_covering, route_idx):
    """
    Compute the routing cost of a new facility string and update accumulated cost deltas.

    Updates cost and distance delta dictionaries for the route affected by the facility string insertion.

    Parameters
    ----------
    cm : array-like
        Cost matrix; cm[i, j] is the traversal cost between nodes i and j.
    dm : array-like or None
        Distance matrix. When None, cm is used for both cost and distance evaluations.
    start : int
        Node index before the string (typically a depot).
    end : int
        Node index after the string (typically a depot).
    new_string : list of int
        Facilities to insert between start and end.
    best_new_string_cost : float
        Accumulated cost for string so far.
    best_delta_per_route : dict
        Maps route index to cumulative cost delta for that route.
    best_delta_routing_per_route : dict
        Maps route index to cumulative routing cost delta.
    best_delta_dist_per_route : dict
        Maps route index to cumulative distance delta.
    string_cost_routing : float
        Cost of the removed string's routing.
    string_cost_covering : float
        Cost of the removed string's customer assignments.
    route_idx : int
        Index of the route being modified.

    Returns
    -------
    tuple
        (best_new_string_cost, best_delta_per_route, best_delta_routing_per_route,
         best_delta_dist_per_route, delta)
        - delta : float - Overall improvement as (new cost) - (old routing cost + old covering cost).
    """
    # 1. If new string is not empty: compute full routing cost change
    if len(new_string) > 0 :
        new_string_cost = (sum(cm[new_string[k], new_string[k + 1]] for k in range(len(new_string) - 1))
                           + cm[start, new_string[0]]
                           + cm[new_string[-1], end])
        if dm is None:
            new_string_dist = new_string_cost
        else:
            new_string_dist = (sum(dm[new_string[k], new_string[k + 1]] for k in range(len(new_string) - 1))
                               + dm[start, new_string[0]]
                               + dm[new_string[-1], end])
        best_new_string_cost += new_string_cost
        best_delta_per_route[route_idx] += new_string_cost
        best_delta_routing_per_route[route_idx] += new_string_cost
        best_delta_dist_per_route[route_idx] += new_string_dist

    # 2. Else: can simplify computation
    else:
        best_new_string_cost += cm[start, end]
        best_delta_per_route[route_idx] += cm[start, end]
        best_delta_routing_per_route[route_idx] += cm[start, end]
        if dm is None:
            best_delta_dist_per_route[route_idx] += cm[start, end]
        else:
            best_delta_dist_per_route[route_idx] += dm[start, end]

    # 3. Compute overall delta as new string cost - old string cost
    delta = best_new_string_cost - (string_cost_routing + string_cost_covering)

    return best_new_string_cost, best_delta_per_route, best_delta_routing_per_route, best_delta_dist_per_route, delta


def apply_move(of_copy, ca_copy, d_copy, string, facility_route_index, route_idx, pre_string, new_string, post_string,
               r_l, r_d, r_dist, string_cuts_not_checked, customer_reassignments,
               delta_ca_copy, delta_route_datas, depot_demand_deltas, try_demand_deltas, try_changed_facilities, try_changed_depots,
               try_changed_route_indices, try_route_demand_deltas, new_facilities, changed_facilities, route_datas_update, best_delta_per_route,
               best_delta_dist_per_route, route_datas_copy, indices, sol_hash_input, cd):
    """
    Apply a facility string replacement move to the solution.

    Performs all bookkeeping for removing a facility string, reassigning customers, and potentially
    inserting a new facility string. Validates the move returns a changing solution (not identical to input).

    Parameters
    ----------
    of_copy : set of int
        Open facilities (modified in-place).
    ca_copy : dict
        Original customer-facility assignments (read-only, modifications through delta_ca_copy).
    d_copy : array-like
        Demand vector (modified in-place).
    string : list of int
        Facility string being removed from the route.
    facility_route_index : dict
        Maps each open facility to its route index (modified in-place).
    route_idx : int
        Index of the route containing the removed string.
    pre_string : list of int
        Facilities in the route before the removed string.
    new_string : list of int
        Replacement facilities to insert (subset of original string + closed facilities).
    post_string : list of int
        Facilities in the route after the removed string.
    r_l : float
        Original route cost.
    r_d : float
        Original route demand.
    r_dist : float
        Original route distance.
    string_cuts_not_checked : list of int
        Facilities that still need evaluation (modified in-place).
    customer_reassignments : list of (facility, customer) tuples
        All customer reassignments decided during this move.
    delta_ca_copy : dict
        Changed customer assignments indexed by facility (modified in-place).
    delta_route_datas : dict
        Changed routes indexed by route index (modified in-place).
    depot_demand_deltas : list of (depot, demand_delta) tuples (modified in-place)
        Accumulated demand changes across all accepted moves.
    try_demand_deltas : dict
        Temporary demand changes made during this move.
    try_changed_facilities : set of int
        Facilities whose assignments changed during this move.
    try_changed_depots : set of int
        Depots whose demands changed during this move.
    try_changed_route_indices : set of int
        Route indices that changed during this move.
    try_route_demand_deltas : dict
        Temporary route demand changes.
    new_facilities : set of int
        Newly opened facilities during this move.
    changed_facilities : set of int
        All facilities that have been modified across all moves (modified in-place).
    route_datas_update : list of bool
        Flags indicating which routes were updated (modified in-place).
    best_delta_per_route : dict
        Cost deltas for each affected route during this move.
    best_delta_dist_per_route : dict
        Distance deltas for each affected route during this move.
    route_datas_copy : list of RouteData
        Original route objects (read-only).
    indices : dict
        Index sets containing facility and depot indices.
    sol_hash_input : int
        Hash of input solution (used to reject non-changing moves).
    cd : array-like
        Customer demand vector.

    Returns
    -------
    tuple or list
        On acceptance (move is changing):
            tuple: (of_copy, d_copy, delta_ca_copy, string_cuts_not_checked, facility_route_index,
                    depot_demand_deltas, delta_route_datas, changed_facilities, route_datas_update, False)
        On rejection (move would return input solution):
            list: [snapshot_of_copy, snapshot_d_copy, snapshot_delta_ca_copy, snapshot_string_cuts,
                   snapshot_facility_route_index, snapshot_depot_deltas, snapshot_delta_routes,
                   snapshot_changed_facilities, snapshot_route_updates, True]
    """
    # 1. Snapshot all mutable state before any changes (needed in case changes would return the input solution)
    snapshot = [copy(of_copy), copy(d_copy), {k: copy(v) for k, v in delta_ca_copy.items()}, copy(string_cuts_not_checked),
                copy(facility_route_index), copy(depot_demand_deltas), copy(delta_route_datas),
                copy(changed_facilities), copy(route_datas_update), True]

    # 2. Update the general parameters and customer assignments
    # 2.1 Update facility status
    for s in string:
        delta_ca_copy[s] = set()
        of_copy.remove(s)  # Facility is now closed
        facility_route_index[s] = None
        if not s == string[0] and s in string_cuts_not_checked:
            string_cuts_not_checked.remove(s)

    # 2.2 Update customer assignments
    for new_f, c in customer_reassignments:
        if new_f not in delta_ca_copy:
            delta_ca_copy[new_f] = copy(ca_copy[new_f])
        delta_ca_copy[new_f].add(c)  # Facility is now open

    for s in new_facilities:
        of_copy.add(s)  # Facility is now open
        facility_route_index[s] = route_idx
        if s not in string_cuts_not_checked:
            string_cuts_not_checked.append(s)  # Facility is opened and not yet checked

    # 2.3 Update the depot and facility demand deltas
    for changed_f in sorted(try_changed_facilities):  # Sort to ensure replay consistency
        d_copy[changed_f] += try_demand_deltas[changed_f]
        depot_demand_deltas.append((changed_f, try_demand_deltas[changed_f]))
    for changed_d in sorted(try_changed_depots):  # Sort to ensure replay consistency
        d_copy[changed_d] += try_demand_deltas[changed_d]
        depot_demand_deltas.append((changed_d, try_demand_deltas[changed_d]))

    # 3. Remember all facilities for which something changed (customer assignments, position, route)
    changed_facilities.update(sorted(try_changed_facilities))

    # 4. Update RouteData objects and store in delta_route_datas
    for route_index in sorted(try_changed_route_indices):  # Sort to ensure replay consistency
        route_datas_update[route_index] = True
        if route_index == route_idx:
            delta_route_datas[route_idx] = RouteData(pre_string + new_string + post_string,
                                                     r_l + best_delta_per_route[route_index],
                                                     r_dist + best_delta_dist_per_route[route_index],
                                                     r_d + try_route_demand_deltas[route_idx])
        else:
            # Reduce demand of route, keep all other things
            if route_index in delta_route_datas:
                delta_route_datas[route_index] = RouteData(
                    delta_route_datas[route_index].route,
                    delta_route_datas[route_index].cost + best_delta_per_route[route_index],
                    delta_route_datas[route_index].distance + best_delta_dist_per_route[route_index],
                    delta_route_datas[route_index].demand + try_route_demand_deltas[route_index],
                    depot_dist_swaps=delta_route_datas[route_index].depot_dist_swaps)
            else:
                delta_route_datas[route_index] = RouteData(
                    route_datas_copy[route_index].route,
                    route_datas_copy[route_index].cost + best_delta_per_route[route_index],
                    route_datas_copy[route_index].distance + best_delta_dist_per_route[route_index],
                    route_datas_copy[route_index].demand + try_route_demand_deltas[route_index],
                    depot_dist_swaps=route_datas_copy[route_index].depot_dist_swaps)

    # 5. If new solution hash matches hash of input solution: move is non-changing -> reject it
    sol_hash = get_solution_hash(route_datas_copy, ca_copy, delta_route_datas, delta_ca_copy, indices)
    if sol_hash == sol_hash_input:
        return snapshot

    return (of_copy, d_copy, delta_ca_copy, string_cuts_not_checked, facility_route_index, depot_demand_deltas,
            delta_route_datas, changed_facilities, route_datas_update, False)


def update_scores(new_f, min_pos, cc, fc, ccc, valid_scores, heap, reassign_customers, cc_per_cust,
                  connect_current_string, cm, cd, node_cap, cheapest_insertion_points):
    """
    Update reassignment scores after opening a previously closed facility.

    Two classes of scores are updated: (1) newly opened facility (new_f) where score is purely
    the covering cost delta (no insertion cost since facility is now embedded in the string),
    and (2) remaining closed facilities where insertion costs may change due to the new facility's
    presence in the route.

    Parameters
    ----------
    new_f : int
        Facility that was just opened and inserted into the route.
    min_pos : int
        Position in connect_current_string where new_f was inserted.
    cc : dict
        Customer covering information; cc[c] is a set of facilities that can cover customer c.
    fc : dict
        Facility covering information; fc[f] is a set of customers that facility f can cover.
    ccc : dict
        Customer covering costs; ccc[c][f] is the cost of assigning customer c to facility f.
    valid_scores : dict
        Maps (facility, customer) tuples to their current scores (modified in-place).
    heap : list
        Min-heap of (score, facility, customer) tuples (modified in-place via heappush).
    reassign_customers : set of int
        Customers waiting to be assigned (read-only).
    cc_per_cust : dict
        Maps each to-be-reassigned customer to their original covering cost (read-only).
    connect_current_string : list of int
        Current facility string including depot boundaries (modified: new_f inserted at min_pos).
    cm : array-like
        Cost matrix; cm[i, j] is the traversal cost between nodes i and j.
    cd : array-like
        Customer demand vector; cd[c] is the demand of customer c.
    node_cap : array-like
        Per-node capacity; node_cap[i] is max demand that facility/depot i can accommodate.
    cheapest_insertion_points : dict
        Maps each closed facility to [insertion_position, insertion_cost_delta] (modified in-place).

    Returns
    -------
    tuple
        (valid_scores, heap, updated_insertion_points)
        - valid_scores : updated scores dictionary
        - heap : updated heap with new entries for changed scores
        - updated_insertion_points : dict mapping closed facilities to updated [position, cost] pairs
    """
    # 1. Update scores for the newly opened facility new_f (now open, so no insertion cost share)
    for c in cc_per_cust:
        if c in reassign_customers and new_f in cc[c]:
            new_dlta = ccc[c][new_f] - cc_per_cust[c]
            valid_scores[(new_f, c)] = new_dlta
            heapq.heappush(heap, (new_dlta, new_f, c))

    # 2. Update scores for remaining closed facilities
    #    Inserting new_f at min_pos replaces an edge with two edges through new_f
    #    Only facilities affected by this change need recomputation
    left  = connect_current_string[min_pos - 1]       # Pre-insertion neighbors
    right = connect_current_string[min_pos + 1]   # Post-insertion neighbors

    updated_insertion_points = {}
    for facil, (prev_pos, prev_cost) in cheapest_insertion_points.items():
        if prev_pos == min_pos:
            # 2.1 Facility's best insertion was on the now-split edge: recompute fully over new string
            new_insertion_costs = {i: (- cm[connect_current_string[i - 1], connect_current_string[i]]
                                        + cm[connect_current_string[i - 1], facil]
                                        + cm[facil, connect_current_string[i]])
                                   for i in range(1, len(connect_current_string))}
            new_min_pos, new_min_cost = min(new_insertion_costs.items(), key = lambda x: x[1])
        else:
            # 2.2 Edge at min_pos is gone; adjust position if necessary
            shifted_pos = prev_pos + 1 if prev_pos > min_pos else prev_pos
            # 2.3 Compute candidate new edges through the newly inserted facility
            cost_via_new_f_left  = - cm[left,  new_f]  + cm[left,  facil] + cm[facil, new_f]
            cost_via_new_f_right = - cm[new_f, right]  + cm[new_f, facil] + cm[facil, right]
            candidate_new = min(cost_via_new_f_left, cost_via_new_f_right)
            candidate_new_pos = min_pos if cost_via_new_f_left <= cost_via_new_f_right else min_pos + 1

            if candidate_new < prev_cost:
                new_min_cost = candidate_new
                new_min_pos  = candidate_new_pos
            else:
                new_min_cost = prev_cost
                new_min_pos  = shifted_pos

        updated_insertion_points[facil] = (new_min_pos, new_min_cost)

        # 2.4 Recompute scores for this facility
        coverable_custs = reassign_customers.intersection(fc[facil])
        if not coverable_custs:
            continue
        max_coverable = min(node_cap[facil], sum(cd[c] for c in coverable_custs))
        for c in coverable_custs:
            new_dlta = new_min_cost * (cd[c] / max_coverable) + (ccc[c][facil] - cc_per_cust[c])
            valid_scores[(facil, c)] = new_dlta
            heapq.heappush(heap, (new_dlta, facil, c))

    return valid_scores, heap, updated_insertion_points


def facility_string_replacement_once(STRING_SIZE, route_datas, dm, cm, p, q,
                       v_cap, node_cap,
                       ff, cc, cd, fc, ccc, indices,
                       facility_route_index, route_datas_update, changed_facilities,
                       route_datas_copy, ca_copy, d_copy, of_copy, depot_demand_deltas,
                       curr_temperature, sol_hash_input, rng, strategy, max_moves_per_string):
    """
    Perform a single iteration of the facility string replacement operator.

    This is the core function implementing the facility string replacement heuristic. It performs
    a full sequence of moves on multiple facility strings, rather than a single atomic move.

    Algorithm summary:
    1. Iterates through facility strings in the current solution (ordered by facility index)
    2. Computes customer-facility scores consisting of the maximum potential covering cost savings plus a share of
       facility opening costs (i.e., routing cost increases arising when inserting the facility into the current solution)
       weighted by the customer demand and the facility capacity
    3. For each string: removes it, collects affected customers, and reassigns them greedily based on the aforementioned
       scores
    4. Dynamically constructs a new facility string by inserting closed facilities as customers
       are successfully assigned (facility opening is "on-demand")
    5. Employs simulated annealing criterion to potentially accept non-improving moves based on
       current AVNS temperature
    6. Rejects moves that would return identical solutions (enforces solution diversity requirement)
    7. Continues iterating through strings until no more improving moves are found or all strings
       have been evaluated sufficiently often

    Key variables during reassignment loop:
    - string : the facility string being removed
    - reassign_customers : set of customers whose facilities are removed (shrinks as customers assigned)
    - new_string : the replacement facility string under construction (grows as closed facilities opened)
    - new_facilities : closed facilities opened during this move (subset of new_string)
    - new_string contains: (1) forced facilities from removed string, (2) dynamically added closed facilities

    Parameters
    ----------
    STRING_SIZE : int
        Target size of facility strings to remove (1, 3, or 5).
    (Other parameters as described in the module docstring)

    Returns
    -------
    tuple
        (change_applied, best_delta, delta_route_datas, delta_ca_copy, depot_demand_deltas,
         route_datas_update, changed_facilities) [see docstring]
    """
    # 1. Initialize
    # 1.1 Lists of strings that were not checked for replacement since last change (indexed by their first facility)
    string_cuts_not_checked = sorted(list(of_copy.copy()))  # Sort to ensure replay consistency
    rng.shuffle(string_cuts_not_checked)  # Shuffle to avoid order-bias by operator

    # 1.2 Move acceptance tracking
    no_accepted_moves_per_string = {f: 0 for f in indices["f"]}
    total_no_accepted_moves = 0

    best_delta = 0

    # 1.3 Create dictionaries that store changes on all input variables with content (i.e., ca_copy and route_datas)
    # that should not be mutated during this function call
    delta_ca_copy = {}
    delta_route_datas = {}

    change_applied = False
    # 2. Iteratively try to remove cuts until (a) all strings have been checked or (b) each string was replaced sufficiently often
    while len(string_cuts_not_checked) > 0:

        f = string_cuts_not_checked.pop(0)
        # 2.1 Skip if first facility is forced (i.e., it covers customers that cannot be covered by any other facility)
        if f in ff:
            continue
        # 2.2 Reject string evaluations if string with initial facility has already been evaluated often enough (needed for cycle breaking)
        if no_accepted_moves_per_string[f] >= max_moves_per_string[STRING_SIZE]:
            continue

        # 2.3 Get route index and unpack route
        route_idx = facility_route_index[f]
        if route_idx in delta_route_datas:
            # Get route info from delta list if changes on it have been made before
            route, r_l, r_dist, r_d, _ = delta_route_datas[route_idx]
        else:
            route, r_l, r_dist, r_d, _ = route_datas_copy[route_idx]

        f_i = route.index(f)

        # 2.4 Get string
        # Compute start -> string -> end
        # Rules: len(route) >= STRING_SIZE + 2 -> All strings must have length STRING_SIZE
        #        len(route) <  STRING_SIZE + 2 -> only strings with length = len(route) - 2
        if f_i <= len(route) - (STRING_SIZE + 1):
            # It is possible to take a string of size STRING_SIZE
            string = route[f_i:f_i + STRING_SIZE]
            start = route[f_i - 1]
            end = route[f_i + STRING_SIZE]
            pre_string = route[:f_i]
            post_string = route[f_i + STRING_SIZE:]
        else:
            if len(route) < (STRING_SIZE + 2) and f_i == 1:
                # Small route -> take string with all facilities in route
                string = route[1:-1]
                start = route[0]
                end = route[-1]
                pre_string = route[:1]
                post_string = route[-1:]
            else:
                continue  # Get next string

        # 2.5 Get the total cost of the string
        # 2.5.1 Facility routing costs
        string_cost_routing = (sum(cm[string[k], string[k + 1]] for k in range(len(string) - 1))
                       + cm[start, string[0]]
                       + cm[string[-1], end])
        # 2.5.2 Customer assignment costs
        string_cost_covering = 0
        for fr in string:
            if fr in delta_ca_copy:
                string_cost_covering += sum([ccc[c][fr] for c in delta_ca_copy[fr]])
            else:
                string_cost_covering += sum([ccc[c][fr] for c in ca_copy[fr]])

        # 2.6 Get the set of deleted customers that have to be reassigned, and their current covering costs
        reassign_customers = set()
        cc_per_cust = {}  # Keys: customers to be reassigned, values: current covering cost
        for fr in string:
            if fr in delta_ca_copy:
                for rc in delta_ca_copy[fr]:
                    reassign_customers.add(rc)
                    cc_per_cust[rc] = ccc[rc][fr]
            else:
                for rc in ca_copy[fr]:
                    reassign_customers.add(rc)
                    cc_per_cust[rc] = ccc[rc][fr]

        # 2.7 Compute facility sets
        # 2.7.1 All facilities that could support at least one reassign_customers (candidates for reassignment)
        all_potential_facilities = set.union(*[cc[c] for c in reassign_customers])

        # 2.7.2 Get total to-be-reassigned demand and minimum reassignable demand for each facility
        reassign_demand = sum(cd[c] for c in reassign_customers)
        reassign_min_cd_per_facil = {}
        for fff in all_potential_facilities.intersection(of_copy - set(route[1:-1])):
            reassign_min_cd_per_facil[fff] = min([cd[c] for c in reassign_customers.intersection(fc[fff])])
        for fff in all_potential_facilities.intersection((set(route[1:-1]) - set(string))):
            reassign_min_cd_per_facil[fff] = min([cd[c] for c in reassign_customers.intersection(fc[fff])])

        # 2.7.3 Get potential facilities that are open in a separate route and are not "full"
        other_route_facilities = set()
        for new_f in (all_potential_facilities.intersection(of_copy - set(route[1:-1]))):
            new_f_route_index = facility_route_index[new_f]
            if new_f_route_index in delta_route_datas:
                # Get route info from delta list if changes on it have been made before
                route2_data = delta_route_datas[new_f_route_index]
            else:
                route2_data = route_datas_copy[new_f_route_index]
            residual_capacity = min(node_cap[new_f] - d_copy[new_f],
                                    v_cap - route2_data.demand,
                                    node_cap[route2_data.depot] - d_copy[route2_data.depot])
            # Only store facil if residual capacity is enough to cover at least one additional customer
            if residual_capacity >= reassign_min_cd_per_facil[new_f]:
                other_route_facilities.add(new_f)

        # 2.7.4 Same as 2.7.3, but for same-route facilities
        same_route_open_facilities = {fff for fff
                                      in ((set(route[1:-1]) - set(string)).intersection(all_potential_facilities))
                                      if node_cap[fff] - d_copy[fff] >= reassign_min_cd_per_facil[fff]}

        # 2.7.5 Facilities not already opened (opened facilities are not considered later)
        potential_open_facilities = (all_potential_facilities
                                     - ff.intersection(string)
                                     - all_potential_facilities.intersection(of_copy - set(string)))

        # 2.8 Initialize customer reassignments, new_string (where closed facilities will be inserted)
        # and current skeleton routes
        customer_reassignments = []  # List of tuples (new_f, c) for each customer c reassigned to new_f
        new_string = [facil for facil in string if facil in ff]  # List of new string, preserve ff order
        # Remember skeleton route (used for q constraint validation)
        skeleton_route_curr = pre_string + new_string + post_string  # Also includes re-inserted forced facilities

        # 2.9 Define variables that will temporarily store solution changes made during the current string removal
        # Note: once the string was replaced successfully, these variables are used to update the RouteData objects
        # comprising the current solution object
        new_facilities = set()  # Newly opened facilities
        try_changed_facilities = {f for f in string}  # All facilities that have their assignments changed
        try_changed_depots = {route[0]}  # All depots from which routes start that had some change
        try_changed_route_indices = {route_idx}  # All route indices that had some change
        try_demand_deltas = ({other_f: 0 for other_f in all_potential_facilities} |  # Changes in demands for depots and facilities
                             {r_depot: 0 for r_depot in {d_index for d_index in indices["d"] if d_copy[d_index] > 0}})
        try_route_demand_deltas = {index: 0 for index in range(len(route_datas))}  # Changes in demands for routes

        # 2.10 Remove demand from removed customers (facilities in string, depot and route)
        for string_f in string:
            try_demand_deltas[string_f] += - d_copy[string_f]
        try_demand_deltas[route[0]] += - reassign_demand
        try_route_demand_deltas[route_idx] += - reassign_demand

        # 2.11 Pre-calculate cost of skeleton route (needed for checking q constraints)
        if q < LARGE_NUM:
            if dm is None:
                skeleton_route_dist = route_objf_only_routing(skeleton_route_curr, cm)
            else:
                skeleton_route_dist = route_objf_only_routing(skeleton_route_curr, dm)
        # If q constraint is inactive: set value to 0 instead (constraint will always be satisfied anyway)
        else:
            skeleton_route_dist = 0
        # Track skeleton route length
        skeleton_route_length = len(route) - 2 - len(string) + len(new_string)

        # 2.12 Define cost of new best string, and incrementally increase it whenever assignment or facility opening
        # decisions are made
        best_new_string_cost = 0

        # 2.13 Remember cost and dist changes for each route
        best_delta_per_route = {ri: 0 for ri in range(len(route_datas))}
        best_delta_routing_per_route = {ri: 0 for ri in range(len(route_datas))}
        best_delta_covering_per_route = {ri: 0 for ri in range(len(route_datas))}
        best_delta_dist_per_route = {ri: 0 for ri in range(len(route_datas))}
        # Cost change for current route is initialized as routing cost of string + covering cost for all customers
        # covered by string
        best_delta_per_route[route_idx] = - (string_cost_routing + string_cost_covering)
        best_delta_routing_per_route[route_idx] = - string_cost_routing
        best_delta_covering_per_route[route_idx] = - string_cost_covering
        if dm is None:
            best_delta_dist_per_route[route_idx] = - (sum(cm[string[k], string[k + 1]] for k in range(len(string) - 1))
                                                    + cm[start, string[0]] + cm[string[-1], end])
        else:
            best_delta_dist_per_route[route_idx] = - (sum(dm[string[k], string[k + 1]] for k in range(len(string) - 1))
                                                    + dm[start, string[0]] + dm[string[-1], end])

        # 3. Remove string and try replacing it

        # 3.1 First assign all fixed customers to their fixed facility in ff
        for facil in ff.intersection(string):
            for c in fc[facil].intersection(reassign_customers):
                if cc[c] == {facil}:
                    new_facilities.add(facil)
                    same_route_open_facilities.add(facil)
                    customer_reassignments.append((facil, c))
                    reassign_customers.remove(c)
                    try_demand_deltas[facil] += cd[c]
                    try_demand_deltas[route[0]] += cd[c]
                    try_route_demand_deltas[route_idx] += cd[c]
                    best_new_string_cost += ccc[c][facil]
                    best_delta_per_route[route_idx] += ccc[c][facil]
                    best_delta_covering_per_route[route_idx] += ccc[c][facil]

        # 3.2 Compute facility scores (and necessary datastructures)
        # 3.2.1 Compute cheapest insertion point for all closed facilities
        closed_facilities = list(potential_open_facilities.copy())
        connect_current_string = [start] + new_string + [end]
        cheapest_insertion_points = compute_cheapest_insertion_points(cm, connect_current_string, closed_facilities)

        # 3.3 Compute score for each customer-facility pair (consisting of maximum covering cost delta
        # and share of opening costs [latter only relevant for closed facilities])
        cust_covering_scores = compute_scores(node_cap, fc, cc, cd, ccc, string, reassign_customers, ca_copy,
                                                       delta_ca_copy, potential_open_facilities, same_route_open_facilities,
                                                       other_route_facilities, closed_facilities, cheapest_insertion_points,
                                                       route_datas_copy, delta_route_datas, try_route_demand_deltas)

        # 3.4 Build heap structure to access cust-facil pairs (cheaper to update when new facilities are opened and score change)
        # Sort first to ensure canonical initial order, so replays are consistent
        heap = sorted([(dlta, new_f, c) for c in cust_covering_scores for new_f, dlta in cust_covering_scores[c].items()])
        heapq.heapify(heap)

        # 3.5 Track "current valid score" for each (c, f) pair
        # These are needed to identify when to skip an element picked from the heap queue (because its delta value changed)
        valid_scores = {(new_f, c): dlta for (dlta, new_f, c) in heap}

        # 3.6 Iterate over facility-customer tuples and try to assign the customer to the facility
        candidate_cnt_per_cust = {c: len(cust_covering_scores[c]) for c in cust_covering_scores}  # Number of not yet checked facils per customer
        while heap:
            dlta, new_f, c = heapq.heappop(heap)

            # 3.6.1 Skipping criteria
            # a) Skip if stale (score has been updated since this entry was pushed)
            if valid_scores.get((new_f, c)) != dlta:
                continue

            # b) Skip customers that are already assigned
            if c not in reassign_customers:
                continue

            # 3.6.2 Termination criteria
            # a) Break if all customers have been assigned
            if reassign_customers == set():
                break

            # b) If there are no possible coverings left for any yet-to-be-reassigned customer: move is infeasible => break
            if min(candidate_cnt_per_cust.values()) <= 0:
                if min(candidate_cnt_per_cust.values()) < 0:  # Should never happen
                    raise Exception("Negative number of covering candidates")
                break

            # 3.6.3 Update number of not yet checked facilities for customer c
            candidate_cnt_per_cust[c] -= 1

            # 3.6.4 Get list of open facilities that can cover c and subsets of same and other route facilities
            open_facils_c = other_route_facilities.union(same_route_open_facilities).intersection(cc[c])
            other_route_facilities_c = other_route_facilities.intersection(cc[c])

            # 3.6.5 Check if assigning new_f to c is feasible
            (assignment_is_feasible, ridx, rdep, min_pos,
             min_routing_dist, ftype) = check_assignment_feasibility(cd, dm, d_copy, v_cap, node_cap,  p, q, C_EPS, c,
                                                                     new_f, open_facils_c, other_route_facilities_c,
                                                                     closed_facilities, try_demand_deltas,  delta_route_datas,
                                                                     try_route_demand_deltas, route_datas_copy,
                                                                     facility_route_index, connect_current_string,
                                                                     skeleton_route_length, skeleton_route_dist,
                                                                     route_idx, route, cheapest_insertion_points)

            # 3.6.6 If assignment is feasible: assign customer to facility and update all relevant datastructures
            if assignment_is_feasible:
                # a) Update some delta information that is always updated the same way, independent of
                # whether new_f is currently closed or opened in same/other route
                customer_reassignments.append((new_f, c))
                try_demand_deltas[new_f] += cd[c]
                try_changed_facilities.add(new_f)
                best_new_string_cost += ccc[c][new_f]
                reassign_customers.remove(c)
                del candidate_cnt_per_cust[c]

                # b) Update information that is based on route index and depot
                try_route_demand_deltas[ridx] += cd[c]
                try_demand_deltas[rdep] += cd[c]
                best_delta_per_route[ridx] += ccc[c][new_f]
                best_delta_covering_per_route[ridx] += ccc[c][new_f]

                # c) Update facility type-specific information
                # case I) new_f is in other route: remember changed depot and route index
                if new_f in other_route_facilities_c:
                    try_changed_depots.add(rdep)
                    try_changed_route_indices.add(ridx)

                # case II) new_f is closed
                if new_f in closed_facilities:
                    new_string.insert(min_pos - 1, new_f)
                    connect_current_string.insert(min_pos, new_f)
                    # Change facility sets
                    potential_open_facilities.remove(new_f)
                    same_route_open_facilities.add(new_f)
                    closed_facilities.remove(new_f)
                    new_facilities.add(new_f)
                    # Update cost and length of skeleton route
                    skeleton_route_dist += min_routing_dist
                    skeleton_route_length += 1

                    # d) Update and re-sort list of covering possibilities
                    # Note: only necessary if facil was closed, because otherwise, scores do not change
                    valid_scores, heap, cheapest_insertion_points = update_scores(new_f, min_pos, cc, fc, ccc, valid_scores, heap,
                                                                                  reassign_customers, cc_per_cust,
                                                           connect_current_string, cm, cd, node_cap, cheapest_insertion_points)

        # 3.7 If at least one customer could not be assigned: move is infeasible => continue with next string
        if reassign_customers != set():
            continue

        # 3.8 If all customers are reassigned: compute cost of new string and update cost deltas
        best_new_string_cost, best_delta_per_route, best_delta_routing_per_route, best_delta_dist_per_route, delta = compute_string_cost(cm, dm, start,
                                                            end, new_string, best_new_string_cost, best_delta_per_route, best_delta_routing_per_route,
                                                            best_delta_dist_per_route, string_cost_routing, string_cost_covering,
                                                                                                           route_idx)

        # 3.9 Simulated annealing step: Check string acceptance based on SA criteria
        accept_move = delta + S_EPS < 0
        # 3.9.1 If move would be non-improving: perform SA step to check solution acceptance
        if curr_temperature is not None and not accept_move:
            prob_accept = min(exp(-(delta) / curr_temperature), 1)  # Need min() to catch case that delta in (-S_eps, 0)
            accept_move = rng.choice(a=[True, False], p=[prob_accept, 1 - prob_accept])

        # 3.10 If move is accepted: apply it
        if accept_move:
            no_accepted_moves_per_string[f] += 1
            total_no_accepted_moves += 1
            change_applied = True

            # Apply move and check if move is non-changing
            (of_copy, d_copy, delta_ca_copy, string_cuts_not_checked, facility_route_index, depot_demand_deltas,
            delta_route_datas, changed_facilities, route_datas_update, move_rejected) = apply_move(of_copy, ca_copy, d_copy, string,
                                                facility_route_index, route_idx, pre_string, new_string, post_string,
                                                r_l, r_d, r_dist, string_cuts_not_checked, customer_reassignments,
                                                delta_ca_copy, delta_route_datas, depot_demand_deltas, try_demand_deltas,
                                                try_changed_facilities, try_changed_depots, try_changed_route_indices,
                                                try_route_demand_deltas, new_facilities, changed_facilities,
                                                route_datas_update, best_delta_per_route, best_delta_dist_per_route, route_datas_copy,
                                                                                                 indices, sol_hash_input, cd)

            # 3.11 If move was not rejected: update best_delta
            # Note: we do not allow returning to the input solution to ensure that the operator always returns a changing move
            # Also, to prevent cyclic behavior, we increase the accepted move count, even if move_rejected = True
            if not move_rejected:
                best_delta += delta

            # 3.12 Break if only one move should be found
            if strategy == LSOPT.FIRST_ACCEPT:
                break

    return change_applied, best_delta, delta_route_datas, delta_ca_copy, depot_demand_deltas, route_datas_update, changed_facilities


@receivesroutedatasinput
@changescustomerassignments
def do_facility_string_replacement5_move(route_datas, dm, cm, p, q, d,
                                    v_cap, node_cap,
                                    ff, cc, cd, fc, ca, ccc, indices, of,
                                    rng, strategy,
                                    curr_temperature, max_moves_per_string):
    """
    Facility string replacement operator with string size 5.

    Removes and replaces facility strings of size 5 from routes. For routes shorter than
    7 facilities (5 + 2 for depot endpoints), uses all available facilities in the route.

    IMPORTANT: This operator modifies customer assignments, opened facilities, and demands
    (ca, d, of are changed, also route_datas is modified).

    Returns
    -------
    tuple
        (ca_changes, (route_list, depot_deltas, reduced_depots, total_delta))
        See module docstring for detailed descriptions of each return component.
    """
    return do_iterated_greedy_string(
        5,
        route_datas, dm, cm, p, q, d,
        v_cap, node_cap,
        ff, cc, cd, fc, ca, ccc, indices, of, rng,
        strategy, curr_temperature, max_moves_per_string)


@receivesroutedatasinput
@changescustomerassignments
def do_facility_string_replacement3_move(route_datas, dm, cm, p, q, d,
                                    v_cap, node_cap,
                                    ff, cc, cd, fc, ca, ccc, indices, of,
                                    rng, strategy,
                                    curr_temperature, max_moves_per_string):
    """
    Facility string replacement operator with string size 3.

    Removes and replaces facility strings of size 3 from routes. For routes shorter than
    5 facilities (3 + 2 for depot endpoints), uses all available facilities in the route.

    IMPORTANT: This operator modifies customer assignments, opened facilities, and demands
    (ca, d, of are changed, also route_datas is modified).

    Returns
    -------
    tuple
        (ca_changes, (route_list, depot_deltas, reduced_depots, total_delta))
        See module docstring for detailed descriptions of each return component.
    """
    return do_iterated_greedy_string(
        3,
        route_datas, dm, cm, p, q, d,
        v_cap, node_cap,
        ff, cc, cd, fc, ca, ccc, indices, of, rng,
        strategy, curr_temperature, max_moves_per_string)


@receivesroutedatasinput
@changescustomerassignments
def do_facility_string_replacement1_move(route_datas, dm, cm, p, q, d,
                                    v_cap, node_cap,
                                    ff, cc, cd, fc, ca, ccc, indices, of,
                                    rng, strategy,
                                    curr_temperature, max_moves_per_string):
    """
    Facility string replacement operator with string size 1.

    Removes and replaces facility strings of size 1 from routes. Effectively removes a single
    facility at a time and reassigns its customers to alternative facilities.

    IMPORTANT: This operator modifies customer assignments, opened facilities, and demands
    (ca, d, of are changed, also route_datas is modified).

    Returns
    -------
    tuple
        (ca_changes, (route_list, depot_deltas, reduced_depots, total_delta))
        See module docstring for detailed descriptions of each return component.
    """
    return do_iterated_greedy_string(
        1,
        route_datas, dm, cm, p, q, d,
        v_cap, node_cap,
        ff, cc, cd, fc, ca, ccc, indices, of, rng,
        strategy, curr_temperature, max_moves_per_string)