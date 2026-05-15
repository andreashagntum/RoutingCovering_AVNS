"""Auxiliary functions used during operator computation.

This module provides helper functions for:
  - Inter-route move validation and comparison (2-opt* moves)
  - Cross-string candidate finding and filtering (vectorized)
  - Delta cost and distance computation for batch moves
  - Solution correctness validation and debugging

# The is_sorted() function proposed in this file are adapted from VeRyPy
# (https://github.com/yorak/VeRyPy), by Jussi Rasku, under the MIT License.
# Original copyright (c) 2021 Jussi Rasku. All rights reserved.

"""

import numpy as np
from avns.eps_config import C_EPS
import io
import sys
from contextlib import redirect_stdout
import avns.utils.route_util as route_util
from avns.utils.route_util import route_objf_only_routing
from itertools import permutations
from avns.local_search.decorators import ALL_ROUTES_INPUT_OPERATORS


# ---------------------------------------------------------------------------
# Inter-route helper functions
# ---------------------------------------------------------------------------

def compare_routes_2optstar(i, j, route1_data, route2_data, move_option):
    """Check if a 2-opt* move produces no net change to the routes.

    A move is considered non-changing if the new routes (after the 2-opt*
    operation) are identical to the input routes (possibly swapped or reversed).

    Parameters
    ----------
    i : int
        First position index in route1.
    j : int
        Second position index in route1.
    route1_data : RouteData
        RouteData object containing route sequence for first route.
    route2_data : RouteData
        RouteData object containing route sequence for second route.
    move_option : int
        Type of 2-opt* variant (1 or 2) determining how routes are recombined.

    Returns
    -------
    bool
        True if the move produces no net change (is non-improving), False otherwise.
    """
    # 1. Extract and compute old and new route sequences
    route1_old = route1_data.route
    route2_old = route2_data.route

    if move_option == 1:
        # 2. First 2-opt* variant: swap and reverse specific boundaries
        route1_new = route1_data.route[:i + 1] + route2_data.route[j::-1]
        route2_new = route1_data.route[:i:-1] + route2_data.route[j + 1:]
    elif move_option == 2:
        # 3. Second 2-opt* variant: alternative recombination
        route1_new = route1_data.route[:i + 1] + route2_data.route[j + 1:]
        route2_new = route1_data.route[:i:-1] + route2_data.route[j::-1]
    else:
        return False

    # 4. Normalize routes by reversing if customer nodes are out of order (enables comparison)
    route1_old = _normalize_route_for_comparison(route1_old)
    route2_old = _normalize_route_for_comparison(route2_old)
    route1_new = _normalize_route_for_comparison(route1_new)
    route2_new = _normalize_route_for_comparison(route2_new)

    # 5. Check if routes match (considering both original and swapped orderings)
    return (route1_old == route1_new and route2_old == route2_new) or \
           (route1_old == route2_new and route2_old == route1_new)


def _normalize_route_for_comparison(route):
    """Reverse a route if necessary to enable canonical comparison.

    Routes with internal node ordering issues are reversed to a canonical form
    for consistent comparison across move variants.

    Parameters
    ----------
    route : list
        Route sequence [depot, ..., facilities, ..., depot].

    Returns
    -------
    list
        Normalized route (possibly reversed).
    """
    if len(route) > 2 and route[1] > route[-2]:
        return list(reversed(route))
    return route


def cross_string_find_candidates_pruned(route1_data, route2_data, v_cap, node_cap,
                                        r1_d, r2_d, route1, route2, d, p):
    """Find compatible substring pairs for cross-route exchange moves.

    Identifies all substring pairs from two routes that can be swapped without
    violating vehicle capacity, depot capacity, or route length (p) constraints.
    Note that distance constraints (q) are validated by the caller after this
    function returns.

    Parameters
    ----------
    route1_data : RouteData
        Prefix demand and distance arrays for route1.
    route2_data : RouteData
        Prefix demand and distance arrays for route2.
    v_cap : float or None
        Maximum vehicle capacity; None if unconstrained.
    node_cap : dict or None
        Dict mapping node IDs to capacity limits; None if unconstrained.
    r1_d : float
        Current total demand in route1.
    r2_d : float
        Current total demand in route2.
    route1 : list
        Sequence of facility/depot nodes in route1 [depot, ..., depot].
    route2 : list
        Sequence of facility/depot nodes in route2 [depot, ..., depot].
    d : array-like
        Demand array indexed by node ID.
    p : int
        Maximum number of facilities allowed per route.

    Returns
    -------
    tuple
        15-element tuple containing indices, endpoints, and precomputed deltas:
        (a_list, aa_list, b_list, bb_list, e_list, ee_list, f_list, ff_list,
         i_list, j_list, k_list, l_list, substring_dist1_list,
         substring_dist2_list, demand_delta1_list)
        Each list contains one entry per candidate move. Returns (None, ..., None)
        if no valid candidates exist.
    """
    # 1. Initialize and enumerate all possible substrings
    len_r1 = len(route1)
    len_r2 = len(route2)

    # 2. Generate all valid (start, end) index pairs for substrings (exclude depots)
    i_pairs, j_pairs = [], []
    for i in range(1, len_r1 - 2):
        for j in range(i + 1, len_r1 - 1):
            i_pairs.append(i)
            j_pairs.append(j)

    k_pairs, l_pairs = [], []
    for k in range(1, len_r2 - 2):
        for l in range(k + 1, len_r2 - 1):
            k_pairs.append(k)
            l_pairs.append(l)

    i_arr = np.array(i_pairs, dtype=np.int32)
    j_arr = np.array(j_pairs, dtype=np.int32)
    k_arr = np.array(k_pairs, dtype=np.int32)
    l_arr = np.array(l_pairs, dtype=np.int32)

    m, n = len(i_arr), len(k_arr)

    # 3. Quick exit if no substring pairs possible
    if m == 0 or n == 0:
        return (None,) * 15

    # 4. Vectorized demand calculation using prefix sums
    fwd_d1 = np.asarray(route1_data.fwd_d)
    fwd_d2 = np.asarray(route2_data.fwd_d)

    # 5. Compute substring demands in O(1) per substring via prefix arrays
    demand_sub_r1 = fwd_d1[j_arr] - fwd_d1[i_arr - 1]
    demand_sub_r2 = fwd_d2[l_arr] - fwd_d2[k_arr - 1]

    # 6. Create outer product matrix for demand deltas after swap
    demand_delta = demand_sub_r2[None, :] - demand_sub_r1[:, None]

    # 7. Apply constraint masks (vectorized)
    if v_cap is not None:
        mask_v1 = (r1_d + demand_delta - C_EPS <= v_cap)
        mask_v2 = (r2_d - demand_delta - C_EPS <= v_cap)
        mask_vcap = mask_v1 & mask_v2
    else:
        mask_vcap = np.ones_like(demand_delta, dtype=bool)

    # 8. Depot capacity constraint (if routes use different depots)
    if node_cap and (route1[0] != route2[0]):
        depot1_load = d[route1[0]]
        depot2_load = d[route2[0]]
        nc_depot1 = node_cap[route1[0]]
        nc_depot2 = node_cap[route2[0]]

        mask_n1 = (depot1_load + demand_delta - C_EPS <= nc_depot1)
        mask_n2 = (depot2_load - demand_delta - C_EPS <= nc_depot2)
        mask_nodecap = mask_n1 & mask_n2
    else:
        mask_nodecap = np.ones_like(demand_delta, dtype=bool)

    # 9. Route length constraint: ensure neither resulting route exceeds p facilities
    i_vec = i_arr.astype(np.int32)
    j_vec = j_arr.astype(np.int32)
    k_vec = k_arr.astype(np.int32)
    l_vec = l_arr.astype(np.int32)

    len_p1_1 = (i_vec[:, None] + l_vec[None, :] - k_vec[None, :] + 1 +
                len_r1 - (j_vec[:, None] + 1))
    len_p1_2 = (k_vec[None, :] + j_vec[:, None] - i_vec[:, None] + 1 +
                len_r2 - (l_vec[None, :] + 1))
    mask_p = (np.maximum(len_p1_1, len_p1_2) <= (p + 2))

    # 10. Combined constraint mask: all conditions must be satisfied
    combined_mask = mask_vcap & mask_nodecap & mask_p

    # 11. Quick exit if no candidates pass all constraints
    if not combined_mask.any():
        return (None,) * 15

    # 12. Extract surviving candidates and collect move data
    row_idxs, col_idxs = np.nonzero(combined_mask)

    # 13. Convert routes to numpy for fast indexed access
    route1_np = np.asarray(route1, dtype=np.int32)
    route2_np = np.asarray(route2, dtype=np.int32)

    # 14. Precompute prefix distance arrays
    fwd_dist1 = np.asarray(route1_data.fwd_dist)
    fwd_dist2 = np.asarray(route2_data.fwd_dist)

    # 15. Initialize output lists (one entry per candidate move)
    candidate_data = {
        'a': [], 'aa': [], 'b': [], 'bb': [],
        'e': [], 'ee': [], 'f': [], 'ff': [],
        'i': [], 'j': [], 'k': [], 'l': [],
        'substring_dist1': [],
        'substring_dist2': [],
        'demand_delta1': []
    }

    # 16. Iterate over surviving candidate moves
    for r_idx, c_idx in zip(row_idxs, col_idxs):
        i = int(i_vec[r_idx])
        j = int(j_vec[r_idx])
        k = int(k_vec[c_idx])
        l = int(l_vec[c_idx])

        # 17. Extract boundary nodes for the two substrings
        candidate_data['a'].append(route1_np[i - 1])
        candidate_data['aa'].append(route1_np[i])
        candidate_data['bb'].append(route1_np[j])
        candidate_data['b'].append(route1_np[j + 1])
        candidate_data['e'].append(route2_np[k - 1])
        candidate_data['ee'].append(route2_np[k])
        candidate_data['ff'].append(route2_np[l])
        candidate_data['f'].append(route2_np[l + 1])

        # 18. Store position indices
        candidate_data['i'].append(i)
        candidate_data['j'].append(j)
        candidate_data['k'].append(k)
        candidate_data['l'].append(l)

        # 19. Compute substring distances and demand delta
        candidate_data['substring_dist1'].append(
            float(fwd_dist1[j] - fwd_dist1[i]))
        candidate_data['substring_dist2'].append(
            float(fwd_dist2[l] - fwd_dist2[k]))
        candidate_data['demand_delta1'].append(
            float(demand_sub_r2[c_idx] - demand_sub_r1[r_idx]))

    # 20. Return as flat tuple for backward compatibility
    return (candidate_data['a'], candidate_data['aa'], candidate_data['b'],
            candidate_data['bb'], candidate_data['e'], candidate_data['ee'],
            candidate_data['f'], candidate_data['ff'], candidate_data['i'],
            candidate_data['j'], candidate_data['k'], candidate_data['l'],
            candidate_data['substring_dist1'], candidate_data['substring_dist2'],
            candidate_data['demand_delta1'])


def calculate_deltas_cross_string_batch(a, aa, b, bb, e, ee, f, ff, cm, dm,
                                        substring_dist1, substring_dist2):
    """Compute objective deltas for all cross-string exchange move variants.

    Calculates the cost change (delta) for four possible 2-opt* move
    configurations when exchanging substrings between two routes. This function
    operates on arrays of moves and performs vectorized computations.

    Parameters
    ----------
    a, aa, b, bb : array-like
        Nodes defining boundaries in route1. Exchange removes arcs (a, aa) and
        (bb, b), and adds (a, ee) and (ff, b).
    e, ee, f, ff : array-like
        Nodes defining boundaries in route2. Exchange removes arcs (e, ee) and
        (ff, f), and adds (e, aa) and (bb, f).
    cm : 2D array-like
        Cost matrix where cm[i, j] is the cost of arc (i, j).
    dm : 2D array-like or None
        Distance matrix where dm[i, j] is the distance of arc (i, j).
        If None, cm is used for both cost and distance calculations.
    substring_dist1 : array-like
        Internal distance of substring in route1.
    substring_dist2 : array-like
        Internal distance of substring in route2.

    Returns
    -------
    tuple
        Four move variants, each as (delta_cost, delta_distance_pair):
        - delta_cost : array
          Change in routing cost after exchange.
        - delta_distance_pair : 2D array, shape [n_moves, 2]
          Column 0: distance change in route1
          Column 1: distance change in route2

        The four variants correspond to different reconnection orderings
        for the substring exchange operation.
    """
    # 1. Convert input matrices to numpy arrays
    cm_np = np.asarray(cm)
    q_np = np.asarray(dm) if dm is not None else cm_np

    # 2. Vectorized arc cost lookups (original arcs to be removed)
    c_a_aa = cm_np[a, aa]
    c_bb_b = cm_np[bb, b]
    c_e_ee = cm_np[e, ee]
    c_ff_f = cm_np[ff, f]

    # 3. Vectorized arc cost lookups (new connection options)
    c_a_ee = cm_np[a, ee]
    c_ff_b = cm_np[ff, b]
    c_e_aa = cm_np[e, aa]
    c_bb_f = cm_np[bb, f]
    c_a_ff = cm_np[a, ff]
    c_ee_b = cm_np[ee, b]
    c_e_bb = cm_np[e, bb]
    c_aa_f = cm_np[aa, f]

    # 4. Same lookups for distance matrix (if distinct from cost matrix)
    q_a_aa = q_np[a, aa]
    q_bb_b = q_np[bb, b]
    q_e_ee = q_np[e, ee]
    q_ff_f = q_np[ff, f]
    q_a_ee = q_np[a, ee]
    q_ff_b = q_np[ff, b]
    q_e_aa = q_np[e, aa]
    q_bb_f = q_np[bb, f]
    q_a_ff = q_np[a, ff]
    q_ee_b = q_np[ee, b]
    q_e_bb = q_np[e, bb]
    q_aa_f = q_np[aa, f]

    # 5. Compute delta costs for all four move variants
    removed_costs = c_a_aa + c_bb_b + c_e_ee + c_ff_f

    # 6. Variant 1: connect (a, ee), (ff, b), (e, aa), (bb, f)
    delta_p1 = (c_a_ee + c_ff_b + c_e_aa + c_bb_f) - removed_costs

    # 7. Variant 2: connect (a, ff), (ee, b), (e, bb), (aa, f)
    delta_p2 = (c_a_ff + c_ee_b + c_e_bb + c_aa_f) - removed_costs

    # 8. Variant 3: connect (a, ee), (ff, b), (e, bb), (aa, f)
    delta_p3 = (c_a_ee + c_ff_b + c_e_bb + c_aa_f) - removed_costs

    # 9. Variant 4: connect (a, ff), (ee, b), (e, aa), (bb, f)
    delta_p4 = (c_a_ff + c_ee_b + c_e_aa + c_bb_f) - removed_costs

    # 10. Compute delta distances for all four move variants
    removed_dist1 = substring_dist1 + q_a_aa + q_bb_b - substring_dist2
    removed_dist2 = substring_dist2 + q_e_ee + q_ff_f - substring_dist1

    # 11. Variant 1 distances
    dists_delta_p1 = np.stack([q_a_ee + q_ff_b - removed_dist1,
                               q_e_aa + q_bb_f - removed_dist2], axis=1)

    # 12. Variant 2 distances
    dists_delta_p2 = np.stack([q_a_ff + q_ee_b - removed_dist1,
                               q_e_bb + q_aa_f - removed_dist2], axis=1)

    # 13. Variant 3 distances
    dists_delta_p3 = np.stack([q_a_ee + q_ff_b - removed_dist1,
                               q_e_bb + q_aa_f - removed_dist2], axis=1)

    # 14. Variant 4 distances
    dists_delta_p4 = np.stack([q_a_ff + q_ee_b - removed_dist1,
                               q_e_aa + q_bb_f - removed_dist2], axis=1)

    return (delta_p1, dists_delta_p1), (delta_p2, dists_delta_p2), \
           (delta_p3, dists_delta_p3), (delta_p4, dists_delta_p4)


# ---------------------------------------------------------------------------
# Solution validation and debugging
# ---------------------------------------------------------------------------
def validate_solution_changes(route_datas, dm, cm, d, cd, ca, ccc,
                                node_cap, v_cap, indices, fc, p, q,
                                best_customer_changes, best_demand_deltas,
                                operator_id):
    """Validate solution consistency in debug mode after a move is applied.

    Updates the customer-assignment array ca and demand vector d
    to reflect the move, then calls
    fctn avns.local_search.operator_auxiliary.print_correct_implicit_computation_check
    to verify that all constraints are still satisfied.

    Parameters
    ----------
    route_datas : list of RouteData
        Route data after the move has been applied.
    dm : array-like or None
        Distance matrix. When None, cm is used for both cost and distance.
    cm : array-like
        Cost matrix.
    d : list of float
        Node demand vector; updated in place to reflect best_demand_deltas.
    cd : array-like
        Customer demands.
    ca : list of set or None
        Customer-assignment array; updated in place to reflect
        best_customer_changes.
    ccc : array-like
        Customer-to-facility assignment costs.
    node_cap : array-like
        Per-depot capacity.
    v_cap : float
        Vehicle capacity.
    indices : dict
        Node-index sets: {"d": [...], "f": [...], "c": [...]}.
    fc : dict
        Facility-to-customer mapping.
    p : int
        Maximum number of facilities per route.
    q : float
        Maximum allowed route distance.
    best_customer_changes : list of (int, set) or None
        (facility_index, new_customer_set) pairs from the operator.
    best_demand_deltas : list of (int, float) or None
        (depot_index, demand_delta) pairs from the operator.
    operator_id : str
        Name of the operator that produced the move; included in error messages.
    """

    # 1. Apply customer-assignment changes to the ca array
    if best_customer_changes is not None:
        for f, f_new_customers in best_customer_changes:
            ca[f] = f_new_customers

    # 2. Apply demand deltas to the node demand vector
    if best_demand_deltas is not None:
        for depot_index, depot_demand_delta in best_demand_deltas:
            d[depot_index] += depot_demand_delta

    # 3. Run full consistency check
    total_errors, out_log = print_correct_implicit_computation_check(
        route_datas, dm, cm, d, cd, ca, ccc, node_cap, v_cap,
        indices, fc, p, q,
        print_errors=True, print_errors_only=True,
    )
    if sum(total_errors) > 0:
        raise Exception(
            f"Correctness check found at least one error:\n{out_log}\n"
            f"Last operator called: {operator_id}"
        )

def print_correct_implicit_computation_check(route_datas, dm, cm, d, cd, ca, ccc,
                                             node_cap, v_cap, indices, fc, p, q,
                                             print_errors, print_errors_only):
    """Validate solution consistency across multiple constraint types.

    Performs comprehensive multi-level checks on a solution to identify
    inconsistencies between explicit and implicit computations. Validates:
    - Customer to facility assignments (one-to-one, facility coverage)
    - Route costs and distances match computed values
    - Depot and facility demand/capacity constraints
    - Route length (p) and distance (q) constraints

    Parameters
    ----------
    route_datas : list
        RouteData objects representing the solution routes.
    dm : 2D array-like or None
        Distance matrix between all nodes.
    cm : 2D array-like
        Cost matrix between all nodes.
    d : array-like
        Total demand at each depot/facility node.
    cd : array-like
        Customer demand array (indexed by customer).
    ca : list
        Customer assignment list; ca[f] = set of customers assigned to facility f.
    ccc : float
        Routing cost coefficient for combining cost and distance.
    node_cap : dict
        Capacity limits for each node (depot/facility).
    v_cap : float
        Vehicle capacity.
    indices : dict
        Problem structure with keys: 'c' (customers), 'd' (depots), 'f' (facilities).
    fc : list
        Facility coverage; fc[f] = set of customers that facility f can cover.
    p : int
        Maximum number of facilities per route.
    q : float
        Maximum distance/length per route.
    print_errors : bool
        Whether to print detected errors.
    print_errors_only : bool
        If True, only print errors; else include info messages.

    Returns
    -------
    tuple
        (error_flags, output_log) where:
        - error_flags : list of 4 bool
          [assignment_error, consistency_error, capacity_error, pq_error]
        - output_log : str
          Captured diagnostic output.
    """
    # 1. Setup: redirect stdout to capture diagnostics
    out_buffer = io.StringIO()
    current_stdout = sys.stdout
    sys.stdout = sys.__stdout__

    try:
        with redirect_stdout(out_buffer):
            # 2. Initialize error flags
            assignment_error_found = False
            consistency_error_found = False
            capacity_error_found = False
            pq_error_found = False

            # 3. Check 1: customer assignment correctness
            all_cust_assigned = []
            for facil in indices["f"]:
                if facil in range(len(ca)):
                    all_cust_assigned += list(ca[facil])

            # 4. Verify each customer assigned to exactly one facility
            if sorted(all_cust_assigned) != indices['c']:
                assignment_error_found = True
                all_unique_custs_assigned = set(all_cust_assigned)

                invalid_customers = all_unique_custs_assigned - set(indices['c'])
                if invalid_customers and print_errors:
                    print(f"Error! Customer IDs assigned do not correspond to real customers: "
                          f"{invalid_customers}")

                missing_customers = set(indices['c']) - all_unique_custs_assigned
                if missing_customers and print_errors:
                    print(f"Error! Some customers were not assigned: {missing_customers}")

                duplicate_assignments = [c for c in all_cust_assigned
                                        if all_cust_assigned.count(c) > 1]
                if duplicate_assignments and print_errors:
                    print(f"Error! Some customers assigned more than once: {duplicate_assignments}")

            # 5. Verify customers assigned only to facilities that can cover them
            for facil in indices["f"]:
                if facil in ca and ca[facil]:
                    invalid_assignments = ca[facil] - fc[facil]
                    if invalid_assignments:
                        assignment_error_found = True
                        if print_errors:
                            print(f"Facility {facil} covers customers outside its range: "
                                  f"{invalid_assignments}")

            # 6. Verify assigned facilities are actually visited in routes
            assigned_facilities = [f for f in range(len(ca))
                                  if ca[f] and len(ca[f]) > 0]
            unvisited_facilities = []
            for facility in assigned_facilities:
                if not any(facility in route.route for route in route_datas):
                    unvisited_facilities.append(facility)

            if unvisited_facilities and print_errors:
                print(f"Error! Assigned facilities not visited: {unvisited_facilities}")

            # 7. Verify visited facilities have customers assigned
            empty_facilities = []
            for route in route_datas:
                for f in route.route[1:-1]:
                    if not ca[f] or len(ca[f]) == 0:
                        empty_facilities.append(f)

            if empty_facilities and print_errors:
                print(f"Error! Visited facilities have no customers: {empty_facilities}")

            # 8. Check 2: demand and cost consistency
            total_customer_demand = sum(cd[min(indices["c"]):])
            total_depot_supply = sum(d[:indices["d"][-1] + 1])
            if abs(total_customer_demand - total_depot_supply) > 10**(-2):
                consistency_error_found = True
                if print_errors:
                    print(f"Error! Total customer demand ({total_customer_demand}) != "
                          f"total depot supply ({total_depot_supply})")

            # 9. Check route cost consistency
            stored_total_cost = round(sum(r.cost for r in route_datas), 6)
            computed_total_cost = round(
                sum(route_util.route_objf(r.route, cm, ca, ccc) for r in route_datas), 6)

            if abs(stored_total_cost - computed_total_cost) > 10**(-2):
                consistency_error_found = True
                if print_errors:
                    print(f"Error! Stored route costs ({stored_total_cost}) != "
                          f"computed costs ({computed_total_cost})")

            # 10. Check route distance consistency (if distance matrix provided)
            if dm is not None:
                stored_total_dist = round(sum(r.distance for r in route_datas), 6)
                computed_total_dist = round(
                    sum(route_util.route_objf_only_routing(r.route, dm) for r in route_datas), 6)

                if abs(stored_total_dist - computed_total_dist) > 10**(-2):
                    consistency_error_found = True
                    if print_errors:
                        print(f"Error! Stored distances ({stored_total_dist}) != "
                              f"computed distances ({computed_total_dist})")

            # 11. Check 3: depot and facility constraints
            if print_errors and not print_errors_only:
                print("instance demand cap")

            # 12. Check each depot's demand and capacity
            for depot in set(route.route[0] for route in route_datas):
                depot_demand = _compute_depot_demand(route_datas, ca, cd, depot)

                if abs(depot_demand - d[depot]) > 10**(-2):
                    consistency_error_found = True
                    if print_errors:
                        print(f"Error: Depot {depot} demand mismatch: "
                              f"{depot_demand} != {d[depot]}")

                if depot_demand > node_cap[depot]:
                    capacity_error_found = True
                    if print_errors:
                        print(f"Error: Depot {depot} exceeds capacity: "
                              f"{depot_demand} > {node_cap[depot]}")
                elif print_errors and not print_errors_only:
                    print(f"dcap {depot}: {depot_demand} <= {node_cap[depot]}")

            # 13. Check 4: route-level constraints
            for route_idx, route in enumerate(route_datas):
                route_demand = _compute_route_demand(route, ca, cd)

                if abs(route_demand - route.demand) > 10**(-2):
                    consistency_error_found = True
                    if print_errors:
                        print(f"Error: Route {route_idx} demand mismatch: "
                              f"{route_demand} != {route.demand}")

                if route_demand > v_cap:
                    capacity_error_found = True
                    if print_errors:
                        print(f"Error: Route {route_idx} exceeds vehicle capacity: "
                              f"{route_demand} > {v_cap}")
                elif print_errors and not print_errors_only:
                    print(f"vcap {route_idx}: {route_demand} <= {v_cap}")

                # 14. Facility-level constraints
                for facility in route.route[1:-1]:
                    facility_demand = sum(cd[c] for c in ca[facility])

                    if abs(facility_demand - d[facility]) > 10**(-2):
                        consistency_error_found = True
                        if print_errors:
                            print(f"Error: Facility {facility} demand mismatch: "
                                  f"{facility_demand} != {d[facility]}")

                    if facility_demand > node_cap[facility]:
                        capacity_error_found = True
                        if print_errors:
                            print(f"Error: Facility {facility} exceeds capacity: "
                                  f"{facility_demand} > {node_cap[facility]}")
                    elif print_errors and not print_errors_only:
                        print(f"fcap {facility}: {facility_demand} <= {node_cap[facility]}")

            # 15. Check 5: route structure constraints (p and q)
            for route_idx, route in enumerate(route_datas):
                # 16. Check p constraint: number of facilities
                num_facilities = len(route.route) - 2
                if num_facilities > p:
                    pq_error_found = True
                    if print_errors:
                        print(f"Error: Route {route_idx} has {num_facilities} facilities, "
                              f"exceeds p={p}. Route: {route.route}")

                # 17. Check q constraint: route distance/length
                if dm is None:
                    route_length = route_objf_only_routing(route.route, cm)
                else:
                    route_length = route_objf_only_routing(route.route, dm)

                if route_length > q:
                    pq_error_found = True
                    if print_errors:
                        print(f"Error: Route {route_idx} length {route_length} exceeds "
                              f"max q={q}. Route: {route.route}")

    finally:
        # 18. Restore original stdout for subsequent operations
        sys.stdout = current_stdout

    out_log = out_buffer.getvalue()
    return [assignment_error_found, consistency_error_found, capacity_error_found,
            pq_error_found], out_log


# ---------------------------------------------------------------------------
# Helper functions for demand computation
# ---------------------------------------------------------------------------

def _compute_depot_demand(route_datas, ca, cd, depot):
    """Compute total demand at a depot across all its routes.

    Parameters
    ----------
    route_datas : list
        RouteData objects.
    ca : list
        Customer assignments; ca[f] = set of customers at facility f.
    cd : array-like
        Demand at each customer.
    depot : int
        Depot node ID.

    Returns
    -------
    float
        Total demand at the depot.
    """
    return sum(
        sum(cd[c] for c in ca[f])
        for route in route_datas
        if route.route[0] == depot
        for f in route.route[1:-1]
    )


def _compute_route_demand(route, ca, cd):
    """Compute total demand in a single route.

    Parameters
    ----------
    route : RouteData
        Route object.
    ca : list
        Customer assignments; ca[f] = set of customers at facility f.
    cd : array-like
        Demand at each customer.

    Returns
    -------
    float
        Total demand in the route.
    """
    return sum(
        cd[c]
        for f in route.route[1:-1]
        for c in ca[f]
    )

# ---------------------------------------------------------------------------
# Helper functions for compute_operator
# ---------------------------------------------------------------------------

def get_randomized_permutations(route_data_idxs, route_count, rng_operators):
    """Return all permutations of route_data_idxs of length route_count, shuffled.

    Parameters
    ----------
    route_data_idxs : list of int
        Indices into the current route_datas list.
    route_count : int
        Number of routes the operator takes as input.
    rng_operators : numpy.random.Generator
        Random number generator used to shuffle the permutation order.

    Returns
    -------
    list of tuple
        Shuffled list of index tuples, one per permutation.
    """
    perms = list(permutations(route_data_idxs, route_count))
    rng_operators.shuffle(perms)
    return perms



def extend_results_by_hashes(result, route_datas, route_indices, ls_op):
    """Augment an operator result with route hashes for move-memory storage.

    The move memory (known_moves) identifies routes by their hash rather than
    their current index, because indices may shift between iterations. This function
    replaces index-based references in result with (hash, RouteData) pairs
    so that a stored result can later be mapped back to the correct routes
    regardless of index changes.

    The last three elements of result — (changed_depot_demands,
    reduced_depots, delta) — are always preserved unchanged at the end of
    the returned tuple.

    Parameters
    ----------
    result : tuple
        Raw operator output. Structure depends on ls_op membership:
        - ALL_ROUTES_INPUT_OPERATORS: result[0] is a list of
          RouteData objects, one per route in route_datas.
        - All others: result[:-3] contains one RouteData per changed
          route, indexed by position in route_indices.
    route_datas : list of RouteData
        Current solution routes.
    route_indices : tuple of int
        Indices (into route_datas) of the routes passed to ls_op.
    ls_op : callable
        The operator that produced result; used to distinguish between
        ALL_ROUTES_INPUT_OPERATORS and subset operators.

    Returns
    -------
    tuple
        Result with route-index references replaced by (hash, RouteData)
        pairs, followed by the original last-three metadata elements.
    """
    # 1. Always copy the last three metadata elements unchanged (delta, depot demand changes)
    stored_result = [result[-i] for i in range(3, 0, -1)]  # No deepcopy needed: only integer values

    # 2. Operator takes all routes as input: route changes are stored in result[0] as a list
    if ls_op in ALL_ROUTES_INPUT_OPERATORS:
        res0 = []
        for i in range(len(result[0])):
            origin_route_hash = route_datas[i].hash
            res0.append((origin_route_hash, result[0][i]))
        stored_result = tuple([res0] + stored_result)

    # 3. Operator takes a subset of routes: route changes are in result[i] for i < len(esult) -3
    else:
        res0 = []
        for i in range(len(result) - 3):
            origin_route_hash = route_datas[route_indices[i]].hash
            res0.append((origin_route_hash, result[i]))
        stored_result = tuple(res0 + stored_result)

    return stored_result

def is_sorted(a):
    """Checks if the list is sorted """
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))
