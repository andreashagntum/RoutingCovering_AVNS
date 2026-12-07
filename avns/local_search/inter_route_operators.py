"""Inter-route local search improvement operators for the AVNS.

# Portions of this file are adapted from VeRyPy
# (https://github.com/yorak/VeRyPy), by Jussi Rasku, under the MIT License.
# Original copyright (c) 2021 Jussi Rasku. All rights reserved.
Adjustments and extensions have been made to account for the peculiarities of the underlying problem, which include:
rejection of nonchanging moves, acceptance of non-improving moves, inclusion of covering cost, and inclusion of
additional capacity and route length restrictions.
(do_1point_move, do_2point_move, and do_2optstar_move are adjusted; do_cross_string_move is new).

Each operator moves facilities between two routes and attempts to reduce the total
objective value, which comprises routing costs and customer-to-facility assignment
costs. All operators assume a feasible input solution.

Call signature
--------------
Every operator follows the shared signature::

    do_Y_move(route1_data, route2_data, dm, cm, p, q, ca, ccc, d,
              v_cap, node_cap, strategy, best_delta)

Parameters
----------
route1_data, route2_data : RouteData
    Input routes. Each RouteData exposes:
    - route   : list of node indices, starting and ending at a depot index.
    - cost    : current total route cost.
    - distance: current total route distance (equals cost when dm is None).
    - demand  : total demand served by the route (None if v_cap is None).
dm : array-like or None
    Distance matrix. When None, cm is used for both cost and distance.
cm : array-like
    Cost matrix used for objective evaluations.
p : int
    Maximum number of facilities per route.
q : float
    Maximum allowed route distance.
ca : dict
    Feasible facility-customer assignments
ccc: dict
    Customer covering costs per customer and facility (only used for final objective computation)
d : array-like or None
    Demand of each node (facilities and depots). Required when v_cap is given.
v_cap : float or None
    Vehicle capacity. No capacity check is performed when None.
node_cap : array-like or None
    Per-depot capacity array. No depot capacity check is performed when None.
strategy : LSOPT
    LSOPT.FIRST_ACCEPT returns the first improving move found;
    LSOPT.BEST_ACCEPT searches all moves and returns the best one.
best_delta : float
    Acceptance threshold. Only moves with delta < best_delta are accepted.

Returns
-------
Each operator returns a 5-tuple:
    (new_route1, new_route2, depot_demand_deltas, reduced_demand_depot_set, delta)

- new_route1, new_route2 : RouteData or None
    Updated routes. None when no improving move was found.
- depot_demand_deltas : list of (depot_index, demand_delta) or None
    Signed demand changes per depot resulting from the move.
- reduced_demand_depot_set : set or None
    Set containing the depot whose demand decreased (used for cost bookkeeping).
- delta : float or None
    Objective improvement achieved by the move (negative means cost reduction).

When no move is found, (None, None, None, None, None) is returned.
"""

import numpy as np

from avns.data_structures.ls_route_classes import RouteData
from avns.utils.route_util import route_objf, route_objf_only_routing
from avns.local_search.decorators import LSOPT, routeordersensitive
from avns.local_search.operator_auxiliary import (calculate_deltas_cross_string_batch,
                                                  compare_routes_2optstar, cross_string_find_candidates_pruned)
from avns.eps_config import C_EPS, S_EPS, ZRO_OP_EPS, LARGE_NUM


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _compute_dist_delta(dm, cm, u, v, x, y):
    """Return the cost delta and distance delta for replacing edge (u,v) with (u,x)+(x,y).

    When dm is None the cost matrix serves as the distance matrix as well, so both returned values are identical.
    """
    cost_delta = cm[u, x] + cm[x, y] - cm[u, v]
    dist_delta = cost_delta if dm is None else dm[u, x] + dm[x, y] - dm[u, v]
    return cost_delta, dist_delta


def _reduced_demand_depot(route1_depot, route2_depot, demand_delta_route1):
    """Return the set of depots whose demand decreased, or None.

    Parameters
    ----------
    route1_depot : int
        Depot index of route 1.
    route2_depot : int
        Depot index of route 2.
    demand_delta_route1 : float
        Signed change in demand on route 1 (positive means route 1 gained demand).
    """
    if route1_depot == route2_depot:
        return None
    if demand_delta_route1 < 0:
        return {route1_depot}
    if demand_delta_route1 > 0:
        return {route2_depot}
    return None

# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

@routeordersensitive
def do_1point_move(route1_data, route2_data, dm, cm, p, q, ca, ccc, d,
                   v_cap, node_cap,
                   strategy,
                   best_delta):
    """Move one facility from route1 to route2.

    Tries all possible combinations of removing a node from route1 and
    inserting it at every valid position in route2. Also known as "relocate"
    (Bräysy & Gendreau 2005, Savelsbergh 1992); the name "one-point move"
    follows Groër et al. (2010) to differentiate it from the intra-route
    variant.

    References
    ----------
    Groër, C., Golden, B. and Wasil, E. (2010). A library of local search
    heuristics for the vehicle routing problem. Mathematical Programming
    Computation, 2(2), pp. 79-101.

    Bräysy, O. & Gendreau, M. (2005). Vehicle Routing Problem, Part I: Route
    Construction and Local Search Algorithms. Transportation Science 39(1),
    pp. 104-118.

    Savelsbergh, M. W. P. (1992). The vehicle routing problem with time
    windows: Minimizing route duration. J. Comput. 4, 146-154.
    """

    # 1. Skip if both routes are the same object (intra-route move is handled elsewhere)
    if route1_data == route2_data:
        return None, None, None, None, None

    route1, r1_l, r1_dist, r1_d, _ = route1_data
    route2, r2_l, r2_dist, r2_d, _ = route2_data

    # 2. Moving the sole facility of a single-facility route into an empty route with
    # the same depot produces no solution change
    if len(route1) == 3 and len(route2) == 2 and route1[0] == route2[0]:
        return None, None, None, None, None

    # 3. Inserting into route2 would exceed the maximum facility count
    if len(route2) - 2 >= p:
        return None, None, None, None, None

    best_move = None
    accept_move = False

    for i in range(1, len(route1) - 1):
        # 4. Identify the facility to relocate and its neighbors in route1
        remove_after = route1[i - 1]
        to_move = route1[i]
        remove_before = route1[i + 1]

        # 5. Cost and distance saved by removing to_move from route1
        remove_cost_delta = cm[remove_after, remove_before] - cm[remove_after, to_move] - cm[to_move, remove_before]
        if dm is None:
            remove_dist_delta = remove_cost_delta
        else:
            remove_dist_delta = dm[remove_after, remove_before] - dm[remove_after, to_move] - dm[to_move, remove_before]

        # 6. Skip if inserting to_move into route2 would violate vehicle capacity
        if v_cap and r2_d + d[to_move] - C_EPS > v_cap:
            continue

        # 7. Skip if the receiving depot cannot accommodate the additional demand
        if node_cap and route2[0] != route1[0] and d[to_move] + d[route2[0]] > node_cap[route2[0]]:
            continue

        for j in range(1, len(route2)):
            insert_after = route2[j - 1]
            insert_before = route2[j]

            # 8. Cost and distance incurred by inserting to_move between insert_after and insert_before
            insert_cost_delta = cm[insert_after, to_move] + cm[to_move, insert_before] - cm[insert_after, insert_before]
            if dm is None:
                insert_dist_delta = insert_cost_delta
            else:
                insert_dist_delta = dm[insert_after, to_move] + dm[to_move, insert_before] - dm[insert_after, insert_before]

            delta = remove_cost_delta + insert_cost_delta

            # 9. Skip if either route would exceed the maximum allowed distance
            if r1_dist + remove_dist_delta > q or r2_dist + insert_dist_delta > q:
                continue

            if delta + S_EPS < best_delta:
                best_delta = delta
                best_move = (i, j, remove_cost_delta, insert_cost_delta, remove_dist_delta, insert_dist_delta)
                if strategy == LSOPT.FIRST_ACCEPT:
                    accept_move = True
                    break  # Break j-loop

        if accept_move:
            break  # Break i-loop

    if best_move:
        i, j, remove_cost_delta, insert_cost_delta, remove_dist_delta, insert_dist_delta = best_move
        to_move = route1[i]
        demand_delta = d[to_move] if d is not None else 0

        return (
            RouteData(route1[:i] + route1[i + 1:],
                      r1_l + remove_cost_delta,
                      r1_dist + remove_dist_delta,
                      None if not v_cap else r1_d - demand_delta),
            RouteData(route2[:j] + [to_move] + route2[j:],
                      r2_l + insert_cost_delta,
                      r2_dist + insert_dist_delta,
                      None if not v_cap else r2_d + demand_delta),
            [(route2[0], +demand_delta), (route1[0], -demand_delta)],
            _reduced_demand_depot(route1[0], route2[0], -demand_delta),
            remove_cost_delta + insert_cost_delta,
        )

    return None, None, None, None, None


def do_2point_move(route1_data, route2_data, dm, cm, p, q, ca, ccc, d,
                   v_cap, node_cap,
                   strategy,
                   best_delta):
    """Swap one facility from route1 with one facility from route2.

    Sometimes called "exchange" (Bräysy & Gendreau 2005, Savelsbergh 1992);
    the name "two-point move" follows Groër et al. (2010) to differentiate it
    from the intra-route variant.

    References
    ----------
    Groër, C., Golden, B. and Wasil, E. (2010). A library of local search
    heuristics for the vehicle routing problem. Mathematical Programming
    Computation, 2(2), pp. 79-101.

    Bräysy, O. & Gendreau, M. (2005). Vehicle Routing Problem, Part I: Route
    Construction and Local Search Algorithms. Transportation Science 39(1),
    pp. 104-118.

    Savelsbergh, M. W. P. (1992). The vehicle routing problem with time
    windows: Minimizing route duration. J. Comput. 4, 146-154.
    """

    route1, r1_l, r1_dist, r1_d, _ = route1_data
    route2, r2_l, r2_dist, r2_d, _ = route2_data

    # 1. Swapping the single facilities of two same-depot routes never changes the solution
    if route1[0] == route2[0] and len(route1) == 3 and len(route2) == 3:
        return None, None, None, None, None

    best_move = None
    accept_move = False

    for i in range(1, len(route1) - 1):
        to_swap1 = route1[i]
        swap1_after = route1[i - 1]
        swap1_before = route1[i + 1]

        for j in range(1, len(route2) - 1):
            to_swap2 = route2[j]
            swap2_after = route2[j - 1]
            swap2_before = route2[j + 1]

            # 2. Skip if swapping would violate vehicle capacity on either route
            if v_cap and (r1_d - d[to_swap1] + d[to_swap2] - C_EPS > v_cap or
                          r2_d - d[to_swap2] + d[to_swap1] - C_EPS > v_cap):
                continue

            # 3. Skip if swapping would violate depot capacity on either route
            if node_cap and (d[route1[0]] - d[to_swap1] + d[to_swap2] - C_EPS > node_cap[route1[0]] or
                             d[route2[0]] - d[to_swap2] + d[to_swap1] - C_EPS > node_cap[route2[0]]):
                continue

            # 4. Cost delta from replacing to_swap1 with to_swap2 in route1
            route1_cost_delta = (- cm[swap1_after, to_swap1]
                                 - cm[to_swap1, swap1_before]
                                 + cm[swap1_after, to_swap2]
                                 + cm[to_swap2, swap1_before])
            # 5. Cost delta from replacing to_swap2 with to_swap1 in route2
            route2_cost_delta = (- cm[swap2_after, to_swap2]
                                 - cm[to_swap2, swap2_before]
                                 + cm[swap2_after, to_swap1]
                                 + cm[to_swap1, swap2_before])

            if dm is None:
                route1_dist_delta = route1_cost_delta
                route2_dist_delta = route2_cost_delta
            else:
                route1_dist_delta = (- dm[swap1_after, to_swap1]
                                     - dm[to_swap1, swap1_before]
                                     + dm[swap1_after, to_swap2]
                                     + dm[to_swap2, swap1_before])
                route2_dist_delta = (- dm[swap2_after, to_swap2]
                                     - dm[to_swap2, swap2_before]
                                     + dm[swap2_after, to_swap1]
                                     + dm[to_swap1, swap2_before])

            # 6. Skip if either route would exceed the maximum allowed distance
            if r1_dist + route1_dist_delta > q or r2_dist + route2_dist_delta > q:
                continue

            delta = route1_cost_delta + route2_cost_delta
            if delta + S_EPS < best_delta:
                best_delta = delta
                best_move = (i, j, route1_cost_delta, route2_cost_delta,
                             route1_dist_delta, route2_dist_delta)
                if strategy == LSOPT.FIRST_ACCEPT:
                    accept_move = True
                    break  # Break j-loop

        if accept_move:
            break  # Break i-loop

    if best_move:
        i, j, route1_cost_delta, route2_cost_delta, route1_dist_delta, route2_dist_delta = best_move
        to_swap1 = route1[i]
        to_swap2 = route2[j]
        # Net demand change on route1 after swapping
        demand_delta_route1 = d[to_swap2] - d[to_swap1]

        return (
            RouteData(route1[:i] + [to_swap2] + route1[i + 1:],
                      r1_l + route1_cost_delta,
                      r1_dist + route1_dist_delta,
                      None if not v_cap else r1_d + demand_delta_route1),
            RouteData(route2[:j] + [to_swap1] + route2[j + 1:],
                      r2_l + route2_cost_delta,
                      r2_dist + route2_dist_delta,
                      None if not v_cap else r2_d - demand_delta_route1),
            [(route1[0], +demand_delta_route1), (route2[0], -demand_delta_route1)],
            _reduced_demand_depot(route1[0], route2[0], demand_delta_route1),
            route1_cost_delta + route2_cost_delta,
        )

    return None, None, None, None, None


def do_2optstar_move(route1_data, route2_data, dm, cm, p, q, ca, ccc, d,
                     v_cap, node_cap,
                     strategy,
                     best_delta):
    """Perform an inter-route 2-opt* move on two same-depot routes.

    Removes one edge from each route and reconnects the resulting four
    route-ends in the two possible non-trivial ways, keeping the best
    feasible reconnection. Because reconnecting routes from different depots
    would require one route to start at a different depot than it ends at,
    this operator is restricted to routes sharing the same depot.

    The two reconnection cases are illustrated below (a, b, c, e are
    consecutive nodes at the cut points)::

        Case 1 (reversed tail of route2 appended to head of route1):
          -> a   e ->       -> a    e ->
              \\ /     ->      |    ^
              /\\       ->      v    |
          -> c   b ->       <- c    b <-

        Case 2 (forward tail of route2 appended to head of route1):
          -> a   e ->       -> a -> e ->
              \\ /     ->
              /\\       ->
          -> c   b ->       -> c -> b ->
    """

    if route1_data == route2_data:
        raise ValueError("Use do_2opt_move to find intra-route moves")

    # 1. Operator is defined only for routes sharing the same depot
    if route1_data.route[0] != route2_data.route[0]:
        return None, None, None, None, None

    # 2. Ensure auxiliary data is available for O(1) feasibility checks
    if not isinstance(route1_data, RouteData):
        route1_data = RouteData(*route1_data)
    if not isinstance(route2_data, RouteData):
        route2_data = RouteData(*route2_data)
    if not route1_data.aux_data_updated:
        route1_data.update_auxiliary_data(dm, cm, d)
    if not route2_data.aux_data_updated:
        route2_data.update_auxiliary_data(dm, cm, d)

    # 3. Two single-facility routes from the same depot cannot be changed by 2-opt*
    if len(route1_data.route) == 3 and len(route2_data.route) == 3:
        return None, None, None, None, None

    best_move = None
    best_dist_r1 = best_dist_r2 = None
    accept_move = False

    for i in range(len(route1_data.route) - 1):
        for j in range(len(route2_data.route) - 1):
            # 4. Cut-point nodes in each route
            a = route1_data.route[i]
            b = route1_data.route[i + 1]
            c = route2_data.route[j]
            e = route2_data.route[j + 1]

            # 5. Reversed tail of route2 appended to head of route1
            delta = cm[a, c] + cm[b, e] - cm[a, b] - cm[c, e]

            first_move_nonchanging = False
            if abs(delta) <= ZRO_OP_EPS:
                # 6. Delta near zero means the move could leave the solution unchanged; verify explicitly
                first_move_nonchanging = compare_routes_2optstar(i, j, route1_data, route2_data, 1)

            if not first_move_nonchanging and delta + S_EPS < best_delta:
                move, r1_dist, r2_dist = _evaluate_2optstar_move(
                    case=1, i=i, j=j,
                    route1_data=route1_data, route2_data=route2_data,
                    cm=cm, dm=dm, p=p, q=q, v_cap=v_cap,
                    a=a, b=b, c=c, e=e,
                )
                if move is not None:
                    best_move = move
                    best_delta = delta
                    best_dist_r1, best_dist_r2 = r1_dist, r2_dist
                    if strategy == LSOPT.FIRST_ACCEPT:
                        accept_move = True
                        break  # Break j-loop

            # 7. Forward tail of route2 appended to head of route1
            delta = cm[a, e] + cm[b, c] - cm[a, b] - cm[c, e]

            second_move_nonchanging = False
            if abs(delta) <= ZRO_OP_EPS:
                second_move_nonchanging = compare_routes_2optstar(i, j, route1_data, route2_data, 2)

            if not second_move_nonchanging and delta + S_EPS < best_delta:
                move, r1_dist, r2_dist = _evaluate_2optstar_move(
                    case=2, i=i, j=j,
                    route1_data=route1_data, route2_data=route2_data,
                    cm=cm, dm=dm, p=p, q=q, v_cap=v_cap,
                    a=a, b=b, c=c, e=e,
                )
                if move is not None:
                    best_move = move
                    best_delta = delta
                    best_dist_r1, best_dist_r2 = r1_dist, r2_dist
                    if strategy == LSOPT.FIRST_ACCEPT:
                        accept_move = True
                        break  # Break j-loop

        if accept_move:
            break  # Break i-loop

    if best_move:
        ((r1_sgm1, r2_sgm1, r1_delta, r1_new_demand),
         (r1_sgm2, r2_sgm2, r2_delta, r2_new_demand)) = best_move

        nr1 = (route1_data.route[r1_sgm1[0]:r1_sgm1[1]:r1_sgm1[2]] +
               route2_data.route[r2_sgm1[0]:r2_sgm1[1]:r2_sgm1[2]])
        nr2 = (route1_data.route[r1_sgm2[0]:r1_sgm2[1]:r1_sgm2[2]] +
               route2_data.route[r2_sgm2[0]:r2_sgm2[1]:r2_sgm2[2]])

        return (
            RouteData(nr1, route_objf(nr1, cm, ca, ccc), best_dist_r1, r1_new_demand),
            RouteData(nr2, route_objf(nr2, cm, ca, ccc), best_dist_r2, r2_new_demand),
            None,   # Depot demand is unchanged by 2-opt* (same-depot restriction)
            None,   # Depot demand is unchanged by 2-opt* (same-depot restriction)
            best_delta,
        )

    return None, None, None, None, None


def _evaluate_2optstar_move(case, i, j, route1_data, route2_data,
                             cm, dm, p, q, v_cap, a, b, c, e):
    """Check feasibility of one 2-opt* reconnection case and return the move tuple.

    Parameters
    ----------
    case : int
        1 for the reversed-tail reconnection, 2 for the forward-tail reconnection.
    i, j : int
        Cut-point indices in route1 and route2 respectively.
    route1_data, route2_data : RouteData
        Current routes with auxiliary data already populated.
    cm, dm : array-like
        Cost and distance matrices.
    p : int
        Maximum number of facilities per route.
    q : float
        Maximum allowed route distance.
    v_cap : float or None
        Vehicle capacity constraint.
    a, b, c, e : int
        The four cut-point nodes.

    Returns
    -------
    move : tuple or None
        Packed segment-index move descriptor, or None if infeasible.
    r1_dist, r2_dist : float or None
        New distances for routes 1 and 2, or None if infeasible.
    """
    r1_new_demand = r2_new_demand = None

    if case == 1:
        # Case 1: route1[:i+1] + reversed(route2[:j+1]), route1[i+1:] + route2[j+1:]
        if v_cap:
            r1_new_demand = route1_data.fwd_d[i] + route2_data.fwd_d[j]
            r2_new_demand = route1_data.rwd_d[i + 1] + route2_data.rwd_d[j + 1]
            if r1_new_demand - C_EPS > v_cap or r2_new_demand - C_EPS > v_cap:
                return None, None, None
        move = (
            ((None, i + 1, 1), (j, None, -1), cm[a, c] - cm[a, b], r1_new_demand),
            ((None, i, -1),    (j + 1, None, 1), cm[b, e] - cm[c, e], r2_new_demand),
        )
    else:
        # Case 2: route1[:i+1] + route2[j+1:], reversed(route1[i+1:]) + reversed(route2[:j+1])
        if v_cap:
            r1_new_demand = route1_data.fwd_d[i] + route2_data.rwd_d[j + 1]
            r2_new_demand = route1_data.rwd_d[i + 1] + route2_data.fwd_d[j]
            if r1_new_demand - C_EPS > v_cap or r2_new_demand - C_EPS > v_cap:
                return None, None, None
        move = (
            ((None, i + 1, 1), (j + 1, None, 1), cm[a, e] - cm[a, b], r1_new_demand),
            ((None, i, -1),    (j, None, -1),     cm[b, c] - cm[c, e], r2_new_demand),
        )

    ((r1_sgm1, r2_sgm1, _, _), (r1_sgm2, r2_sgm2, _, _)) = move
    nr1 = (route1_data.route[r1_sgm1[0]:r1_sgm1[1]:r1_sgm1[2]] +
           route2_data.route[r2_sgm1[0]:r2_sgm1[1]:r2_sgm1[2]])
    nr2 = (route1_data.route[r1_sgm2[0]:r1_sgm2[1]:r1_sgm2[2]] +
           route2_data.route[r2_sgm2[0]:r2_sgm2[1]:r2_sgm2[2]])

    # 1. Check maximum facility count per route
    if len(nr1) > p or len(nr2) > p:
        return None, None, None

    # 2. Compute actual new route distances and check the q constraint
    if q < LARGE_NUM:
        if dm is None:
            r1_dist = route_objf_only_routing(nr1, cm)
            r2_dist = route_objf_only_routing(nr2, cm)
        else:
            r1_dist = route_objf_only_routing(nr1, dm)
            r2_dist = route_objf_only_routing(nr2, dm)
        if r1_dist > q or r2_dist > q:
            return None, None, None
    else:
        # 2.1 No finite distance limit; skip the route-distance computation
        r1_dist = r2_dist = 0

    return move, r1_dist, r2_dist


def do_cross_string_move(route1_data, route2_data, dm, cm, p, q, ca, ccc, d,
                         v_cap, node_cap,
                         strategy,
                         best_delta):
    """Swap one contiguous string of facilities from route1 with one from route2.

    Crosses two edges (one per route) and exchanges the resulting sub-sequences
    in all feasible ways. Also known as the "cross-string move" (Groër et al.
    2010). Candidate moves are first pruned for capacity and p-constraint
    feasibility, then evaluated in a vectorized batch; the q constraint is
    checked individually for each candidate.

    References
    ----------
    Groër, C., Golden, B. and Wasil, E. (2010). A library of local search
    heuristics for the vehicle routing problem. Mathematical Programming
    Computation, 2(2), pp. 79-101.
    """

    route1, r1_l, r1_dist, r1_d, _ = route1_data
    route2, r2_l, r2_dist, r2_d, _ = route2_data

    # 1. Ensure auxiliary data is available for O(1) feasibility checks
    if not isinstance(route1_data, RouteData):
        route1_data = RouteData(*route1_data)
    if not isinstance(route2_data, RouteData):
        route2_data = RouteData(*route2_data)
    if not route1_data.aux_data_updated:
        route1_data.update_auxiliary_data(dm, cm, d)
    if not route2_data.aux_data_updated:
        route2_data.update_auxiliary_data(dm, cm, d)

    # 2. Collect all candidate moves that pass capacity and p-constraint checks
    (a_list, aa_list, b_list, bb_list, e_list, ee_list, f_list, ff_list,
     i_list, j_list, k_list, l_list,
     substring_dist1_list, substring_dist2_list,
     demand_delta1_list) = cross_string_find_candidates_pruned(
        route1_data, route2_data, v_cap, node_cap,
        r1_d, r2_d, route1, route2, d, p,
    )

    # 3. No feasible candidates found
    if a_list is None:
        return None, None, None, None, None

    # Convert candidate lists to arrays for vectorized delta computation
    a_arr   = np.array(a_list)
    aa_arr  = np.array(aa_list)
    b_arr   = np.array(b_list)
    bb_arr  = np.array(bb_list)
    e_arr   = np.array(e_list)
    ee_arr  = np.array(ee_list)
    f_arr   = np.array(f_list)
    ff_arr  = np.array(ff_list)
    substr_dist1_arr  = np.array(substring_dist1_list)
    substr_dist2_arr  = np.array(substring_dist2_list)
    demand_delta1_arr = np.array(demand_delta1_list)

    # 4. Batch-compute cost and distance deltas for all four reconnection cases
    deltas = calculate_deltas_cross_string_batch(
        a_arr, aa_arr, b_arr, bb_arr, e_arr, ee_arr, f_arr, ff_arr,
        cm, dm, substr_dist1_arr, substr_dist2_arr,
    )

    best_move = None

    for idx in range(len(a_arr)):
        for case, (delta_arr, dist_delta_arr) in enumerate(
            zip([deltas[0][0], deltas[1][0], deltas[2][0], deltas[3][0]],
                [deltas[0][1], deltas[1][1], deltas[2][1], deltas[3][1]])
        ):
            # 5. Skip if either new route would exceed the maximum allowed distance
            if (route1_data.distance + dist_delta_arr[idx, 0] > q or
                    route2_data.distance + dist_delta_arr[idx, 1] > q):
                continue

            # 6. Skip if this candidate is not better than the current best
            if delta_arr[idx] + S_EPS >= best_delta:
                continue

            move = _get_move(case, idx, i_list, j_list, k_list, l_list)

            # 7. When the delta is numerically zero the move might leave the solution
            # unchanged; verify by simulating the route sequences explicitly
            if abs(delta_arr[idx]) < ZRO_OP_EPS:
                if _cross_string_move_is_nonchanging(move, route1_data, route2_data):
                    continue

            best_delta = delta_arr[idx]
            best_move = (move[0], move[1], demand_delta1_arr[idx])

    if best_move:
        ((r1seg1, r2swap, r1seg2), (r2seg1, r1swap, r2seg2), r1_demand_delta) = best_move

        nr1 = (route1_data.route[r1seg1[0]:r1seg1[1]:r1seg1[2]] +
               route2_data.route[r2swap[0]:r2swap[1]:r2swap[2]] +
               route1_data.route[r1seg2[0]:r1seg2[1]:r1seg2[2]])
        nr2 = (route2_data.route[r2seg1[0]:r2seg1[1]:r2seg1[2]] +
               route1_data.route[r1swap[0]:r1swap[1]:r1swap[2]] +
               route2_data.route[r2seg2[0]:r2seg2[1]:r2seg2[2]])

        reduced_demand_depot_set = _reduced_demand_depot(route1[0], route2[0], r1_demand_delta)

        if dm is None:
            obj1 = route_objf(nr1, cm, ca, ccc)
            obj2 = route_objf(nr2, cm, ca, ccc)
            return (
                RouteData(nr1, obj1, obj1, r1_d + r1_demand_delta),
                RouteData(nr2, obj2, obj2, r2_d - r1_demand_delta),
                [(route1[0], +r1_demand_delta), (route2[0], -r1_demand_delta)],
                reduced_demand_depot_set,
                best_delta,
            )
        else:
            return (
                RouteData(nr1, route_objf(nr1, cm, ca, ccc), route_objf_only_routing(nr1, dm), r1_d + r1_demand_delta),
                RouteData(nr2, route_objf(nr2, cm, ca, ccc), route_objf_only_routing(nr2, dm), r2_d - r1_demand_delta),
                [(route1[0], +r1_demand_delta), (route2[0], -r1_demand_delta)],
                reduced_demand_depot_set,
                best_delta,
            )

    return None, None, None, None, None


def _cross_string_move_is_nonchanging(move, route1_data, route2_data):
    """Return True if applying move to route1_data and route2_data yields the same routes.

    Used to filter zero-delta candidates that would produce a solution
    indistinguishable from the input (e.g., swapping identical substrings).
    Routes are compared in their canonical direction (smallest interior node first)
    to handle the symmetry of undirected routes.
    """
    ((r1seg1, r2swap, r1seg2), (r2seg1, r1swap, r2seg2)) = move

    route1_new = (route1_data.route[r1seg1[0]:r1seg1[1]:r1seg1[2]] +
                  route2_data.route[r2swap[0]:r2swap[1]:r2swap[2]] +
                  route1_data.route[r1seg2[0]:r1seg2[1]:r1seg2[2]])
    route2_new = (route2_data.route[r2seg1[0]:r2seg1[1]:r2seg1[2]] +
                  route1_data.route[r1swap[0]:r1swap[1]:r1swap[2]] +
                  route2_data.route[r2seg2[0]:r2seg2[1]:r2seg2[2]])

    def canonical(route):
        """Return the route in a canonical direction for comparison."""
        if len(route) > 2 and route[1] > route[-2]:
            return list(reversed(route))
        return route

    r1_old = canonical(route1_data.route.copy())
    r2_old = canonical(route2_data.route.copy())
    r1_new = canonical(route1_new)
    r2_new = canonical(route2_new)

    return (r1_old == r1_new and r2_old == r2_new) or (r1_old == r2_new and r2_old == r1_new)


def _get_move(case, idx, i_list, j_list, k_list, l_list):
    '''Return a move given a case (from 0 to 3: equivalent to the four possible crossString reconnections)
    and lists of candidate iterations.'''
    if case == 0:
        return (((None, i_list[idx], 1), (k_list[idx], l_list[idx] + 1, 1), (j_list[idx] + 1, None, 1)),
                ((None, k_list[idx], 1), (i_list[idx], j_list[idx] + 1, 1), (l_list[idx] + 1, None, 1)))
    if case == 1:
        return (((None, i_list[idx], 1), (l_list[idx], k_list[idx] - 1, -1), (j_list[idx] + 1, None, 1)),
                ((None, k_list[idx], 1), (j_list[idx], i_list[idx] - 1, -1), (l_list[idx] + 1, None, 1)))
    if case == 2:
        return (((None, i_list[idx], 1), (k_list[idx], l_list[idx] + 1, 1), (j_list[idx] + 1, None, 1)),
                ((None, k_list[idx], 1), (j_list[idx], i_list[idx] - 1, -1), (l_list[idx] + 1, None, 1)))
    if case == 3:
        return (((None, i_list[idx], 1), (l_list[idx], k_list[idx] - 1, -1), (j_list[idx] + 1, None, 1)),
                ((None, k_list[idx], 1), (i_list[idx], j_list[idx] + 1, 1), (l_list[idx] + 1, None, 1)))
    else:
        raise ValueError
