"""Operator dispatch and evaluation logic for the AVNS local search.

# The logic of compute_operator() is partially adapted from VeRyPy
# (https://github.com/yorak/VeRyPy), by Jussi Rasku, under the MIT License.
# Original copyright (c) 2021 Jussi Rasku. All rights reserved.
Adjustments and extensions have been made to account for the peculiarities of the underlying problem, which include:
rejection of nonchanging moves, acceptance of non-improving moves, inclusion of covering cost, and inclusion of
additional capacity and route length restrictions.


This module implements the core machinery that takes a selected local search operator
and applies it systematically across all relevant route permutations of the current
solution. It acts as an intermediary between the AVNS main loop and the individual
operator implementations, handling:

- Operator call-signature construction (intra-route, inter-route, all-route variants)
- Move-memory (known_moves) lookup and storage to avoid redundant computations
- Result unpacking and normalization into a unified format (list of
  (route_index, RouteData) pairs)
- Performance logging (runtime and computation count per operator)
- Selection of the best or first improving move, depending on apply_strategy

Solution representation
-----------------------
A solution is represented as a list of RouteData objects (route_datas), one per
active vehicle route. Each RouteData exposes:

- route    : list of node indices, e.g. [1, 52, 42, 23, 7, 1]
- cost     : current total route cost
- distance : current total route distance (equals cost when dm is None)
- demand   : total demand served by the route

Key parameters shared across this module
-----------------------------------------
dm : 2D array-like or None
    Symmetric distance matrix; dm[i, j] gives the distance between nodes
    i and j. When None, cm is used for both cost and distance.
cm : 2D array-like
    Cost matrix; cm[i, j] is the traversal cost between nodes i and j.
dc : array-like
    Depot opening costs indexed by depot node ID.
v_cap : float or None
    Maximum carrying capacity of a vehicle.
d : array-like
    Demand of each facility and depot node (d[0] is 0).
node_cap : dict or None
    Per-node (depot/facility) capacity limit.
ff : set
    Fixed facilities that must remain open (mandatory visits).
cc : dict
    Feasible facilities for each customer; cc[customer_index] is the set of
    facilities that can cover that customer.
ccc : dict
    Customer covering costs per (customer, facility) pair.
cd : array-like
    Demand of each customer node.
fc : dict
    Feasible customers for each facility; fc[facility_index] is the set of
    customers that facility can cover.
ca : list
    Current customer-to-facility assignments; ca[facility_index] is the set of
    customers currently assigned to that facility.
indices : dict
    Node-type index maps with keys "d" (depots), "f" (facilities),
    and "c" (customers).
improve_delta : float or None
    Acceptance threshold for a move. Only moves with delta < improve_delta are
    accepted. When None the threshold defaults to 0 (strict improvement only).
    Setting it to a large positive value allows worsening moves to be returned.
"""

from itertools import permutations
import time

from avns.eps_config import S_EPS

from avns.data_structures.ls_route_classes import RouteData
from avns.utils.route_util import route_objf_only_routing
from avns.local_search.decorators import (ROUTE_ORDER_SENSITIVE_OPERATORS, ALL_ROUTES_INPUT_OPERATORS,
                                          KEEP_START_MODEL_OPERATORS, CHANGE_CUSTOMER_ASSIGNMENTS,  INTRA_ROUTE_OPERATORS,
                                          APPLYOPT)
from avns.local_search.operator_auxiliary import get_randomized_permutations, extend_results_by_hashes, is_sorted
from inspect import getfullargspec


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _build_hash_to_index_map(route_datas, route_data_idxs):
    """Build a mapping from route hash to route index, handling empty-route duplicates.

    All routes with exactly two nodes (depot -> depot) share the same hash. This
    function groups them under a single hash key mapped to a list of indices
    rather than a scalar, so callers can assign them in order.

    Parameters
    ----------
    route_datas : list of RouteData
        Current solution routes.
    route_data_idxs : list of int
        Subset of route indices to include in the map.

    Returns
    -------
    hash_to_idx : dict
        Maps each unique route hash to either:
        - a single int (non-empty routes), or
        - a list of int values (empty routes sharing the same hash).
    empty_route_hash : hashable or None
        The hash value used for all empty routes, or None if no empty
        routes exist among route_data_idxs.
    empty_routes_idxs : list of int
        Indices of empty routes in route_data_idxs (may be empty).
    """
    hash_to_idx = {route_datas[idx].hash: idx for idx in route_data_idxs}

    # 1. Collect indices of empty routes (depot → depot only)
    empty_routes_idxs = [idx for idx in route_data_idxs if len(route_datas[idx].route) == 2]
    empty_route_hash = None

    # 2. Remap the shared hash of empty routes to a list of their indices
    if empty_routes_idxs:
        empty_route_hash = route_datas[empty_routes_idxs[0]].hash
        hash_to_idx[empty_route_hash] = empty_routes_idxs

    return hash_to_idx, empty_route_hash, empty_routes_idxs


def _unpack_result_from_memory(result, route_datas, route_data_idxs, ls_op):
    """Reconstruct a best_result list from a hash-keyed move-memory entry.

    When a result is retrieved from known_moves, the route changes are
    stored as (hash, RouteData) pairs. This function translates those pairs
    back to (route_index, RouteData) pairs using the current index layout.

    Parameters
    ----------
    result : tuple
        Hash-keyed result as stored by function extend_results_by_hashes.
    route_datas : list of RouteData
        Current solution routes.
    route_data_idxs : list of int
        All active route indices.
    ls_op : callable
        The operator that originally produced this result.

    Returns
    -------
    list of tuple
        List of (route_index, RouteData) pairs representing the move.
    """
    # 1. Build hash-to-index map (handles empty-route hash collisions)
    hash_to_idx, empty_route_hash, empty_routes_idxs = _build_hash_to_index_map(route_datas, route_data_idxs)

    best_result = []
    empty_route_iter = 0

    # 2. Iterate over stored (hash, RouteData) pairs and map back to current indices
    raw_changes = result[0] if ls_op in ALL_ROUTES_INPUT_OPERATORS else result[:-3]
    for rhash, route in raw_changes:
        if rhash == empty_route_hash:
            # 2a. Empty routes share a hash — assign them in order of occurrence
            best_result.append((empty_routes_idxs[empty_route_iter], route))
            empty_route_iter += 1
        else:
            best_result.append((hash_to_idx[rhash], route))

    return best_result


def _build_op_params(ls_op, route_datas, route_indices,
                     dm, cm, p, q, d, dc, v_cap, node_cap,
                     ff, cc, ccc, cd, fc, ca, indices, of,
                     rng_operators, operator_strategy, improve_delta,
                     curr_temperature, max_moves_per_string):
    """Assemble the positional parameter list for a single operator call.

    Each operator class expects a slightly different argument list. This function
    selects the correct list based on the operator's membership in the operator
    classification sets.

    Parameters
    ----------
    ls_op : callable
        The operator to be called.
    route_datas : list of RouteData
        Current solution routes.
    route_indices : tuple of int
        Indices of the routes to be passed to the operator.
    (remaining parameters)
        Problem data forwarded verbatim; see module-level docstring for semantics.

    Returns
    -------
    list
        Positional arguments to be unpacked as ls_op(*op_params).
    """
    if ls_op in INTRA_ROUTE_OPERATORS:
        # 1. Intra-route operators receive a single route sequence
        return [route_datas[route_indices[0]].route, dm, cm, q, operator_strategy, improve_delta]

    if ls_op not in ALL_ROUTES_INPUT_OPERATORS:
        # 2. Inter-route operators receive the RouteData objects for their routes
        return ([route_datas[ri] for ri in route_indices] +
                [dm, cm, p, q, ca, ccc, d, v_cap, node_cap, operator_strategy, improve_delta])

    if ls_op in CHANGE_CUSTOMER_ASSIGNMENTS:
        # 3. FacilityStringReplacement: receives full solution and covering info
        return [route_datas, dm, cm, p, q, d, v_cap, node_cap,
                ff, cc, cd, fc, ca, ccc, indices, of,
                rng_operators, operator_strategy, curr_temperature, max_moves_per_string]

    # 4. DepotIP: receives full route list and depot data
    return [route_datas, dm, cm, q, d, dc, node_cap, improve_delta]


def _package_intra_route_result(result, route_datas, route_indices, delta, dm):
    """Convert an intra-route operator result into the unified best_result format.

    Parameters
    ----------
    result : tuple
        Raw operator output; result[0] is the new route sequence.
    route_datas : list of RouteData
        Current solution routes.
    route_indices : tuple of int
        Single-element tuple with the index of the modified route.
    delta : float
        Cost improvement of the move (negative means cost reduction).
    dm : 2D array-like or None
        Distance matrix. When None, the new distance is derived from the cost.

    Returns
    -------
    list of tuple
        Single-element list [(route_index, new_RouteData)].
    """
    old_rd = route_datas[route_indices[0]]
    new_cost = old_rd.cost + delta

    # 1. Recompute distance from scratch when dm is available; otherwise derive from cost
    new_dist = route_objf_only_routing(result[0], dm) if dm is not None else new_cost

    new_rd = RouteData(result[0], new_cost, new_dist, old_rd.demand)
    return [(route_indices[0], new_rd)]


def _print_move_info(ls_op, ls_op_name, route_datas, route_indices,
                     route_count, result, skip_computation_known_moves):
    """Print a human-readable summary of the current operator call (debug mode only).

    Parameters
    ----------
    ls_op : callable
        The operator that was called.
    ls_op_name : str
        Full name of the operator (used to derive the short display name).
    route_datas : list of RouteData
        Current solution routes.
    route_indices : tuple of int
        Indices of routes passed to the operator.
    route_count : int
        Number of routes the operator takes as input.
    result : tuple
        Raw operator output.
    skip_computation_known_moves : bool
        Whether the result was retrieved from the move memory.
    """
    short_name = ls_op_name[3:-5]
    known_flag = f" known: {skip_computation_known_moves}"
    input_routes = [route_datas[i].route for i in route_indices]

    if route_count == 1:
        route_repr = [(r[1].route if isinstance(r, tuple) else r.route) if r else None
                      for r in result[:-2]]
        print("Compute:", input_routes, "->", route_indices,
              (route_repr, result[-2], result[-1]),
              "\t[" + short_name + "]" + known_flag)

    elif ls_op not in ALL_ROUTES_INPUT_OPERATORS:
        route_repr = [(r[1].route if isinstance(r, tuple) else r.route) if r else None
                      for r in result[:-3]]
        print("Compute:", input_routes, "->", route_indices,
              (route_repr, result[-3], result[-1]),
              "\t[" + short_name + "]" + known_flag)

    elif ls_op not in CHANGE_CUSTOMER_ASSIGNMENTS:
        route_repr = ([(r[1].route if isinstance(r, tuple) else r.route) if r else None
                       for r in result[:-3][0]]
                      if result[:-2][0] else [None])
        print("Compute:", input_routes, "->", route_indices,
              (route_repr, result[-2], result[-1]),
              "\t[" + short_name + "]" + known_flag)

    else:
        route_repr = ([(r[1].route if isinstance(r, tuple) else r.route) if r else None
                       for r in result[:-3][0]]
                      if result[:-2][0] else [None])
        print("Compute:", input_routes, "->", route_indices,
              (route_repr, result[-3], result[-2], result[-1]),
              "\t[" + short_name + "]" + known_flag)


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def compute_one_operator(ls_op, ls_op_name,
                         route_datas, route_data_idxs,
                         dm, cm, p, q, d, dc, v_cap, node_cap,
                         ff, cc, ccc, cd, fc, ca, indices, of,
                         operator_models, operator_measures, rng_operators,
                         operator_strategy,
                         apply_strategy,
                         print_info, compute_measures, max_moves_per_string, demand_per_depot,
                         improve_delta,
                         known_moves, curr_temperature):
    """Apply a single local search operator to the current solution and return the best move found.

    Iterates over all relevant route permutations, queries the move memory
    (known_moves) to skip repeated computations, constructs the operator's
    call parameters, invokes the operator, and tracks the best result.

    The function implements two selection strategies:

    - operator_strategy (LSOPT.FIRST_ACCEPT / LSOPT.BEST_ACCEPT):
      passed directly into the operator, controlling whether the operator itself
      stops at the first move or exhausts all candidate moves.
    - apply_strategy (APPLYOPT.FIRST_APPLY / APPLYOPT.BEST_APPLY):
      controls whether *this* function stops after the first route permutation
      that yields a valid move, or continues to find the best move across all
      permutations.

    Parameters
    ----------
    ls_op : callable
        The local search operator to apply.
    ls_op_name : str
        Full function name of the operator (e.g. "do_2opt_move").
    route_datas : list of RouteData
        Current solution routes.
    route_data_idxs : list of int
        Indices of active routes in route_datas.
    dm : 2D array-like or None
        Distance matrix.
    cm : 2D array-like
        Cost matrix.
    p : int
        Maximum number of facilities per route.
    q : float
        Maximum allowed route distance.
    d : array-like
        Node demands (facilities and depots).
    dc : array-like
        Depot opening costs.
    v_cap : float or None
        Vehicle capacity.
    node_cap : dict or None
        Per-node capacity limits.
    ff : set
        Fixed (mandatory) facilities.
    cc : dict
        Feasible facilities per customer.
    ccc : dict
        Customer covering costs per (customer, facility) pair.
    cd : array-like
        Customer demands.
    fc : dict
        Feasible customers per facility.
    ca : list
        Current customer-to-facility assignments.
    indices : dict
        Node-type index maps (keys: "d", "f", "c").
    of : object
        Objective function handle or related data (forwarded to covering operators).
    operator_models : dict
        Cache of pre-built MIP models, keyed by operator name. Used by operators
        in KEEP_START_MODEL_OPERATORS to avoid rebuilding the model each call.
    operator_measures : dict
        Performance log; operator_measures[ls_op_name] is a 4-element list
        [total_time_ns, total_computations, no_improvements, total_contributed_delta].
    rng_operators : numpy.random.Generator
        Random number generator used to shuffle route permutations.
    operator_strategy : LSOPT
        Strategy passed into the operator (FIRST_ACCEPT or BEST_ACCEPT).
    apply_strategy : APPLYOPT
        Strategy for selecting across route permutations.
    print_info : bool
        If True, print a debug summary after each operator call.
    compute_measures : bool
        If True, accumulate runtime and computation-count statistics in
        operator_measures.
    max_moves_per_string : int
        Maximum accepted solution changes per starting facility in
        FacilityStringReplacement (forwarded as nmax).
    demand_per_depot : dict
        Mapping {depot_index: demand} for the current solution; used as a
        secondary cache key for inter-route move memory entries.
    improve_delta : float or None
        Acceptance threshold passed to the operator.
    known_moves : dict
        Nested move-memory dictionary; known_moves[route_hashes][op_name]
        stores previously computed results, keyed by route-hash tuples.
    curr_temperature : float
        Current simulated annealing temperature (forwarded to
        FacilityStringReplacement).

    Returns
    -------
    best_result : list of tuple or None
        List of (route_index, RouteData) pairs describing the best move, or
        None if no valid move was found.
    best_delta : float or None
        Cost improvement of the best move (negative = improvement), or None.
    best_reduced_depots : list or None
        Depots whose demand is reduced by the best move, or None.
    best_demand_deltas : list or None
        List of (depot_index, demand_delta) tuples for the best move, or None.
    best_customer_changes : object or None
        Customer assignment changes produced by covering operators, or None.
    no_lsop_move_found : set
        Route-index tuples for which the operator found no feasible move.
    move_found : bool
        True if at least one valid move was found.
    known_moves : dict
        Updated move-memory dictionary (modified in-place and also returned).
    """

    # 1. Initialization
    if print_info:
        print(f"Start new iteration with {ls_op_name}")

    # 1.1 Initialize performance-logging accumulators if requested
    if compute_measures:
        operator_time = 0
        operator_computations = 0

    # 1.2 Variables storing the best move found across all route permutations
    best_delta = None
    best_result = None
    best_reduced_depots = None
    best_demand_deltas = None
    best_customer_changes = None

    # 1.3 Determine how many routes the operator expects by inspecting its signature
    # Assumption: routes are listed first in the signature, followed by dm
    ls_op_args = getfullargspec(ls_op)[0]
    route_count = ls_op_args.index('dm') if ls_op not in ALL_ROUTES_INPUT_OPERATORS else len(route_datas)
    op_order_sensitive = ls_op in ROUTE_ORDER_SENSITIVE_OPERATORS

    # 1.4 Serialize demand_per_depot for use as a secondary move-memory key
    # (needed because the best inter-route move depends on current depot loads)
    sorted_demands_per_depot = tuple(sorted(demand_per_depot.items(), key=lambda x: x[0]))

    # 1.5 Track route-index tuples for which no move was found
    no_lsop_move_found = set()

    # 1.6 Generate route permutations
    # For operators that do not consume all routes, permutations are shuffled; operators that take all routes only
    # need one ordering
    if ls_op not in ALL_ROUTES_INPUT_OPERATORS:
        route_permutations = get_randomized_permutations(route_data_idxs, route_count, rng_operators)
    else:
        route_permutations = permutations(route_data_idxs, route_count)

    # 2. Main loop: apply the operator to each route permutation
    for route_indices in route_permutations:

        # 2.1 Build route-hash key; sort hashes for order-invariant operators so that
        # (route_A, route_B) and (route_B, route_A) share the same memory entry
        if not op_order_sensitive:
            route_hashes = tuple(sorted([route_datas[ri].hash for ri in route_indices]))
        else:
            route_hashes = tuple([route_datas[ri].hash for ri in route_indices])

        # 2.2 Skip permutations that are out of canonical order for order-invariant operators
        # This avoids evaluating symmetric duplicates
        if (not op_order_sensitive) and (not is_sorted(route_indices)):
            continue

        # 2.3 Check move memory for a previously computed result
        skip_computation_known_moves = False
        op_short_name = ls_op_name[3:-5]  # Strip "do_" prefix and "_move" suffix

        if op_short_name in known_moves[route_hashes]:
            if ls_op in INTRA_ROUTE_OPERATORS:
                # 2.3.1 Intra-route: result stored directly (no depot-demand key needed)
                skip_computation_known_moves = True
                result = known_moves[route_hashes][op_short_name]
            else:
                # 2.3.2 Inter/all-route: also keyed by current depot demands
                if sorted_demands_per_depot in known_moves[route_hashes][op_short_name]:
                    skip_computation_known_moves = True
                    if ls_op in CHANGE_CUSTOMER_ASSIGNMENTS:
                        customer_changes, result = known_moves[route_hashes][op_short_name][sorted_demands_per_depot]
                    else:
                        result = known_moves[route_hashes][op_short_name][sorted_demands_per_depot]

        if print_info and skip_computation_known_moves:
            print("Skipping computation, move already performed before.")

        # 2.4 Build the operator's call parameters
        op_params = _build_op_params(ls_op, route_datas, route_indices, dm, cm, p, q, d, dc, v_cap, node_cap,
                                     ff, cc, ccc, cd, fc, ca, indices, of, rng_operators, operator_strategy, improve_delta,
                                     curr_temperature, max_moves_per_string)

        # 2.5 For MIP-based operators: reuse a previously built model if available
        if ls_op in KEEP_START_MODEL_OPERATORS:
            model = operator_models[ls_op_name]
            if model is not None:
                # 2.5.1 Model already built: pass it in and skip model construction
                op_params = op_params + [operator_models[ls_op_name], False]
            else:
                # 2.5.2 Model not yet built: signal that it should be constructed
                op_params = op_params + [None, True]

        # 2.6 Invoke the operator (unless result was retrieved from move memory)
        if compute_measures:
            time_before = time.perf_counter_ns()

        if not skip_computation_known_moves:
            if ls_op in KEEP_START_MODEL_OPERATORS:
                # 2.6.1 MIP-based operators return (model, result); cache the model
                model, result = ls_op(*op_params)
                if model is not None:
                    operator_models[ls_op_name] = model
            elif ls_op in CHANGE_CUSTOMER_ASSIGNMENTS:
                # 2.6.2 Covering operators return (customer_changes, result)
                customer_changes, result = ls_op(*op_params)
            else:
                # 2.6.3 Standard operators return result directly
                result = ls_op(*op_params)

        if compute_measures:
            operator_time += time.perf_counter_ns() - time_before
            operator_computations += 1

        if print_info:
            _print_move_info(ls_op, ls_op_name, route_datas, route_indices,
                             route_count, result, skip_computation_known_moves)

        # 3. Evaluate the operator result
        delta = result[-1]

        # 3.1 No move found: remember and continue to next permutation
        if delta is None:
            no_lsop_move_found.update((route_indices,))
            if ls_op in ALL_ROUTES_INPUT_OPERATORS:
                break  # All-route operators only have one permutation
            continue

        # 3.2 A move was found: check whether it is better than the current best

        # 3.2.1 Intra-route operators: each route contributes independently to the same
        # best_delta and the result structure is simpler (no depot-demand key)
        if ls_op in INTRA_ROUTE_OPERATORS:
            # Store result in move memory (only when freshly computed)
            if not skip_computation_known_moves:
                known_moves[route_hashes][op_short_name] = result

            # Update best move if this permutation produced a better delta
            if best_delta is None or delta + S_EPS < best_delta:
                best_result = _package_intra_route_result(result, route_datas, route_indices, delta, dm)
                best_delta = delta
                best_reduced_depots = None
                best_demand_deltas = None
                best_customer_changes = None

        # 3.2.2 All other operators: result structure is richer; move memory keyed by depot demands
        else:
            if best_result is None or delta + S_EPS < best_delta:
                # a) Reconstruct best_result from cached hash-keyed data
                if skip_computation_known_moves:
                    best_result = _unpack_result_from_memory(result, route_datas, route_data_idxs, ls_op)

                # b) Fresh result: zip route indices with raw operator output
                else:
                    if ls_op not in ALL_ROUTES_INPUT_OPERATORS:
                        best_result = list(zip(route_indices, result[:-3]))
                    else:
                        # Unpack the list and pair with route indices to preserve ordering
                        best_result = list(zip(route_data_idxs, *result[:-3]))

                # c) Record best delta and associated move metadata
                best_delta = delta
                best_reduced_depots = result[-2]   # Depots with reduced demand
                best_demand_deltas = result[-3]    # (depot_index, demand_delta) tuples
                best_customer_changes = customer_changes if ls_op in CHANGE_CUSTOMER_ASSIGNMENTS else None

                # d) Store result in move memory (only when freshly computed)
                # Route indices can change between iterations, so results are stored using route hashes rather than indices
                if not skip_computation_known_moves:
                    stored_result = extend_results_by_hashes(result, route_datas, route_indices, ls_op)
                    if ls_op in CHANGE_CUSTOMER_ASSIGNMENTS:
                        known_moves[route_hashes][op_short_name][sorted_demands_per_depot] = (
                            best_customer_changes, stored_result
                        )
                    else:
                        known_moves[route_hashes][op_short_name][sorted_demands_per_depot] = stored_result

        # 3.3 Stop after the first improving permutation if requested
        if apply_strategy == APPLYOPT.FIRST_APPLY:
            break

        # 3.4 All-route operators only have a single permutation: always break after evaluating the first 'permutation'
        if ls_op in ALL_ROUTES_INPUT_OPERATORS:
            break

    # 4. Accumulate performance statistics
    if compute_measures:
        operator_measures[ls_op_name][0] += operator_time
        operator_measures[ls_op_name][1] += operator_computations

    return (best_result, best_delta, best_reduced_depots, best_demand_deltas, best_customer_changes, no_lsop_move_found,
            best_result is not None, known_moves)