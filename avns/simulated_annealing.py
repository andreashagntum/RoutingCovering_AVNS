"""Simulated annealing criteria and solution acceptance logic.

This module implements simulated annealing (SA) temperature cooling and
acceptance decisions for the AVNS. It also handles solution reconstruction
from move results and tabu list management.

References
----------
Sacramento, D., Pisinger, D., & Ropke, S. (2019). An adaptive large
neighborhood search metaheuristic for the vehicle routing problem with
time windows. Transportation Research Part C, 104, 368-377.
"""

from numpy import exp
from avns.data_structures.solution_classes import CoveringRoutePool, CoveringRoute
from avns.eps_config import S_EPS


# ---------------------------------------------------------------------------
# Temperature management
# ---------------------------------------------------------------------------

def update_temperature(start_temperature, t_curr, t_max):
    """Update temperature using linear cooling schedule.

    Implements the temperature decay procedure from Sacramento, Pisinger &
    Ropke (2019): temperature decreases linearly from start_temperature
    to S_EPS (a small positive floor value).

    Parameters
    ----------
    start_temperature : float
        The initial temperature at the start of the search.
    t_curr : float
        Current iteration or time counter (0 <= t_curr <= t_max).
    t_max : float
        Maximum iteration or time counter (defines search horizon).

    Returns
    -------
    float
        New temperature value, always >= S_EPS to avoid division by zero
        in acceptance probability computation.
    """
    # 1. Apply linear cooling: temp = start_temp * (1 - progress_fraction)
    new_temperature = start_temperature * (1 - t_curr / t_max)

    # 2. Enforce floor to avoid numerical issues
    return max(new_temperature, S_EPS)


# ---------------------------------------------------------------------------
# Solution acceptance decision
# ---------------------------------------------------------------------------

def check_solution_acceptance(current_solution, new_solution_cost, best_solution, curr_temperature,
                             solution_stats, global_solutions_found_at,
                             improved_solutions_found_at, improvements_per_operator, operator_id,
                             iter_cnt, best_result, best_customer_changes, data_instance,
                             tabu_list, tabu_list_size, rng, dm, cm, ccc):
    """Decide whether to accept a new solution using SA and tabu criteria.

    Evaluates a move candidate using a two-stage process:
    1. **Improvement check**: If cost improved, accept unless tabu
    2. **SA acceptance**: Otherwise, accept probabilistically using
       the Metropolis criterion exp((old_cost - new_cost) / temperature)

    Both stages also check the tabu list: solutions with hashes in the
    tabu list are rejected unless they represent a new global best.

    Parameters
    ----------
    current_solution : CoveringRoutePool
        The current solution before the move.
    new_solution_cost : float
        Cost of the proposed solution (pre-computed by the operator).
    best_solution : CoveringRoutePool
        The best solution found so far in the entire search.
    curr_temperature : float
        Current annealing temperature (controls SA acceptance rate).
    solution_stats : dict
        Mutable dict tracking acceptance outcomes; keys include
        "local_improvement", "accepted_by_SA", "rejected_tabu",
        "rejected_SA", "new_global_best".
    global_solutions_found_at : list
        Iteration indices where global best solutions were found;
        appended when a new record is discovered.
    improved_solutions_found_at : list
        Iteration indices where any improving solution was found;
        appended on local improvement acceptance.
    improvements_per_operator : dict
        Dict mapping operator_id -> {"local": count, "global": count};
        updated to track which operators found improvements.
    operator_id : int
        Unique identifier of the operator that generated the move.
    iter_cnt : int
        Current iteration/time counter.
    best_result : list of tuple
        List of (route_idx, new_route_data) tuples describing which routes
        changed. Route data is None if the route was not modified.
    best_customer_changes : list of tuple or None
        List of (facility_id, new_customer_set) tuples for facilities whose
        customer assignments changed. None if no covering changes.
    data_instance : instance data object
        Problem instance; passed to solution reconstruction.
    tabu_list : list of int
        List of solution hashes currently in the tabu list.
    tabu_list_size : int
        Maximum size of tabu list (FIFO when exceeded).
    rng : numpy.random.Generator
        Random number generator for probabilistic acceptance.
    dm : 2D array-like or None
        Distance matrix; passed to solution reconstruction.
    cm : 2D array-like
        Cost matrix; passed to solution reconstruction.
    ccc : dict
        Customer covering costs; passed to solution reconstruction.

    Returns
    -------
    tuple
        (accepted, new_solution, solution_stats, global_solutions_found_at,
         improved_solutions_found_at, improvements_per_operator,
         acceptance_reason, tabu_list)
        where:
        - accepted (bool): True if the move is accepted, False otherwise.
        - new_solution (CoveringRoutePool or None): The reconstructed solution
          if accepted, None otherwise.
        - solution_stats, global_solutions_found_at, improved_solutions_found_at,
          improvements_per_operator, tabu_list: Updated tracking structures.
        - acceptance_reason (str): One of "local_improvement", "SA_accepted",
          "SA_rejected", "tabu_rejected".
    """
    # 1. Check if new solution is improving (better cost than current)
    if new_solution_cost < current_solution.cost:
        return _handle_improving_move(
            current_solution, new_solution_cost, best_solution,
            solution_stats, global_solutions_found_at, improved_solutions_found_at,
            improvements_per_operator, operator_id, iter_cnt,
            best_result, best_customer_changes, data_instance, tabu_list, tabu_list_size,
            dm, cm, ccc
        )

    # 2. Otherwise apply SA criterion with current temperature
    else:
        return _handle_non_improving_move(
            current_solution, new_solution_cost, curr_temperature,
            solution_stats, global_solutions_found_at, improved_solutions_found_at,
            improvements_per_operator, operator_id, iter_cnt,
            best_result, best_customer_changes, data_instance, tabu_list, tabu_list_size,
            rng, dm, cm, ccc
        )


def _handle_improving_move(current_solution, new_solution_cost, best_solution,
                          solution_stats, global_solutions_found_at, improved_solutions_found_at,
                          improvements_per_operator, operator_id, iter_cnt,
                          best_result, best_customer_changes, data_instance,
                          tabu_list, tabu_list_size, dm, cm, ccc):
    """Accept an improving move after checking tabu status.

    Parameters
    ----------
    (See check_solution_acceptance for parameter descriptions)

    Returns
    -------
    tuple
        (accepted, new_solution, ...) - see check_solution_acceptance
    """
    # 1. Initialize tracking
    reason = "local_improvement"
    solution_stats["local_improvement"] += 1
    improvements_per_operator[operator_id]["local"] += 1
    improved_solutions_found_at.append(iter_cnt)
    print(f"New solution is improving: accepted.")

    # 2. Reconstruct the new solution from move description
    new_solution = create_new_sol(current_solution, best_result, best_customer_changes,
                                 data_instance, dm, cm, ccc)

    # 3. Check tabu list: improving moves can override tabu status if they hit global best
    if new_solution.hash not in tabu_list:
        # 3.1 Solution is not tabu: accept and update tabu list
        tabu_list.append(new_solution.hash)
        if len(tabu_list) > tabu_list_size:
            tabu_list.pop(0)

        # 3.2 Check if this is a new global best
        if new_solution_cost < best_solution.cost:
            solution_stats["new_global_best"] += 1
            improvements_per_operator[operator_id]["global"] += 1
            global_solutions_found_at.append(iter_cnt)

        return True, new_solution, solution_stats, global_solutions_found_at, \
               improved_solutions_found_at, improvements_per_operator, reason, tabu_list

    else:
        # 3.3 Solution is tabu: reject improving move (strict tabu)
        solution_stats["rejected_tabu"] += 1
        print(f"New solution rejected because move was tabu.")
        reason = "tabu_rejected"
        return False, None, solution_stats, global_solutions_found_at, \
               improved_solutions_found_at, improvements_per_operator, reason, tabu_list


def _handle_non_improving_move(current_solution, new_solution_cost, curr_temperature,
                               solution_stats, global_solutions_found_at, improved_solutions_found_at,
                               improvements_per_operator, operator_id, iter_cnt,
                               best_result, best_customer_changes, data_instance,
                               tabu_list, tabu_list_size, rng, dm, cm, ccc):
    """Apply SA criterion to a non-improving move.

    Uses the Metropolis criterion to probabilistically accept worse solutions,
    enabling escape from local optima. Then checks tabu status.

    Parameters
    ----------
    (See check_solution_acceptance for parameter descriptions)

    Returns
    -------
    tuple
        (accepted, new_solution, ...) - see check_solution_acceptance
    """
    # 1. Compute SA acceptance probability (Metropolis criterion)
    # Reference: Sacramento, Pisinger & Ropke (2019)
    prob_accept = exp((current_solution.cost - new_solution_cost) / curr_temperature)

    # 2. Cap probability at 1.0 to ensure valid probability distribution
    # (can exceed 1.0 if new_solution_cost > current_solution.cost but difference is small)
    prob_accept = min(prob_accept, 1.0)

    # 3. Make acceptance decision
    accept = rng.choice(a=[True, False], p=[prob_accept, 1 - prob_accept])

    if accept:
        # 3.1 Move was accepted by SA: reconstruct solution and check tabu
        return _handle_sa_accepted_move(
            current_solution, new_solution_cost,
            solution_stats, global_solutions_found_at, improved_solutions_found_at,
            improvements_per_operator, operator_id, iter_cnt,
            best_result, best_customer_changes, data_instance, tabu_list, tabu_list_size,
            prob_accept, dm, cm, ccc
        )
    else:
        # 3.2 Move was rejected by SA
        solution_stats["rejected_SA"] += 1
        print(f"New solution rejected by SA. Acceptance probability was {round(prob_accept * 100, 3)}%")
        reason = "SA_rejected"
        return False, None, solution_stats, global_solutions_found_at, \
               improved_solutions_found_at, improvements_per_operator, reason, tabu_list


def _handle_sa_accepted_move(current_solution, new_solution_cost,
                             solution_stats, global_solutions_found_at, improved_solutions_found_at,
                             improvements_per_operator, operator_id, iter_cnt,
                             best_result, best_customer_changes, data_instance,
                             tabu_list, tabu_list_size, prob_accept, dm, cm, ccc):
    """Accept a move that passed SA criterion, checking tabu status.

    Parameters
    ----------
    (See check_solution_acceptance for parameter descriptions plus:)
    prob_accept : float
        The acceptance probability used (for logging).

    Returns
    -------
    tuple
        (accepted, new_solution, ...) - see check_solution_acceptance
    """
    # 1. Reconstruct the new solution
    new_solution = create_new_sol(current_solution, best_result, best_customer_changes,
                                 data_instance, dm, cm, ccc)

    # 2. Check tabu list
    if new_solution.hash not in tabu_list:
        # 2.1 Solution is not tabu: accept
        reason = "SA_accepted"
        print(f"New solution non-improving, but accepted by SA.")
        solution_stats["accepted_by_SA"] += 1

        # 2.2 Update tabu list (FIFO)
        tabu_list.append(new_solution.hash)
        if len(tabu_list) > tabu_list_size:
            tabu_list.pop(0)

        return True, new_solution, solution_stats, global_solutions_found_at, \
               improved_solutions_found_at, improvements_per_operator, reason, tabu_list

    else:
        # 2.3 Solution is tabu: reject SA-accepted move
        solution_stats["rejected_tabu"] += 1
        print(f"New solution rejected because move was tabu.")
        reason = "tabu_rejected"
        return False, None, solution_stats, global_solutions_found_at, \
               improved_solutions_found_at, improvements_per_operator, reason, tabu_list


# ---------------------------------------------------------------------------
# Solution reconstruction
# ---------------------------------------------------------------------------

def create_new_sol(solution, best_result, best_customer_changes, data_instance, dm, cm, ccc):
    """Reconstruct a complete solution from a move description.

    Combines the current solution with move-specific changes (modified routes
    and/or customer reassignments) to produce a new complete solution.
    Routes not mentioned in best_result are copied unchanged.

    Note
    ----
    best_result and best_customer_changes are move description structures as
    returned by local_search.compute_operator. They describe only the changes,
    not a complete solution.

    Parameters
    ----------
    solution : CoveringRoutePool
        Current solution; serves as the base for reconstruction.
    best_result : list of tuple
        List of (route_idx, new_route_data) tuples. new_route_data is:
        - None if the route was not modified
        - A RouteData object with modified tour/coverings otherwise
    best_customer_changes : list of tuple or None
        List of (facility_id, new_customer_set) tuples for facilities whose
        customer assignments changed. None if no changes.
    data_instance : instance data object
        Problem instance; passed to route constructors.
    dm : 2D array-like or None
        Distance matrix; passed to route constructors.
    cm : 2D array-like
        Cost matrix; passed to route constructors.
    ccc : dict
        Customer covering costs; passed to route constructors.

    Returns
    -------
    CoveringRoutePool
        Complete new solution with all routes reconstructed.
    """
    new_solution = CoveringRoutePool()

    # 1. Index customer changes by facility for O(1) lookup
    customer_changes_per_facil = _index_customer_changes(best_customer_changes)

    # 2. Index changed routes by route index for O(1) lookup
    changed_routes = {ri: new_rd for (ri, new_rd) in best_result}

    # 3. Reconstruct all routes
    for idx in solution.routes:
        if idx in changed_routes:
            # 3.1 Route was changed by the operator
            new_rd = changed_routes[idx]
            if new_rd is None:
                # 3.1.1 Entry exists in best_result but marked as unchanged (None)
                _add_copied_route(new_solution, solution.routes[idx], data_instance, dm, cm, ccc)
            else:
                # 3.1.2 Route was modified: apply customer changes if any
                _add_modified_route(new_solution, new_rd, customer_changes_per_facil,
                                   solution, data_instance, dm, cm, ccc)
        else:
            # 3.2 Route was not mentioned in best_result: copy unchanged
            _add_copied_route(new_solution, solution.routes[idx], data_instance, dm, cm, ccc)

    return new_solution


def _index_customer_changes(best_customer_changes):
    """Build a facility-indexed dict of customer change information.

    Parameters
    ----------
    best_customer_changes : list of tuple or None
        List of (facility_id, new_customer_set) tuples.

    Returns
    -------
    dict
        Maps facility_id -> new_customer_set for quick lookup.
    """
    # 1. Return empty dict if no changes provided
    if best_customer_changes is None:
        return {}

    # 2. Index changes by facility
    return {f: cch for (f, cch) in best_customer_changes}


def _add_copied_route(new_solution, source_route, data_instance, dm, cm, ccc):
    """Copy a route unchanged from source solution to new solution.

    Parameters
    ----------
    new_solution : CoveringRoutePool
        Target solution; modified in place.
    source_route : CoveringRoute
        Route to copy.
    data_instance : instance data object
        Passed to route constructor.
    dm, cm, ccc : various
        Passed to route constructor.
    """
    # 1. Create a deep copy of the source route
    copied_route = source_route.safe_copy(data_instance.cost_json, data_instance.facility_list,
                                         data_instance.customer_dict, data_instance.covering_cost_json,
                                         data_instance.distance_json, dm, cm, ccc)

    # 2. Ensure hash is up-to-date (safe_copy sometimes loses canonical ordering)
    copied_route.hash = copied_route.unique_identifier()

    # 3. Add to the new solution
    new_solution.add_route(copied_route)


def _add_modified_route(new_solution, new_route_data, customer_changes_per_facil,
                       current_solution, data_instance, dm, cm, ccc):
    """Reconstruct a modified route with changed customer assignments.

    Applies customer-level changes to a modified route and creates
    a new CoveringRoute object.

    Parameters
    ----------
    new_solution : CoveringRoutePool
        Target solution; modified in place.
    new_route_data : RouteData
        Modified route data with updated tour but old coverings.
    customer_changes_per_facil : dict
        Maps facility_id -> new_customer_set.
    current_solution : CoveringRoutePool
        Current solution; used as fallback for unchanged facility coverings.
    data_instance : instance data object
        Passed to route constructor.
    dm, cm, ccc : various
        Passed to route constructor.
    """
    # 1. Build coverings dict by applying changes to each facility
    coverings = {}
    for f in new_route_data.route[1:-1]:
        # 1.1 Use changed covering if available; fallback to original otherwise
        if f in customer_changes_per_facil:
            coverings[f] = customer_changes_per_facil[f]
        else:
            coverings[f] = current_solution.coverings[f]

    # 2. Create new CoveringRoute object with modified tour and coverings
    route = CoveringRoute(
        tour=new_route_data.route,
        coverings=coverings,
        cost_json=data_instance.cost_json,
        facility_list=list(current_solution.coverings.keys()),
        customer_dict=data_instance.customer_dict,
        covering_cost_json=data_instance.covering_cost_json,
        distance_json=data_instance.distance_json,
        has_distance_data=data_instance.has_distance_data,
        dm=dm,
        cm=cm,
        ccc=ccc
    )

    # 3. Add to the new solution
    new_solution.add_route(route)