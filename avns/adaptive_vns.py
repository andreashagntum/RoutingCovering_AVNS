"""Adaptive Variable Neighborhood Search (AVNS) for the CTLRP.

This module is the top-level entry point for the AVNS algorithm. It contains:

- fctn adaptive_vns — the core AVNS loop for a single run.
- fctn call_adaptive_vns — orchestrates multiple runs, aggregates results.
- fctn execute_operator — prepares inputs, calls one operator, applies its move.
- fctn select_operator_ls — roulette-wheel operator selection.
- fctn update_score_ls — segment score update after each operator call.
- fctn update_solutions — propagates an accepted solution into the incumbent.
- fctn _validate_solution_changes — debug-mode consistency check after a move.

Algorithm outline (per run)
----------------------------
1. Construct an initial feasible solution using the greedy constructive
   heuristic (fctn avns.constructive_heuristic.construct_initial_solution).
2. Initialize operator scores, the tabu list, and the SA temperature.
3. Main loop (until the runtime budget t_max is exhausted):

   a. **Shaking** — when stagnation is detected (no improvement in the last
      max_iterations_without_new_best_sol iterations) or all operators are
      tabu / infeasible, perturb the best solution via
      fctn avns.shaking.shake_constructive_heur.
   b. **Operator selection** — choose one operator via roulette-wheel selection
      weighted by exponentially smoothed historical scores.
   c. **Operator execution** — call the chosen operator to search its
      neighbourhood; the operator returns the best (or first improving) move.
   d. **Acceptance** — apply the SA criterion and tabu list to decide whether
      to accept the returned move.
   e. **Score update** — accumulate segment scores; flush to global scores every
      segment_length iterations using exponential smoothing (rate
      smoothing_rate).
   f. **Temperature update** — linearly cool the SA temperature based on elapsed
      time.
"""

import datetime
import json
import os
import time
import traceback
from collections import defaultdict

from numpy import mean, median, random, std

from avns.constructive_heuristic import construct_initial_solution
from avns.data_structures.data_classes import DataIntegration, InstanceData
from avns.local_search.compute_operator import RouteData, compute_one_operator
from avns.local_search.customer_operators import (do_facility_string_replacement1_move, do_facility_string_replacement3_move,
                                                  do_facility_string_replacement5_move)
from avns.local_search.decorators import APPLYOPT, KEEP_START_MODEL_OPERATORS, LSOPT
from avns.local_search.depot_route_operators import do_depot_ip_move
from avns.local_search.inter_route_operators import do_1point_move, do_2optstar_move, do_2point_move, do_cross_string_move
from avns.local_search.intra_route_operators import do_2opt_move, do_exchange_move, do_relocate_move
from avns.scoring import update_score_ls, select_operator_ls
from avns.local_search.operator_auxiliary import print_correct_implicit_computation_check, validate_solution_changes
from avns.shaking import check_shaking, shake_constructive_heur
from avns.simulated_annealing import check_solution_acceptance, update_temperature
from avns.utils.auxiliary import (blockPrint, enablePrint, handle_numpy_types, print_aggregated_op_results,
                                  print_total_results, afg_print_info_and_create_plot, unpack_from_config_file, update_solutions)
from avns.utils.plot_solutions import generate_plot


# ---------------------------------------------------------------------------
# Core AVNS loop
# ---------------------------------------------------------------------------

def adaptive_vns(covering, data_instance, operator_set, lsopt_rule,
                 construction_heur_iter_cnt, shaking_heur_iter_cnt,
                 initial_temperature, t_max,
                 apply_strategy, default_score, segment_length, smoothing_rate,
                 improve_delta, compute_measures, print_info, log_results,
                 neighborhood_structure, tabu_list_size,
                 max_iterations_without_new_best_sol,
                 verbose, score_increases, run_iter, constructive_shaking_probs,
                 target_path, max_moves_per_string,
                 rng, rng_operators, rng_shaking,
                 debug=False, replay_vns_history=None):
    """Run one instance of the AVNS and return the best solution found.

    Supports a *replay mode* for determinism verification: when replay_vns_history is provided, the algorithm replays
    the recorded sequence of operator selections, SA decisions, and shaking steps from a prior run and asserts that all
    outcomes match.

    Parameters
    ----------
    covering : str
        Instance identifier used as a filename prefix when logging results.
    data_instance : InstanceData
        Problem data (distances, capacities, costs, coverings).
    operator_set : dict mapping str -> callable
        Available local search operators. Keys are operator names; values are
        the operator functions.
    lsopt_rule : LSOPT
        Acceptance strategy forwarded to each operator (BEST_ACCEPT or
        FIRST_ACCEPT).
    construction_heur_iter_cnt : int
        Number of independent construction heuristic attempts per call to
        fctn avns.constructive_heuristic.construct_initial_solution.
    shaking_heur_iter_cnt : int
        Maximum number of repair attempts inside
        fctn avns.shaking.shake_constructive_heur before giving up.
    initial_temperature : float
        SA starting temperature expressed as a fraction of the initial solution
        cost (normalized following Sacramento, Ropke & Pisinger 2019).
    t_max : float
        Maximum CPU runtime in seconds.
    apply_strategy : APPLYOPT
        Controls whether the first improving route combination is applied
        (FIRST_APPLY) or all combinations are evaluated and the best is applied
        (BEST_APPLY).
    default_score : float
        Initial score assigned to every operator at the start of a run.
    segment_length : int
        Number of iterations between global score updates.
    smoothing_rate : float
        Exponential smoothing weight for historical scores in [0, 1]. Higher
        values preserve history more; lower values react faster to recent
        performance.
    improve_delta : float or None
        Acceptance threshold passed to each operator. Only moves with
        delta < improve_delta are accepted.
    compute_measures : bool
        When True, per-operator runtime and improvement statistics are
        accumulated in operator_measures.
    print_info : bool
        When True, detailed per-iteration information is printed.
    log_results : bool
        When True, the VNS history is serialised to a JSON file at
        target_path.
    neighborhood_structure : list of str
        Ordered list of operator names that form the active neighborhood.
        Only operators in this list are eligible for selection.
    tabu_list_size : int
        Maximum number of recent solution hashes to keep in the tabu list.
    max_iterations_without_new_best_sol : int
        Number of consecutive non-improving iterations before a shaking step
        is triggered.
    verbose : bool
        When False, all print output is suppressed via blockPrint().
    score_increases : list of float
        Score deltas [new_global_best, local_best, accepted_SA, rejected]
        applied after each operator call.
    run_iter : int
        Index of the current run within a multi-run experiment; used as a
        filename suffix when logging results.
    constructive_shaking_probs : list of tuple of float
        One (perc_customers, perc_facilities, perc_depots) triple per
        shaking neighborhood level.
    target_path : str
        Directory path for result and log files.
    max_moves_per_string : int
        Maximum number of accepted moves per facility in the
        facilityStringReplacement operator.
    rng : numpy.random.Generator
        Main RNG used for operator selection and SA acceptance decisions.
    rng_operators : numpy.random.Generator
        RNG forwarded to operators that require internal randomness (e.g.,
        facilityStringReplacement).
    rng_shaking : numpy.random.Generator
        RNG used exclusively during the shaking step.
    debug : bool, optional
        When True, solution correctness is validated after every move and an
        exception is raised on any violation.
    replay_vns_history : dict or None, optional
        Prior VNS history to replay for determinism verification. When None,
        the algorithm runs normally.

    Returns
    -------
    best_solution : CoveringRoutePool or None
        Best feasible solution found, or None if no solution was constructed.
    best_solution_cost : float or None
        Objective value of the best solution, or None on failure.
    vns_history : dict or None
        Complete record of operator calls, SA decisions, and shaking steps for
        potential replay, or None on failure.
    operator_stats : dict or None
        Per-operator move counts categorised by outcome (improving, non-
        improving accepted/rejected, tabu-rejected, infeasible), or None on
        failure.
    """
    try:
        # 1. Initialize
        # 1.1 Suppress print output when not in verbose mode
        if not verbose:
            blockPrint()

        # 1.2 Set up replay mode if a prior run history is provided
        if replay_vns_history is not None:
            replay = True
            replay_moves = replay_vns_history["moves"]
        else:
            replay = False
            replay_moves = None

        # 1.3 Initialize operator scores and per-segment accumulators
        scores = {o: default_score for o in operator_set}
        operator_exec_cnt = {o: 0 for o in operator_set}           # Total calls per operator across all segments
        scores_segment = {o: 0 for o in operator_set}              # Accumulated scores within the current segment
        operator_exec_cnt_segment = {o: 0 for o in operator_set}   # Calls per operator within the current segment

        # 1.4 Initialize solution-acceptance and improvement counters
        solution_stats = {
            "new_global_best": 0,
            "local_improvement": 0,
            "accepted_by_SA": 0,
            "rejected_SA": 0,
            "rejected_tabu": 0,
        }
        global_solutions_found_at = []    # Iterations at which a new global best was found (for logging)
        improved_solutions_found_at = []  # Iterations at which any local improvement was found (for logging)
        improvements_per_operator = {op: {"local": 0, "global": 0} for op in operator_set}
        iteration_stats = {}              # iter -> delta if move found, "infeas" if not
        operator_stats = {
            op: {
                "infeasible_move": 0,
                "improving_move": 0,
                "nonimproving_accepted": 0,
                "nonimproving_rejected": 0,
                "tabu_rejected": 0,
            }
            for op in operator_set
        }

        # 1.5 Unpack problem data into the flat arrays expected by operator functions
        dm, cm, dc, ccc, ccc_sorted, node_cap, v_cap, ff, cc, cd, fc, fn, fnq = (
            data_instance.compute_distance_matrix_capacity_list()
        )
        crd = data_instance.customer_reassignment_delta   # Customer reassignment delta lookup

        # 1.6 Node-index sets used throughout the local search
        indices = {"d": data_instance.depot_list,
                   "f": data_instance.facility_list,
                   "c": data_instance.customer_list}

        # 1.7 Persistent Gurobi models for operators that build and reuse a MIP
        operator_models = {ls_op.__name__: None for ls_op in operator_set.values() if ls_op in KEEP_START_MODEL_OPERATORS}

        # 1.8 Per-operator performance accumulators: [search_time, #computations, #improvements, total_delta]
        operator_measures = ({operator_id: [0, 0, 0, 0] for operator_id in operator_set} if compute_measures else None)

        # 1.9 Known-moves cache and list of operators exhausted without a solution change
        known_moves = defaultdict(lambda: defaultdict(dict))  # (route_hash_tuple, op_key) -> cached result
        tried_operators = []   # Operators that have been tried and returned no move since the last solution change

        # 2. Construct initial solution
        # 2.1 Retry until a feasible solution is found or the attempt budget is exhausted
        current_solution = None
        max_tries = 25
        tries = 0
        while current_solution is None:
            current_solution = construct_initial_solution(
                data_instance, dm, cm, ccc, construction_heur_iter_cnt, rng
            )
            tries += 1
            if tries == max_tries and current_solution is None:
                print(f"Could not find a heuristic solution after {max_tries} tries of {construction_heur_iter_cnt} "
                      f"constructive heuristic runs. Instance might be infeasible.")
                return None, None, None, None

        # 2.2 Copy the initial solution as the starting best solution
        best_solution = current_solution.safe_copy(data_instance.cost_json, data_instance.facility_list,
                                                   data_instance.customer_dict, data_instance.covering_cost_json,
                                                   data_instance.distance_json, dm, cm, ccc)

        # 3. Initialize tabu list
        known_solutions = defaultdict(list)                    # solution_hash -> list of iteration indices at which it was seen
        known_solutions[current_solution.hash].append(0)
        tabu_list = [current_solution.hash]                    # Hashes of recently accepted solutions; new moves matching these are rejected

        # 4. Initialize incumbent cost and SA temperature
        heuristic_sol_cost = current_solution.cost            # Stored for final statistics reporting
        incumbent_solution_cost = current_solution.cost
        start_temperature = initial_temperature * heuristic_sol_cost   # Normalize by initial cost (Sacramento et al. 2019)
        curr_temperature = start_temperature
        t_start = time.process_time()

        # 5. Initialize VNS history and iteration counters
        vns_history = {
            "seed": rng.bit_generator.seed_seq.entropy,
            "constructive_sol": {"hash": current_solution.hash, "cost": heuristic_sol_cost},
            "moves": [],
        }
        iter_cnt = 1
        best_sol_found_at_iter = 0   # Iteration at which the current best solution was found

        # 6. Main VNS loop
        # 6.1 Initialize shaking and termination state
        no_iterations_without_new_best_sol = 0          # Stagnation counter used to trigger shaking
        shaking_neighborhood = 0                         # Current shaking intensity (0 = least disruptive)
        found_new_best_sol_since_last_shaking = False    # Resets shaking_neighborhood when True
        shake = False                                    # Triggers shaking at the start of the next iteration
        terminate = False

        while not terminate:
            print(f"Iteration {iter_cnt}: best objective {best_solution.cost}, "
                  f"current objective: {current_solution.cost}")

            # 6.2 Shaking step
            if shake:
                # 6.2.1 In replay mode: verify the next recorded move is a shaking step
                if replay:
                    assert (replay_moves[0]["iter"] == iter_cnt
                            and replay_moves[0]["operator"] == "shaking")
                    replay_shaking_delta = replay_moves[0]["obj_delta"]
                    replay_shaking_has_current_cost = "current_cost" in replay_moves[0]
                    replay_shaking_status = replay_moves[0]["operator_result"]
                    replay_moves.pop(0)

                # 6.2.2 Reset list of exhausted operators
                tried_operators = []

                # 6.2.3 Update shaking neighborhood level
                if found_new_best_sol_since_last_shaking:
                    # Reset to lowest intensity if a new best was found since last shaking
                    shaking_neighborhood = 0
                else:
                    # Increase intensity, wrapping back to 0 after the highest level
                    shaking_neighborhood = (shaking_neighborhood + 1) % len(constructive_shaking_probs)

                # 6.2.4 Execute shaking (perturb best solution and repair)
                previous_current_cost = current_solution.cost
                current_solution, shake_delta, shaking_status = shake_constructive_heur(data_instance, best_solution, dm, cm,
                                                                                        cc, cd, ff, ccc, node_cap, indices,
                                                                                        shaking_neighborhood, constructive_shaking_probs,
                                                                                        shaking_heur_iter_cnt, rng_shaking, print_info, debug)
                current_shake_delta = current_solution.cost - previous_current_cost

                # 6.2.5 Record shaking step in history
                vns_history["moves"].append({"iter": iter_cnt, "operator": "shaking","operator_result": shaking_status,
                                             "obj_delta": current_shake_delta, "current_cost": current_solution.cost})

                # 6.2.6 In replay mode: verify shaking delta matches the recorded value
                if replay:
                    # Older histories recorded the delta relative to the best solution: consider this here
                    # todo remove backwards compatibility after new runs are finalized
                    expected_delta = current_shake_delta if replay_shaking_has_current_cost else shake_delta
                    assert abs(replay_shaking_delta - expected_delta) < 1e-4 and shaking_status == replay_shaking_status

                # 6.2.7 Reset best-since-last-shaking flag and update incumbent
                found_new_best_sol_since_last_shaking = False
                incumbent_solution_cost = current_solution.cost
                print(f"Shaking in NH {shaking_neighborhood} done, parameters {constructive_shaking_probs[shaking_neighborhood]}."
                      f"Objective after shaking: {current_solution.cost} (equals current incumbent cost)")

            # 6.3 Operator selection (roulette-wheel over neighborhood operators)
            scores_neighborhood = {op: sc for op, sc in scores.items() if op in neighborhood_structure}
            operator_id = select_operator_ls(scores_neighborhood, rng)
            operator_exec_cnt[operator_id] += 1
            operator_exec_cnt_segment[operator_id] += 1
            print(f"Selected operator {operator_id}.")

            # 6.4 Operator execution
            if replay:
                # In replay mode: use the recorded temperature and retrieve expected outcome
                temperature = replay_moves[0]["temperature"]
                replay_delta = replay_moves[0]["obj_delta"]
                replay_sa_decision = replay_moves[0]["sa_accepted"]
                replay_sa_reason = replay_moves[0]["sa_reason"]
                assert replay_moves[0]["operator"] == operator_id
                replay_moves.pop(0)
            else:
                temperature = curr_temperature

            (status, best_result, best_customer_changes,
             best_delta, known_moves) = execute_operator(current_solution, operator_id, operator_set[operator_id],
                                                        lsopt_rule, data_instance, dm, cm, dc, node_cap, v_cap,
                                                        ff, cc, ccc, cd, fc, indices,
                                                        operator_models, operator_measures, max_moves_per_string,
                                                        apply_strategy, improve_delta, temperature,
                                                        compute_measures, print_info,
                                                        known_moves, current_solution.demand_per_depot,
                                                        rng_operators, debug)

            # 6.4.1 In replay mode: verify operator delta matches the recorded value
            if replay:
                assert ((replay_delta is None and best_delta is None)
                        or abs(replay_delta - best_delta) < 1e-3)

            # 6.5 Compute cost of the candidate new solution
            if best_delta is not None:
                new_solution_cost = current_solution.cost + best_delta
            else:
                # No feasible move found: candidate cost equals current cost
                new_solution_cost = current_solution.cost
                solution_accepted = False
                reason = status
                tried_operators.append(operator_id)

            # 6.6 Solution acceptance and scoring
            if best_delta is not None:
                # 6.6.1 Apply SA criterion, tabu check, and global-best check
                (solution_accepted, new_solution, solution_stats,
                 global_solutions_found_at, improved_solutions_found_at,
                 improvements_per_operator, reason,
                 tabu_list) = check_solution_acceptance(current_solution, new_solution_cost, best_solution,
                                                        temperature, solution_stats, global_solutions_found_at,
                                                        improved_solutions_found_at, improvements_per_operator,
                                                        operator_id, iter_cnt, best_result, best_customer_changes,
                                                        data_instance, tabu_list, tabu_list_size, rng, dm, cm, ccc)

                # 6.6.2 In replay mode: verify SA decision matches the recorded value
                if replay:
                    assert (replay_sa_decision == solution_accepted
                            and replay_sa_reason == reason)

                # 6.6.3 Track operators that returned tabu moves
                if reason == "tabu_rejected":
                    tried_operators.append(operator_id)

                # 6.6.4 Reset exhausted-operator list when a move is accepted
                if solution_accepted:
                    tried_operators = []

                # 6.6.5 Validate the accepted solution in debug mode
                if debug and new_solution is not None:
                    error_found, error_string = new_solution.validateCorrectness(
                        cc, cd, node_cap, v_cap, indices
                    )
                    if error_found:
                        raise Exception(
                            f"Solution failed correctness check:\n {error_string}."
                        )

            # 6.7 Log per-iteration outcome statistics
            iteration_stats[iter_cnt] = best_delta
            if status == "no_feas_move_found":
                operator_stats[operator_id]["infeasible_move"] += 1
            else:
                if best_delta < -1e-6:
                    operator_stats[operator_id]["improving_move"] += 1
                elif solution_accepted:
                    operator_stats[operator_id]["nonimproving_accepted"] += 1
                elif reason == "tabu_rejected":
                    operator_stats[operator_id]["tabu_rejected"] += 1
                else:
                    operator_stats[operator_id]["nonimproving_rejected"] += 1

            # 6.8 Track accepted solutions by hash to detect revisits
            if solution_accepted:
                known_solutions[new_solution.hash].append(iter_cnt)

            # 6.9 Update segment score for the selected operator
            scores_segment[operator_id] = update_score_ls(scores_segment[operator_id], new_solution_cost,
                                                          best_solution, current_solution, solution_accepted, score_increases)

            # 6.10 Flush segment scores to global scores every segment_length iterations
            if iter_cnt % segment_length == 0:
                for op in operator_set:
                    if operator_exec_cnt_segment[op] > 0:
                        # Operator was called at least once: update with exponential smoothing
                        scores[op] = (smoothing_rate * scores[op]
                                      + (1 - smoothing_rate)
                                      * scores_segment[op] / operator_exec_cnt_segment[op])
                    else:
                        # Operator was never called this segment: decay score only
                        scores[op] = smoothing_rate * scores[op]
                scores_segment = {o: 0 for o in operator_set}
                operator_exec_cnt_segment = {o: 0 for o in operator_set}
                print("Scores updated. New scores:")
                for op, sc in scores.items():
                    print(f"  {op}: {sc}")

            # 6.11 Update current and best solutions if move was accepted
            if solution_accepted:
                (current_solution, best_solution,
                 found_new_best_sol_since_last_shaking,
                 best_sol_found_at_iter) = update_solutions(
                    new_solution, best_solution, solution_accepted,
                    found_new_best_sol_since_last_shaking,
                    data_instance, iter_cnt, best_sol_found_at_iter,
                    dm, cm, ccc,
                )

            # 6.12 Append iteration record to VNS history
            vns_history["moves"].append({"iter": iter_cnt, "operator": operator_id, "operator_result": status,
                                         "obj_delta": best_delta, "temperature": curr_temperature,
                                         "sa_accepted": solution_accepted, "sa_reason": reason,
                                         "current_cost": current_solution.cost})

            # 6.13 Cool temperature based on elapsed CPU time
            t_curr = time.process_time() - t_start
            curr_temperature = update_temperature(start_temperature, t_curr, t_max)

            # 6.14 Check whether shaking should be triggered next iteration
            (shake, no_iterations_without_new_best_sol,
             incumbent_solution_cost) = check_shaking(new_solution_cost, incumbent_solution_cost,
                                                      no_iterations_without_new_best_sol, max_iterations_without_new_best_sol)

            # 6.15 Force shaking if all neighborhood operators are exhausted (tabu or infeasible)
            if len(tried_operators) == len(operator_set):
                shake = True
                print("All operators in current layer are either infeasible or returned "
                      "tabu moves. Forcing shaking step.")

            # 6.16 Check termination conditions
            if not replay and t_curr > t_max:
                terminate = True
            if replay and replay_moves == []:
                print(f"Terminating because all moves were replayed. Runtime: {t_curr}")
                terminate = True

            print("--------------------------------------------------")
            iter_cnt += 1

        # 7. Result reporting and history logging
        print_total_results(t_start, iteration_stats, best_solution, heuristic_sol_cost,
                            solution_stats, global_solutions_found_at, improved_solutions_found_at,
                            scores, operator_exec_cnt, operator_stats, improvements_per_operator)

        if log_results:
            vns_history["best_sol"] = {
                "cost": best_solution.cost,
                "found_at_iter": best_sol_found_at_iter,
            }
            with open(f"{target_path}/{covering}_run_{run_iter}-vns_history.json", "w") as f:
                json.dump(vns_history, f, default=handle_numpy_types)
            print(f"Move history and VNS history saved to {target_path}")

        return best_solution, best_solution.cost, vns_history, operator_stats

    except Exception as e:
        # On crash: persist whatever history was accumulated and log the error
        if log_results:
            with open(f"{target_path}/{covering}_run_{run_iter}-vns_history.json", "w") as f:
                json.dump(vns_history, f, default=handle_numpy_types)

        with open(f"{target_path}/error_log.txt", "a") as f:
            f.write("Instance {covering}, Seed {rng.bit_generator.seed_seq.entropy}, "
                    f"Time: {datetime.datetime.now().strftime('%d:%m:%Y %H:%M:%S')}\n")
            f.write("Error message: " + str(e) + "\n")
            f.write("Traceback:\n")
            f.write(traceback.format_exc())
            f.write("\n\n")

        return None, None, None, None


# ---------------------------------------------------------------------------
# Operator execution
# ---------------------------------------------------------------------------

def execute_operator(solution, operator_id, operator, lsopt_strategy,
                     data_instance, dm, cm, dc, node_cap, v_cap,
                     ff, cc, ccc, cd, fc, indices,
                     operator_models, operator_measures, max_moves_per_string,
                     apply_strategy, improve_delta, curr_temperature,
                     compute_measures, print_info,
                     known_moves, demand_per_depot, rng_operators, debug):
    """Prepare inputs, call one operator, apply its move, and return the result.

    Converts the current CoveringRoutePool solution into the flat RouteData representation expected by the operator layer,
    delegates to fctn avns.local_search.compute_operator.compute_one_operator, then applies the best move found back
    onto the route data. In debug mode, solution correctness is verified both before and after the operator call.

    Parameters
    ----------
    solution : CoveringRoutePool
        Current solution to improve.
    operator_id : str
        Name of the operator to execute; used for logging and cache keying.
    operator : callable
        The operator function.
    lsopt_strategy : LSOPT
        Acceptance strategy forwarded to the operator (BEST_ACCEPT or
        FIRST_ACCEPT).
    data_instance : InstanceData
        Problem data (distances, capacities, costs, coverings).
    dm : array-like or None
        Distance matrix. When None, cm is used for both cost and distance.
    cm : array-like
        Cost matrix.
    dc : array-like
        Depot opening costs.
    node_cap : array-like
        Per-depot capacity.
    v_cap : float
        Vehicle capacity.
    ff : set of int
        Fixed facilities that must remain open.
    cc : array-like
        Customer coverings.
    ccc : array-like
        Customer-to-facility assignment costs.
    cd : array-like
        Customer demands.
    fc : dict
        Facility-to-customer mapping.
    indices : dict
        Node-index sets: {"d": [...], "f": [...], "c": [...]}.
    operator_models : dict mapping str -> gurobipy.Model or None
        Persistent Gurobi models for MIP-based operators; updated in place.
    operator_measures : dict or None
        Per-operator performance accumulators; updated in place when
        compute_measures is True.
    max_moves_per_string : int
        Maximum accepted moves per facility in facilityStringReplacement.
    apply_strategy : APPLYOPT
        Controls whether the first improving route combination (FIRST_APPLY)
        or the best across all combinations (BEST_APPLY) is returned.
    improve_delta : float or None
        Acceptance threshold forwarded to the operator.
    curr_temperature : float
        Current SA temperature; forwarded to facilityStringReplacement.
    compute_measures : bool
        When True, accumulate runtime and improvement statistics.
    print_info : bool
        When True, print operator call details.
    known_moves : dict
        Move cache; updated in place throughout this call.
    demand_per_depot : dict mapping int -> float
        Current demand served by routes originating at each depot; used as a
        secondary cache key.
    rng_operators : numpy.random.Generator
        RNG forwarded to operators that require internal randomness.
    debug : bool
        When True, validate solution correctness before and after the move.

    Returns
    -------
    status : str
        "move_found" if the operator returned a move, otherwise
        "no_feas_move_found".
    best_result : list of (int, RouteData or None) or None
        Route changes from the best move; None if no move was found.
    best_customer_changes : list or None
        Customer-assignment changes for the best move (facilityStringReplacement
        only); None otherwise.
    best_delta : float or None
        Objective improvement of the best move; None if no move was found.
    known_moves : dict
        Updated move cache.
    """

    # 1. Recompute solution-specific assignments and demands
    fca, dfa, of, od, d = solution.compute_assignment_demand(data=data_instance)
    # Convert opened-facility dict to a set (keys with demand > 0)
    of = {i for i in indices["f"] if d[i] > 0}

    # 2. Convert the CoveringRoutePool to the flat RouteData format expected by operators
    cas = {i: solution.routes[i].coverings for i in solution.routes}
    route_datas = RouteData.from_routes_with_hashes([route.tour for route in solution.routes.values()],
                                                    [route.hash for route in solution.routes.values()],
                                                    dm, cm, d, cas, ccc)
    route_data_idxs = list(solution.routes.keys())

    # 3. Build customer-assignment array indexed by node
    ca = [None] * (data_instance.depot_number + 1) + [set() for _ in range(data_instance.facility_number + 1)]
    for f, custs in fca.items():
        ca[f] = custs.copy()

    # 4. Validate current solution in debug mode before calling the operator
    if debug:
        errors, out_log = print_correct_implicit_computation_check(route_datas, dm, cm, d, cd, ca, ccc, node_cap, v_cap,
                                                                    indices, fc, data_instance.p, data_instance.q,
                                                                    print_errors=True, print_errors_only=not print_info,)
        if sum(errors):
            raise Exception(f"Found errors in the current solution before operator call:\n{out_log}")

    # 5. Call the operator
    (best_result, best_delta, best_reduced_depots, best_demand_deltas,
     best_customer_changes, no_improving_lsop_found, op_improved,
     known_moves) = compute_one_operator( operator, operator_id, route_datas, route_data_idxs, dm, cm, data_instance.p,
                                          data_instance.q, d, dc, v_cap, node_cap, ff, cc, ccc, cd, fc, ca, indices, of,
                                          operator_models, operator_measures, rng_operators, lsopt_strategy, apply_strategy,
                                          print_info, compute_measures, max_moves_per_string, demand_per_depot, improve_delta,
                                          known_moves, curr_temperature,
    )

    # 6. Apply the move if one was found
    if best_delta is not None:
        if print_info:
            print("Apply:", [route_datas[ri].route for ri, new_rd in best_result], "->",
                ([new_rd.route if new_rd else None for ri, new_rd in best_result],
                 best_reduced_depots, best_delta), "\t[" + operator_id[3:-5] + "]")

        if compute_measures:
            operator_measures[operator_id][2] += 1    # Improvement count
            operator_measures[operator_id][3] += best_delta   # Accumulated delta

        # 6.1 Apply each route change returned by the operator
        for ri, new_rd in best_result:
            if new_rd is None:
                # None indicates the route was unchanged (e.g., depotIP no-op)
                continue
            route_datas[ri] = new_rd

        # 6.2 Validate the post-move solution in debug mode
        if debug:
            validate_solution_changes(
                route_datas, dm, cm, d, cd, ca, ccc, node_cap, v_cap,
                indices, fc, data_instance.p, data_instance.q,
                best_customer_changes, best_demand_deltas, operator_id,
            )

        status = "move_found"

    else:
        print("Operator returned no feasible move. No changes made.")
        status = "no_feas_move_found"

    return status, best_result, best_customer_changes, best_delta, known_moves


# ---------------------------------------------------------------------------
# Debug helper
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Operator selection and scoring
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# Multi-run orchestration
# ---------------------------------------------------------------------------

def call_adaptive_vns(run_idxs, covering, data_instance, operator_set, lsopt_rule,
                      construction_heur_iter_cnt, shaking_heur_iter_cnt,
                      initial_temperature, t_max,
                      apply_strategy, default_score, segment_length, smoothing_rate,
                      improve_delta, compute_measures, print_info, log_results,
                      neighborhood_structure, tabu_list_size,
                      max_iterations_without_new_best_sol,
                      verbose, score_increases,
                      constructive_shaking_probs, output_path, seeds, debug,
                      replay_vns_history_path, generate_plots, max_moves_per_string):
    """Execute the AVNS for multiple runs and aggregate results.

    Runs the AVNS once per entry in run_idxs, each with its own seeded
    RNG, and collects the best solution found across all runs.

    .. note::
        run_idxs contains the indices of runs that still *need* to be
        performed, which is not necessarily equal to the total number of runs
        for this instance. For example, if no_runs = 5 and
        run_idxs = [1, 4], the instance was already solved for runs 0, 2,
        and 3 in a previous session (e.g., the remaining two crashed and are
        being retried).

    Parameters
    ----------
    run_idxs : list of int
        Indices of runs to perform.
    covering : str
        Instance identifier used for file naming.
    data_instance : InstanceData
        Problem data.
    operator_set : dict mapping str -> callable
        Available operators. A copy is made if do_depot_ip_move must be
        removed for single-depot instances.
    lsopt_rule : LSOPT
        Acceptance strategy forwarded to fctn adaptive_vns.
    construction_heur_iter_cnt : int
        Construction heuristic attempt budget per call.
    shaking_heur_iter_cnt : int
        Shaking repair attempt budget per call.
    initial_temperature : float
        SA temperature fraction of the initial solution cost.
    t_max : float
        Maximum CPU runtime in seconds per run.
    apply_strategy : APPLYOPT
        FIRST_APPLY or BEST_APPLY.
    default_score : float
        Initial operator score.
    segment_length : int
        Iterations between score flushes.
    smoothing_rate : float
        Exponential smoothing weight for score updates.
    improve_delta : float or None
        Acceptance threshold forwarded to each operator.
    compute_measures : bool
        When True, collect per-operator runtime statistics.
    print_info : bool
        When True, print detailed operator information.
    log_results : bool
        When True, serialise VNS histories to JSON.
    neighborhood_structure : list of str
        Active operator names.
    tabu_list_size : int
        Maximum tabu list length.
    max_iterations_without_new_best_sol : int
        Stagnation threshold for shaking.
    verbose : bool
        When False, suppress all print output.
    score_increases : list of float
        Scoring deltas forwarded to fctn update_score_ls.
    constructive_shaking_probs : list of tuple of float
        Shaking parameters per neighborhood level.
    output_path : str
        Base directory for result output.
    seeds : list of int
        One seed per run; must have len(seeds) >= len(run_idxs).
    debug : bool
        When True, validate solution correctness after each move.
    replay_vns_history_path : str or None
        Directory containing prior VNS history JSON files for replay. None
        for a normal (non-replay) run.
    generate_plots : bool
        When True, generate solution progress plots after each run.
    max_moves_per_string : int
        Maximum moves per facility in facilityStringReplacement.

    Returns
    -------
    obj_vals : dict mapping int -> float
        Best objective value found in each run.
    best_global_solution : CoveringRoutePool or None
        Best solution found across all runs.
    all_solutions : dict mapping int -> CoveringRoutePool or None or str
        Best solution per run. None if no solution found; "crashed"
        if the run raised an exception.
    operator_call_cnt : dict mapping int -> int
        Total number of operator calls in each run.
    """

    # 1. Remove depotIP from the operator set for single-depot instances
    #    (copy first to avoid mutating the caller's dict, which would affect
    #    all subsequently solved instances)
    if data_instance.depot_number == 1 and "do_depot_ip_move" in operator_set:
        operator_set = dict(operator_set)
        del operator_set["do_depot_ip_move"]

    # 2. Initialize aggregated operator statistics
    aggr_operator_stats = {
        op: {"infeasible_move": 0, "improving_move": 0,
             "nonimproving_accepted": 0, "nonimproving_rejected": 0,
             "tabu_rejected": 0}
        for op in operator_set
    }

    # 3. Initialize result tracking variables
    best_global_obj = 1e20    # Sentinel value for the best objective found
    best_global_solution = None
    obj_vals = {}
    errors = []               # Error messages from crashed runs
    all_solutions = {}
    operator_call_cnt = {}

    # 4. Create output directories
    target_path = f"{output_path}/{covering}"
    plot_path = f"{output_path}/{covering}/AVNS Progress plots"
    os.makedirs(plot_path, exist_ok=True)

    # 5. Validate seed count
    if len(seeds) < len(run_idxs):
        raise Exception(f"Seed count ({len(seeds)}) is less than the number of runs ({len(run_idxs)})")

    # 6. Execute each run
    for i in run_idxs:
        # 6.1 Initialize per-run RNGs from the run's seed
        ss = random.SeedSequence(seeds[i])
        child_seeds = ss.spawn(2)
        rng_shaking = random.default_rng(child_seeds[1])    # RNG for the shaking step
        rng_operators = random.default_rng(child_seeds[1])  # RNG for operator-internal randomness
        rng = random.default_rng(child_seeds[0])            # RNG for SA acceptance and operator selection

        # 6.2 Load replay history if requested
        if replay_vns_history_path is not None:
            with open(f"{replay_vns_history_path}/{covering}_run_{i}-vns_history.json", "r") as f:
                replay_vns_history = json.load(f)
        else:
            replay_vns_history = None

        # 6.3 Run the AVNS
        try:
            (best_solution, best_solution_cost,
             vns_history, operator_stats) = adaptive_vns(covering, data_instance, operator_set, lsopt_rule,
                                                         construction_heur_iter_cnt, shaking_heur_iter_cnt,
                                                         initial_temperature, t_max, apply_strategy, default_score,
                                                         segment_length, smoothing_rate,  improve_delta, compute_measures,
                                                         print_info, log_results, neighborhood_structure, tabu_list_size,
                                                         max_iterations_without_new_best_sol, verbose, score_increases,
                                                         i, constructive_shaking_probs, target_path, max_moves_per_string,
                                                         rng, rng_operators, rng_shaking, debug, replay_vns_history)

            if best_solution is not None:
                # 6.4 Aggregate operator statistics across runs
                for op in aggr_operator_stats:
                    for k in aggr_operator_stats[op]:
                        aggr_operator_stats[op][k] += operator_stats[op][k]

                # 6.5 Count total operator calls in this run
                operator_call_cnt[i] = sum(int(operator_stats[op][c]) for op in operator_stats for c in operator_stats[op])
                obj_vals[i] = best_solution_cost
                all_solutions[i] = best_solution

                if best_solution_cost < best_global_obj:
                    best_global_obj = best_solution_cost
                    best_global_solution = best_solution

                if generate_plots and plot_path is not None:
                    generate_plot(covering, i, vns_history, plot_path)
            else:
                all_solutions[i] = None

        except Exception as e:
            print(f"Run {i} crashed")
            with open(f"{target_path}/error_log_call_adaptive_vns.txt", "a") as f:
                f.write(f"Instance {covering}, Seed {rng.bit_generator.seed_seq.entropy}, "
                        f"Time: {datetime.datetime.now().strftime('%d:%m:%Y %H:%M:%S')}\n")
                f.write("Error message: " + str(e) + "\n")
                f.write("Traceback:\n")
                f.write(traceback.format_exc())
                f.write("\n\n")
            all_solutions[i] = "crashed"

    # 7. Print aggregated results across all runs
    if verbose:
        obj_vals_list = list(obj_vals.values())
        print_aggregated_op_results(aggr_operator_stats, len(run_idxs))
        print(f"\n\nBest global solution cost: {best_global_obj}")
        print(f"Collected objective values (sorted): {sorted(obj_vals_list)}\n")
        print(
            f"Min: {min(obj_vals_list)}, max: {max(obj_vals_list)}, "
            f"mean: {mean(obj_vals_list)}, median: {median(obj_vals_list)}, "
            f"std: {std(obj_vals_list)}"
        )
        print(f"Error count: {len(errors)}")
        print(f"Unique errors: {set(errors)}\n")
        print(f"All errors: {errors}")

    if not verbose:
        enablePrint()

    return obj_vals, best_global_solution, all_solutions, operator_call_cnt
