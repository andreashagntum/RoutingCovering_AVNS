"""Auxiliary functions for AVNS: output formatting, statistics reporting, and configuration loading.

This module provides:
- Stdout redirection for suppressing debug output
- Detailed formatting and printing of search results and operator statistics
- AFG-specific solution visualization and information output
- Dynamic configuration loading from instance-specific parameter files
"""

import os
import sys
import numpy as np
import time
from avns.utils.plot_solutions import plot_afg_solutions
import importlib
from avns.utils.route_util import route_objf_only_routing


# ---------------------------------------------------------------------------
# Stdout redirection utilities
# ---------------------------------------------------------------------------

def blockPrint():
    """Suppress standard output to prevent verbose debug messages.

    Redirects sys.stdout to a null device. Use enablePrint() to restore.
        """
    # 1. Redirect stdout to /dev/null (or os.devnull for cross-platform support)
    sys.stdout = open(os.devnull, 'w')


def enablePrint():
    """Restore standard output after blockPrint().

    Restores sys.stdout to its original value.
    """
    # 1. Restore stdout to original stream
    sys.stdout = sys.__stdout__


# ---------------------------------------------------------------------------
# Table formatting helpers
# ---------------------------------------------------------------------------

def _compute_column_widths(operator_stats, stat_keys):
    """Compute column widths for formatted tabular output.

    Parameters
    ----------
    operator_stats : dict mapping str -> dict
        Maps operator name to dict of statistics.
    stat_keys : list of str
        Keys to extract from operator dicts (e.g., "infeasible_move").

    Returns
    -------
    tuple
        (operator_width, stat_widths_dict) where stat_widths_dict maps
        stat_key to required column width.
    """
    # 1. Compute operator name column width
    operator_width = max([len(op) for op in operator_stats])

    # 2. Compute stat column widths (match to stat values and headers)
    stat_widths = {}
    for key in stat_keys:
        header_len = len(key.replace('_', ' '))
        value_lens = [len(str(operator_stats[op][key])) for op in operator_stats]
        stat_widths[key] = max(value_lens + [header_len])

    return operator_width, stat_widths


def _format_operator_stats_row(operator_name, operator_stats, stat_keys, column_widths):
    """Format a single row of operator statistics for table output.

    Parameters
    ----------
    operator_name : str
        Name of operator.
    operator_stats : dict
        Statistics dict for this operator.
    stat_keys : list of str
        Statistics to include in row.
    column_widths : dict
        Maps stat_key to column width.

    Returns
    -------
    str
        Formatted row string.
    """
    # 1. Build row: operator name followed by stat values
    parts = [f"{operator_name:<{column_widths['operator_width']}}"]
    for key in stat_keys:
        width = column_widths[key]
        parts.append(f"{operator_stats[key]:>{width}}")

    # 2. Join with separator
    return " || ".join(parts)


def _print_operator_stats_table(operator_stats, operator_exec_cnt, show_ratios=False):
    """Print a formatted table of operator statistics.

    Parameters
    ----------
    operator_stats : dict mapping str -> dict
        Maps operator name -> {"infeasible_move": ..., "improving_move": ..., ...}.
    operator_exec_cnt : dict mapping str -> int
        Maps operator name -> execution count.
    show_ratios : bool, optional
        When True, append percentages to each statistic (default: False).
    """
    # 1. Define statistics to display
    stat_keys = ["infeasible_move", "improving_move", "nonimproving_accepted",
                "nonimproving_rejected", "tabu_rejected"]

    # 2. Compute column widths
    operator_width = max([len(op) for op in operator_stats])
    stat_widths = {}
    for key in stat_keys:
        header_name = key.replace('_', ' ')
        header_len = len(header_name)
        if show_ratios:
            # Account for " (XX.XX%)" suffix when showing ratios
            value_lens = [len(f"{operator_stats[op][key]} (100.00%)") for op in operator_stats]
        else:
            value_lens = [len(str(operator_stats[op][key])) for op in operator_stats]
        stat_widths[key] = max(value_lens + [header_len])

    # 3. Print header row
    header_parts = [f"{'Operator':<{operator_width}}"]
    for key in stat_keys:
        header_parts.append(f"{key.replace('_', ' '):<{stat_widths[key]}}")
    print(" || ".join(header_parts))

    # 4. Print data rows
    for op in operator_stats:
        row_parts = [f"{op:<{operator_width}}"]
        for key in stat_keys:
            value = operator_stats[op][key]
            if show_ratios and operator_exec_cnt[op] > 0:
                ratio = round(value / operator_exec_cnt[op] * 100, 2)
                formatted_value = f"{value} ({ratio:.2f}%)"
            else:
                formatted_value = str(value)
            row_parts.append(f"{formatted_value:>{stat_widths[key]}}")
        print(" || ".join(row_parts))


# ---------------------------------------------------------------------------
# Single-run result reporting
# ---------------------------------------------------------------------------

def print_aggregated_op_results(operator_stats, no_runs):
    """Print aggregated operator statistics across multiple runs.

    Displays move outcomes (infeasible, improving, non-improving, tabu rejection)
    for each operator, along with average execution counts per run.

    Parameters
    ----------
    operator_stats : dict mapping str -> dict
        Maps operator name -> {"infeasible_move": ..., "improving_move": ..., ...}.
    no_runs : int
        Number of runs aggregated into these statistics (for averaging).
    """
    # 1. Print header and statistics table
    print("AGGREGATED RESULTS — (In)feasible and (non)improving moves per operator:")
    _print_operator_stats_table(operator_stats, {op: 1 for op in operator_stats}, show_ratios=False)

    # 2. Compute and print aggregate metrics
    # 2.1 Sum all statistics across all operators and all keys
    total_calls = 0
    for op in operator_stats:
        for stat_key in operator_stats[op]:
            total_calls += int(operator_stats[op][stat_key])

    avg_calls_per_run = int(total_calls / no_runs) if no_runs > 0 else 0
    print(f"Average no. of operator calls per run: {avg_calls_per_run}")

def _compute_improvement_iteration_stats(iteration_stats):
    """Analyze iteration outcome distribution and improvement history.

    Classifies iterations as infeasible, improving, or non-improving;
    identifies the last iteration with improvement.

    Parameters
    ----------
    iteration_stats : dict mapping int -> float or None
        Maps iteration_number -> cost_delta. None indicates infeasible move;
        negative values are improvements.

    Returns
    -------
    tuple
        (last_improvement_iter, improving_count, infeasible_count, nonimproving_count,
         infeasible_after_last, nonimproving_after_last) where:
        - last_improvement_iter (int): Latest iteration with improvement found
        - *_count (int): Counts of each move type
        - *_after_last (int): Counts after the last improvement
    """
    # 1. Find the last improving move (cost_delta < -1e-6 means improvement)
    improving_iterations = [k for (k, v) in iteration_stats.items()
                           if v is not None and v < -1e-6]
    if not improving_iterations:
        # No improving moves found - use iteration 0 as baseline
        last_improvement_iter = 0
    else:
        last_improvement_iter = max(improving_iterations)

    # 2. Classify all iterations
    infeasible_count = 0
    improving_count = 0
    nonimproving_count = 0
    infeasible_after_last = 0
    nonimproving_after_last = 0

    for (k, v) in iteration_stats.items():
        if v is None:
            # 2.1 Infeasible move
            infeasible_count += 1
            if k > last_improvement_iter:
                infeasible_after_last += 1
        elif v < -1e-6:
            # 2.2 Improving move (cost delta is negative)
            improving_count += 1
        else:
            # 2.3 Non-improving move (accepted or rejected)
            nonimproving_count += 1
            if k > last_improvement_iter:
                nonimproving_after_last += 1

    return (last_improvement_iter, improving_count, infeasible_count, nonimproving_count,
            infeasible_after_last, nonimproving_after_last)


def print_total_results(t_start, iteration_stats, best_solution, heuristic_sol_cost,
                       solution_stats, global_solutions_found_at,
                       improved_solutions_found_at, scores, operator_exec_cnt,
                       operator_stats, improvements_per_operator):
    """Print comprehensive search results for a single run.

    Reports:
    - Best solution cost, runtime, improvement over initial solution
    - Solution acceptance statistics (SA-accepted, tabu-rejected, etc.)
    - Move outcome distribution (improving, non-improving, infeasible)
    - Per-operator performance metrics and improvement contributions
    - Iterations where improvements were found

    Parameters
    ----------
    t_start : float
        Start time (seconds); used with time.process_time() to compute runtime.
    iteration_stats : dict mapping int -> float or None
        Maps iteration_number -> cost_delta (None if infeasible).
    best_solution : CoveringRoutePool
        Best solution found during the run.
    heuristic_sol_cost : float or list of float
        Cost of initial solution (list if multiple restarts).
    solution_stats : dict mapping str -> int
        Counts of solution acceptance outcomes (from simulated_annealing module).
    global_solutions_found_at : list of int
        Iteration numbers where new global best solutions were found.
    improved_solutions_found_at : list of int
        Iteration numbers where any improving move was found.
    scores : dict mapping str -> float
        Cumulative selection scores per operator (for adaptive selection).
    operator_exec_cnt : dict mapping str -> int
        Number of times each operator was called.
    operator_stats : dict mapping str -> dict
        Move outcome statistics per operator.
    improvements_per_operator : dict mapping str -> dict
        Local and global improvement counts per operator.
    """
    # 1. Print section 1: General search results
    runtime = time.process_time() - t_start
    print(f"Done. Runtime: {runtime:.2f} seconds")
    print("=" * 100)
    print("SECTION 1: GENERAL SEARCH RESULTS")
    print("=" * 100)

    # 1.1 Print best solution and iteration count
    print(f"Best solution cost found: {best_solution.cost}")
    print(f"No. of iterations: {len(iteration_stats)}")

    # 1.2 Print initial solution cost and improvement delta
    if isinstance(heuristic_sol_cost, list):
        initial_cost = min(heuristic_sol_cost)
        print(f"Initial solution costs: {heuristic_sol_cost}")
        print(f"Improvement delta: {best_solution.cost - initial_cost}")
    else:
        print(f"Initial solution cost: {heuristic_sol_cost}")
        print(f"Improvement delta: {best_solution.cost - heuristic_sol_cost}")

    print("-" * 100)

    # 1.3 Print solution acceptance statistics
    print("Solution acceptance statistics:")
    width = max(len(s) for s in solution_stats)
    for s in solution_stats:
        print(f"  {s:<{width}}: {solution_stats[s]:>6}  occurrences")

    print("-" * 100)

    # 1.4 Print move outcome distribution
    print("Move outcome distribution:")
    (last_improvement_iter, improving_count, infeasible_count, nonimproving_count,
     infeasible_after_last, nonimproving_after_last) = _compute_improvement_iteration_stats(
        iteration_stats)

    print(f"  Total operator calls: {len(iteration_stats):>6}")
    print(f"    - Infeasible moves: {infeasible_count:>6}")
    print(f"    - Improving moves: {improving_count:>6}")
    print(f"    - Non-improving moves: {nonimproving_count:>6}")
    print(f"  Last improving move found at iteration: {last_improvement_iter}")
    print(f"  Iterations since last improvement: {len(iteration_stats) - last_improvement_iter}")
    print(f"    - Infeasible: {infeasible_after_last}")
    print(f"    - Non-improving: {nonimproving_after_last}")
    print(f"  New global best solutions found: {len(global_solutions_found_at)} at iterations {global_solutions_found_at}")
    print(f"  Locally improving solutions found: {len(improved_solutions_found_at)}")

    print("=" * 100)
    print("SECTION 2: OPERATOR PERFORMANCE ANALYSIS")
    print("=" * 100)

    # 2.1 Print operator selection scores
    print("2.1 Operator selection scores (absolute and normalized):")
    operator_width = max([len(op) for op in scores] + [len("Operator")])
    score_width = max([len(str(scores[op])) for op in scores] + [len("Score")])
    norm_width = max([len(f"{100 * scores[op] / sum(scores.values()) if sum(scores.values()) > 0 else 0:.2f}")
                     for op in scores] + [len("Norm. %")])
    exec_cnt_width = max([len(str(operator_exec_cnt[op])) for op in scores] + [len("Exec. Cnt")])

    print(f"  {'Operator':<{operator_width}} | {'Score':>{score_width}} | "
          f"{'Norm. %':>{norm_width}} | {'Exec. Cnt':>{exec_cnt_width}}")
    print("  " + "-" * (operator_width + score_width + norm_width + exec_cnt_width + 9))

    total_score = sum(scores.values())
    for op in scores:
        norm_score = 100 * scores[op] / total_score if total_score > 0 else 0
        print(f"  {op:<{operator_width}} | {scores[op]:>{score_width}} | "
              f"{norm_score:>{norm_width}.2f} | {operator_exec_cnt[op]:>{exec_cnt_width}}")

    print("-" * 100)

    # 2.2 Print improvement contributions per operator
    print("2.2 Local and global improvements per operator:")
    operator_width = max([len(op) for op in improvements_per_operator] + [len("Operator")])
    local_width = max([len(str(improvements_per_operator[op]['local']))
                      for op in improvements_per_operator] + [len("Local")])
    global_width = max([len(str(improvements_per_operator[op]['global']))
                       for op in improvements_per_operator] + [len("Global")])

    print(f"  {'Operator':<{operator_width}} | {'Local':>{local_width}} | {'Global':>{global_width}}")
    print("  " + "-" * (operator_width + local_width + global_width + 7))

    for op in improvements_per_operator:
        print(f"  {op:<{operator_width}} | {improvements_per_operator[op]['local']:>{local_width}} | "
              f"{improvements_per_operator[op]['global']:>{global_width}}")

    print("-" * 100)

    # 2.3 Print move outcome statistics per operator
    print("2.3 Move outcomes per operator:")
    _print_operator_stats_table(operator_stats, operator_exec_cnt, show_ratios=True)

# ---------------------------------------------------------------------------
# Solution manipulation(update)
# ---------------------------------------------------------------------------

def update_solutions(new_solution, best_solution, solution_accepted,
                     found_new_best_sol_since_last_shaking,
                     data_instance, iter_cnt, best_sol_found_at_iter,
                     dm, cm, ccc):
    """Update the current and best solutions after an accepted move.

    Parameters
    ----------
    new_solution : CoveringRoutePool
        Solution returned by the operator and accepted by the SA criterion.
    best_solution : CoveringRoutePool
        Global best solution found so far.
    solution_accepted : bool
        Must be True; raises if False (guard against incorrect call sites).
    found_new_best_sol_since_last_shaking : bool
        Whether a new global best has been found since the last shaking step.
    data_instance : InstanceData
        Problem data; used to create a safe copy of a new best solution.
    iter_cnt : int
        Current iteration number.
    best_sol_found_at_iter : int
        Iteration at which the current best solution was found.
    dm : array-like or None
        Distance matrix. When None, cm is used for both cost and distance.
    cm : array-like
        Cost matrix.
    ccc : array-like
        Customer-to-facility assignment costs.

    Returns
    -------
    current_solution : CoveringRoutePool
        Updated current solution (equals new_solution).
    best_solution : CoveringRoutePool
        Updated global best solution (unchanged if new_solution is not
        strictly better).
    found_new_best_sol_since_last_shaking : bool
        Updated flag; True if the best solution changed in this call.
    best_sol_found_at_iter : int
        Updated iteration index of the best solution.
    """

    if not solution_accepted:
        raise Exception("update_solutions called with a rejected solution")

    # 1. Accepted move: new_solution becomes the current solution
    current_solution = new_solution

    # 2. Update global best if new_solution strictly improves on it
    best_sol_changed = False
    if new_solution.cost < best_solution.cost:
        best_solution = new_solution.safe_copy(
            data_instance.cost_json, data_instance.facility_list,
            data_instance.customer_dict, data_instance.covering_cost_json,
            data_instance.distance_json, dm, cm, ccc,
        )
        best_sol_changed = True
        best_sol_found_at_iter = iter_cnt

    return (current_solution, best_solution,
            found_new_best_sol_since_last_shaking or best_sol_changed,
            best_sol_found_at_iter)


# ---------------------------------------------------------------------------
# AFG-specific solution analysis and visualization
# ---------------------------------------------------------------------------

def _compute_route_statistics(best_solution, cm):
    """Extract key statistics from the best solution.

    Parameters
    ----------
    best_solution : CoveringRoutePool
        The best solution found.
    cm : 2D array-like
        Cost matrix for computing routing costs.

    Returns
    -------
    dict
        Statistics dict with keys: "routing_cost", "no_routes", "max_distance",
        "max_facilities", "route_length_distribution".
    """
    # 1. Compute best routing cost
    best_routing_cost = sum([route_objf_only_routing(route.tour, cm)
                            for route in best_solution.routes.values()])

    # 2. Count non-empty routes
    non_empty_routes = [r for r in best_solution.routes.values() if len(r.tour) > 2]
    no_routes = len(non_empty_routes)

    # 3. Compute max distance and facility count
    max_distance = max([r.distance for r in non_empty_routes]) if non_empty_routes else 0
    max_facilities = max([len(r.tour) - 2 for r in non_empty_routes]) if non_empty_routes else 0

    # 4. Create route length distribution
    route_facil_cnts = {}
    for r in non_empty_routes:
        facil_count = len(r.tour) - 2
        route_facil_cnts[facil_count] = route_facil_cnts.get(facil_count, 0) + 1
    route_facil_cnts = dict(sorted(route_facil_cnts.items()))

    return {
        "routing_cost": best_routing_cost,
        "no_routes": no_routes,
        "max_distance": max_distance,
        "max_facilities": max_facilities,
        "route_length_distribution": route_facil_cnts
    }


def afg_print_info_and_create_plot(inst_name, data_instance, best_global_solution,
                                   all_solutions, inst_path, output_path, cm):
    """Print AFG instance solution analysis and create visualization plots.

    AFG (Appliance Facility Geographic) instances include geospatial data that can
    be visualized. This function computes solution statistics specific to AFG
    instances and generates folium-based maps showing solution routes.

    Parameters
    ----------
    inst_name : str
        Instance name (used for output directory).
    data_instance : instance data object
        Must expose facility_dict with "ClearName" field (AFG-specific).
    best_global_solution : CoveringRoutePool
        Best solution found.
    all_solutions : list of CoveringRoutePool
        All solutions generated during the run (for visualization).
    inst_path : str
        Path to instance data directory.
    output_path : str
        Root output directory; AFG plots saved to {output_path}/{inst_name}.
    cm : 2D array-like
        Cost matrix for computing routing costs.
    """
    # 1. Create output directory for AFG visualizations
    afg_plot_output_path = os.path.join(output_path, inst_name)
    os.makedirs(afg_plot_output_path, exist_ok=True)

    # 2. Compute and print solution statistics
    stats = _compute_route_statistics(best_global_solution, cm)

    print("AFG Solution Analysis:")
    print(f"  Routing cost: {stats['routing_cost']:.2f}")
    print(f"  No. of non-empty routes: {stats['no_routes']}")
    print(f"  Max route distance (q): {stats['max_distance']:.2f}")
    print(f"  Max route facility count (p): {stats['max_facilities']}")
    print(f"  Route length distribution: {stats['route_length_distribution']}")

    # 3. Create and save folium visualization plots
    plot_afg_solutions(all_solutions, inst_path, afg_plot_output_path, inst_name)


# ---------------------------------------------------------------------------
# JSON serialization support
# ---------------------------------------------------------------------------

def handle_numpy_types(obj):
    """Convert NumPy scalar types to Python native types for JSON serialization.

    Parameters
    ----------
    obj : numpy scalar
        NumPy integer scalar (np.int64 or np.int32).

    Returns
    -------
    int
        Python native integer.

    Raises
    ------
    TypeError
        If obj is not a recognized NumPy scalar type.
    """
    # 1. Convert NumPy int types to Python int
    if isinstance(obj, (np.int64, np.int32)):
        return int(obj)

    # 2. Raise error for unsupported types
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------

def unpack_from_config_file(instance_type):
    """Load AVNS hyperparameters from instance-specific configuration module.

    Configuration files are located in experiments.parameter_configs and are
    named according to the instance type (e.g., AFG_config_avns.py).

    Parameters
    ----------
    instance_type : str
        Instance type name (e.g., "AFG", "m_CTP", "m_CTP_p").
        Spaces and hyphens are converted to underscores for module name construction.

    Returns
    -------
    tuple describing the AVNS configuration

    Raises
    ------
    Exception
        If configuration file cannot be found for the specified instance_type.
    """
    # 1. Preprocess instance name: strip any trailing version/variant info and normalize
    if " " in instance_type:
        # Remove the last space-separated token (e.g., "AFG 100" -> "AFG")
        instance_type = " ".join(instance_type.split(" ")[:-1])

    # 2. Construct configuration module name
    config_module_name = f"experiments.parameter_configs.{instance_type.replace('-', '_').replace(' ', '_')}_config_avns"

    # 3. Dynamically load the configuration module
    try:
        config_avns = importlib.import_module(config_module_name)
    except ModuleNotFoundError:
        raise Exception(
            f"Configuration file for instance type '{instance_type}' not found. "
            f"Expected module: {config_module_name}"
        )

    # 4. Extract all hyperparameters from the loaded module
    # 4.1 Search parameters
    no_runs = config_avns.no_runs
    print_info = config_avns.print_info
    compute_measures = config_avns.compute_measures
    improve_delta = config_avns.improve_delta
    t_max = config_avns.t_max
    construction_heur_iter_cnt = config_avns.construction_heur_iter_cnt
    shaking_heur_iter_cnt = config_avns.shaking_heur_iter_cnt

    # 4.2 Adaptive VNS hyperparameters
    default_score = config_avns.default_score
    segment_length = config_avns.segment_length
    initial_temperature = config_avns.initial_temperature
    max_iterations_without_new_best_sol = config_avns.max_iterations_without_new_best_sol
    score_increases = config_avns.score_increases
    smoothing_rate = config_avns.smoothing_rate
    tabu_list_size = config_avns.tabu_list_size
    max_moves_per_string = config_avns.max_moves_per_string

    # 4.3 Shaking configuration
    constructive_shaking_probs = config_avns.constructive_shaking_probs

    # 5. Return as flat tuple (for backward compatibility with existing code)
    return (print_info, compute_measures, improve_delta, t_max, construction_heur_iter_cnt,
            shaking_heur_iter_cnt, default_score, segment_length,
            initial_temperature, max_iterations_without_new_best_sol, score_increases,
            smoothing_rate, tabu_list_size, constructive_shaking_probs,
            max_moves_per_string, no_runs)