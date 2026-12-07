"""Entry point for running the AVNS on a single instance.

All user-facing parameters are defined as named variables in the 'main()'
function below. To run the algorithm, set the desired values and execute::

    python experiments/run.py

Parameter groups
----------------
Algorithm behaviour
    'operator_set', 'neighborhood_structure', 'apply_strategy',
    'lsopt_rule' — control which operators are available and how they search.

Reproducibility
    'seeds' — one seed per run; the same seed list always produces the same
    sequence of operator decisions, SA acceptances, and shaking steps.

Output
    'verbose', 'debug', 'log_results', 'generate_plots' — control how
    much information is printed and persisted.

Instance
    'instance_type', 'inst_name', 'instance_path', 'output_path' —
    identify which instance to solve and where to write results.

Replay
    'read_move_history', 'replay_vns_history_path' — when 'read_move_history'
    is True, the algorithm replays a prior run for determinism verification
    instead of performing a fresh solve.

Algorithm hyperparameters ('t_max', 'segment_length', etc.) are read
automatically from the YAML config file via :func:`avns.utils.auxiliary.unpack_from_config_file`
and do not need to be set here.
"""

from avns.adaptive_vns import call_adaptive_vns
from avns.data_structures.data_classes import DataIntegration, InstanceData
from avns.local_search.customer_operators import (do_facility_string_replacement1_move,
                                                  do_facility_string_replacement3_move,
                                                  do_facility_string_replacement5_move)
from avns.local_search.decorators import APPLYOPT, LSOPT
from avns.local_search.depot_route_operators import do_depot_ip_move
from avns.local_search.inter_route_operators import do_1point_move, do_2optstar_move, do_2point_move, do_cross_string_move
from avns.local_search.intra_route_operators import do_2opt_move, do_exchange_move, do_relocate_move
from avns.utils.auxiliary import afg_print_info_and_create_plot, unpack_from_config_file
import os

def main():
    """Define all run parameters and execute the AVNS.

    Edit the variables in the sections below, then run this script. No
    command-line arguments are needed.
    """

    # -------------------------------------------------------------------------
    # 1. Operator configuration
    # -------------------------------------------------------------------------

    # 1.1 operator_set: maps operator names to their functions.
    # All operators listed here are available for selection during the run.
    # Remove any operator you want to exclude from the search.
    operator_set = {
        "do_2opt_move":                    do_2opt_move,
        "do_exchange_move":                do_exchange_move,
        "do_relocate_move":                do_relocate_move,
        "do_1point_move":                  do_1point_move,
        "do_2point_move":                  do_2point_move,
        "do_2optstar_move":                do_2optstar_move,
        "do_cross_string_move":            do_cross_string_move,
        "do_depot_ip_move":                do_depot_ip_move,
        "do_facility_string_replacement5_move": do_facility_string_replacement5_move,
        "do_facility_string_replacement3_move": do_facility_string_replacement3_move,
        "do_facility_string_replacement1_move": do_facility_string_replacement1_move,
    }

    # 1.2 neighborhood_structure: subset of operator_set keys that are eligible
    # for selection during the VNS. Must be a subset of operator_set.keys().
    # Order does not affect selection probability (roulette-wheel selection
    # is used), but determines which operators are included in the active
    # neighborhood.
    neighborhood_structure = [
        "do_2opt_move",
        "do_exchange_move",
        "do_relocate_move",
        "do_2optstar_move",
        "do_1point_move",
        "do_cross_string_move",
        "do_2point_move",
        "do_depot_ip_move",
        "do_facility_string_replacement5_move",
        "do_facility_string_replacement3_move",
        "do_facility_string_replacement1_move",
    ]

    # 1.3 apply_strategy: whether to apply the first improving route combination
    # found by an operator (FIRST_APPLY) or to evaluate all combinations and
    # apply the best one (BEST_APPLY).
    apply_strategy = APPLYOPT.BEST_APPLY

    # 1.4 lsopt_rule: whether each operator should return as soon as it finds
    # the first improving move (FIRST_ACCEPT) or search exhaustively and
    # return the best move it finds (BEST_ACCEPT).
    lsopt_rule = LSOPT.BEST_ACCEPT

    # -------------------------------------------------------------------------
    # 2. Reproducibility
    # -------------------------------------------------------------------------

    # 2.1 seeds: one integer seed per AVNS run. The number of seeds must
    # match the number of runs specified in the config file (see Step 7.).
    # Passing more than 'no_runs' will simply ignore all subsequent unused seeds
    # Passing less than 'no_runs' seeds will crash call_adaptive_vns()
    seeds = [42, 538, 2951, 29582, 21]

    # -------------------------------------------------------------------------
    # 3. Output control
    # -------------------------------------------------------------------------

    # 3.1 verbose: when True, all iteration-level output is printed to the
    # console. When False, only the final summary is shown.
    verbose = True

    # 3.2 debug: when True, solution correctness is validated after every
    # operator move. Noticeably slows down the algorithm; use only
    # during development or when investigating unexpected behavior.
    debug = False

    # 3.3 log_results: when True, a JSON history file is written after each run
    # recording all operator moves, SA decisions, shaking steps, and the
    # constructive solution. The file can later be passed to replay_vns_history
    # to reproduce the run deterministically.
    log_results = True

    # 3.4 generate_plots: when True, a progress plot visualising the objective
    # value and SA acceptance decisions across iterations is saved after each
    # run. Can produce files of several MB for long runs.
    generate_plots = True

    # -------------------------------------------------------------------------
    # 4. Instance specification
    # -------------------------------------------------------------------------

    # 4.1 instance_type: selects the benchmark set and determines which config
    # file is read by unpack_from_config_file. Choose from:
    #   "AFG"
    #   "m-CTP (Pham)"
    #   "m-CTP-p (Glize)"
    #   "mandatory m-CTP-p (Oliveira)"
    #   "non-mandatory m-CTP-p (Oliveira)"
    #   "VRDAP (Ghoniem)"
    instance_type = "VRDAP (Ghoniem)"

    # 4.2 inst_name: name of the specific instance file to solve (without
    # extension). Must match a file present under instance_path/instance_type/.
    inst_name = "s10k20m1-alpha0.25"

    # 4.3 instance_path: base directory under which all instance sets are stored.
    # The full instance path is constructed as:
    #   instance_path / instance_type / inst_name          (non-AFG)
    #   instance_path / instance_type / Instances / inst_name  (AFG)
    instance_path = f"{os.getcwd()}/RoutingCovering_Instances"

    # 4.4 output_path: base directory for result files. A subdirectory named
    # after inst_name is created automatically by call_adaptive_vns.
    output_path = f"{os.getcwd()}/Output/{instance_type}"

    # -------------------------------------------------------------------------
    # 5. Replay configuration
    # -------------------------------------------------------------------------

    # 5.1 read_move_history: when True, a prior VNS history JSON is loaded from
    # replay_vns_history_path and the algorithm replays it move-by-move,
    # asserting that all outcomes match. Useful for verifying determinism
    # after refactoring. Requires log_results to have been True in the
    # original run.
    read_move_history = False

    # 5.2 replay_vns_history_path: path to the directory containing the history
    # JSON files (one per run, named <inst_name>_run_<i>-vns_history.json).
    # Ignored when read_move_history is False.
    replay_vns_history_path = None
    if read_move_history:
        replay_vns_history_path = f"{os.getcwd()}/Output/{instance_type}/{inst_name}"

    # -------------------------------------------------------------------------
    # Below this line, no parameters need to be specified explicitly anymore
    # -------------------------------------------------------------------------





    # -------------------------------------------------------------------------
    # 6. Load instance data
    # -------------------------------------------------------------------------

    # 6.1 Construct the full path to the instance files
    if instance_type == "AFG":
        # AFG instances use a nested Instances/ subdirectory
        inst_path = f"{instance_path}/{instance_type}/Instances/{inst_name}"
    else:
        inst_path = f"{instance_path}/{instance_type}/{inst_name}"

    # 6.2 Parse instance data into the InstanceData format expected by the AVNS
    data_obj = DataIntegration(inst_name, inst_path, is_mctp_p="m-CTP-p" in instance_type)
    data_instance = InstanceData(*data_obj.integrate())

    # -------------------------------------------------------------------------
    # 7. Unpack algorithm hyperparameters from the instance-type config file
    # -------------------------------------------------------------------------

    # All tuning parameters (t_max, segment_length, smoothing_rate, etc.) are
    # stored in experiments/parameter_config/{inst_name}_config.py and accessed via unpack_from_config_file. They
    # are instance-type-specific and should not be edited here; modify the YAML
    # config file instead.
    (print_info, compute_measures, improve_delta, t_max,
     construction_heur_iter_cnt, shaking_heur_iter_cnt,
     default_score, segment_length, initial_temperature,
     max_iterations_without_new_best_sol, score_increases,
     smoothing_rate, tabu_list_size, constructive_shaking_probs,
     max_moves_per_string, no_runs) = unpack_from_config_file(instance_type)

    # -------------------------------------------------------------------------
    # 8. Run the AVNS
    # -------------------------------------------------------------------------

    # 8.1 run_idxs: indices of the runs to perform. Normally this is simply
    # [0, 1, ..., no_runs - 1]. Pass a subset (e.g., [1, 4]) to re-run
    # only specific seeds, for example when earlier runs crashed.
    run_idxs = list(range(no_runs))

    obj_vals, best_global_solution, all_solutions, _ = call_adaptive_vns(
        run_idxs=run_idxs,
        covering=inst_name,
        data_instance=data_instance,
        operator_set=operator_set,
        lsopt_rule=lsopt_rule,
        construction_heur_iter_cnt=construction_heur_iter_cnt,
        shaking_heur_iter_cnt=shaking_heur_iter_cnt,
        initial_temperature=initial_temperature,
        t_max=t_max,
        apply_strategy=apply_strategy,
        default_score=default_score,
        segment_length=segment_length,
        smoothing_rate=smoothing_rate,
        improve_delta=improve_delta,
        compute_measures=compute_measures,
        print_info=print_info,
        log_results=log_results,
        neighborhood_structure=neighborhood_structure,
        tabu_list_size=tabu_list_size,
        max_iterations_without_new_best_sol=max_iterations_without_new_best_sol,
        verbose=verbose,
        score_increases=score_increases,
        constructive_shaking_probs=constructive_shaking_probs,
        output_path=output_path,
        seeds=seeds,
        debug=debug,
        replay_vns_history_path=replay_vns_history_path,
        generate_plots=generate_plots,
        max_moves_per_string=max_moves_per_string,
    )

    # -------------------------------------------------------------------------
    # 9. Print result summary
    # -------------------------------------------------------------------------

    print("\n" + "-" * 80)
    print(f"Instance: {inst_name}  |  Type: {instance_type}")
    print(f"Best solution cost across all runs: {best_global_solution.cost}")

    # 9.1 Print per-run objective values
    print(f"Objective values per run: {obj_vals}")


    # -------------------------------------------------------------------------
    # 10. AFG-specific post-processing
    # -------------------------------------------------------------------------

    # 10.1 For AFG instances: print additional KPIs and generate a Folium map
    if instance_type == "AFG":
        # cm is needed for the plot; retrieve it from the instance data
        _, cm, *_ = data_instance.compute_distance_matrix_capacity_list()
        afg_print_info_and_create_plot(inst_name, data_instance, best_global_solution,all_solutions, inst_path,
                                       output_path, cm)


if __name__ == "__main__":
    main()