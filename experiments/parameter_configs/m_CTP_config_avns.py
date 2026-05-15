shaking_heur_iter_cnt = 20  # no. of times shaking should be attempted (per shaking call)
'''Configuration file for all AVNS hypeparameters.
'''
############### global variables that are not tuned by hyperparameter study################
print_info = False
compute_measures = True
no_runs = 5
improve_delta = 10**10 # acceptance criteria during LS operator execution. We want to also keep non-improving moves -> set to large positive
t_max = 180 # maximum runtime of heuristic (in seconds)
construction_heur_iter_cnt = 200  # no. of times constructive heuristic should be called
default_score = 10 # default score every operator starts with. higher default score -> more exploration.
########################################################################################################


##########################all variables derived by hyperparameter study##########################################
segment_length = 500 # no. of iterations after which scores are updated
initial_temperature = 0.6754710520497  # temperature \mu of simulated annealing procedure, will be multiplied with the objective value of the initial solution
max_iterations_without_new_best_sol = 2500  # no. of iterations without new best solution in neighborhood until neighborhood increase if forced
score_increases = [25, 1, 5, 0]   # score updates for [global_best, local_improvement, sa_accepted, sa_rejected]
smoothing_rate = 0.8001069106162 # smoothing coefficient used for weight updates
tabu_list_size = 50 # maximum tabu list length
max_moves_per_string = {1: 3, 3: 3,5: 3}  # accept at most that many string replacements for each "initial" (i.e., first) facility during facilityStringReplacement


# aggressive customer removal
# constructive_shaking_probs = [[0.5, 0.3, 0.2],          # [% of customers to be deleted, % of facilities to be deleted, % of depots to be deleted]
#                               [0.6, 0.4, 0.2],
#                               [0.7, 0.5, 0.4],
#                               [0.8, 0.5, 0.4],
#                               [0.85, 0.6, 0.4],
#                               [0.9, 0.7, 0.6]]

constructive_shaking_probs = [[0.5, 0.4, 0.1],          # [% of customers to be deleted, % of facilities to be deleted, % of depots to be deleted]
                              [0.65, 0.5, 0.2],
                              [0.7, 0.6, 0.35],
                              [0.8, 0.6, 0.4],
                              [0.85, 0.7, 0.4],
                              [0.9, 0.8, 0.6]]

# # aggressive facility removal
# constructive_shaking_probs = [[0.3, 0.5, 0.2],          # [% of customers to be deleted, % of facilities to be deleted, % of depots to be deleted]
#                               [0.4, 0.6, 0.2],
#                               [0.5, 0.7, 0.4],
#                               [0.5, 0.8, 0.4],
#                               [0.6, 0.85, 0.4],
#                               [0.7, 0.9, 0.6]]
#
# # exponential general removal
constructive_shaking_probs = [[0.15, 0.15, 0.15],          # [% of customers to be deleted, % of facilities to be deleted, % of depots to be deleted]
                              [0.25, 0.2, 0.2],
                              [0.4, 0.3, 0.25],
                              [0.6, 0.5, 0.35],
                              [0.75, 0.7, 0.4],
                              [0.9, 0.85, 0.45]]

