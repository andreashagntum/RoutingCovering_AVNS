"""Operator selection and scoring for the AVNS.

This module implements the adaptive operator selection mechanism of the AVNS,
following the scheme of Ropke & Pisinger (2006) and Sacramento, Ropke &
Pisinger (2019). It contains two functions:

- fctn select_operator_ls — roulette-wheel selection of the next operator
  based on exponentially smoothed historical scores.
- fctn update_score_ls — increments the segment score of the operator that
  was just applied, using a four-tier reward scheme based on the outcome of
  the move (new global best, local improvement, SA-accepted, or rejected).

Both functions are stateless: all mutable state (the score dicts, segment
accumulators, and execution counts) lives in fctn adaptive_vns.adaptive_vns
and is passed in and out explicitly.
"""


def select_operator_ls(scores, rng):
    """Select an operator for the next iteration via roulette-wheel selection.

    Operators with higher scores are selected with proportionally higher
    probability. When all scores are zero, a uniform distribution is used.

    Parameters
    ----------
    scores : dict mapping str -> float
        Current score for each operator in the active neighborhood.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    str
        Name of the selected operator.
    """

    # 1. Compute selection probabilities proportional to scores
    total_score = sum(scores.values())
    select_probs = {
        op: (scores[op] / total_score if total_score > 0 else 1 / len(scores))
        for op in scores
    }

    # 2. Sample one operator according to the computed probabilities
    return rng.choice(a=list(select_probs.keys()), p=list(select_probs.values()))


def update_score_ls(score, new_solution_cost, best_solution, current_solution,
                    solution_accepted, score_increases):
    """Update the segment score of one operator based on the move outcome.

    Applies the four-tier scoring scheme of Ropke & Pisinger (2006) and
    Sacramento, Ropke & Pisinger (2019): new global best - local improvement - SA-accepted non-improvement - rejected move.

    Parameters
    ----------
    score : float
        Accumulated segment score of the operator before this call.
    new_solution_cost : float
        Objective value of the solution returned by the operator.
    best_solution : CoveringRoutePool
        Global best solution found so far.
    current_solution : CoveringRoutePool
        Solution before the operator was applied.
    solution_accepted : bool
        Whether the move was accepted (by improvement or SA criterion).
    score_increases : list of float
        [sigma_global, sigma_local, sigma_SA, sigma_reject] score deltas.

    Returns
    -------
    float
        Updated segment score.
    """

    if new_solution_cost < best_solution.cost:
        # New global best: highest reward
        score += score_increases[0]
    elif new_solution_cost < current_solution.cost:
        # Local improvement: medium reward
        score += score_increases[1]
    elif solution_accepted:
        # Worse solution accepted via SA: lower reward
        score += score_increases[2]
    else:
        # Rejected move: penalty (score_increases[3] is typically 0 or negative)
        score += score_increases[3]

    return score
