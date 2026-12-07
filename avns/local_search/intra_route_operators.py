"""Intra-route local search improvement operators for the AVNS.

# Portions of this file are adapted from VeRyPy
# (https://github.com/yorak/VeRyPy), by Jussi Rasku, under the MIT License.
# Original copyright (c) 2021 Jussi Rasku. All rights reserved.
Adjustments and extensions have been made to account for the peculiarities of the underlying problem, which include:
rejection of nonchanging moves, acceptance of non-improving moves, inclusion of covering cost, and inclusion of
additional capacity and route length restrictions.

Each operator modifies a single route by relocating or reordering its
facilities. All operators assume a feasible input solution.

Call signature
--------------
Every operator follows the shared signature::

    do_X_move(route, dm, cm, q, strategy, best_delta)

Parameters
----------
route : list of int
    Sequence of node indices forming a route. Must start and end at the
    same depot, e.g. [1, 4, 5, 6, 1].
dm : array-like or None
    Distance matrix. When None, cm is used for both cost and
    distance evaluations.
cm : array-like
    Cost matrix. cm[i, j] is the traversal cost between nodes
    i and j.
q : float
    Maximum allowed route distance.
strategy : LSOPT
    LSOPT.FIRST_ACCEPT returns the first improving move found;
    LSOPT.BEST_ACCEPT searches all moves and returns the best one.
best_delta : float or None
    Acceptance threshold. Only moves with delta < best_delta are accepted.
    When None, the threshold is 0 (i.e., only improving moves are accepted).

Returns
-------
new_route : list of int or None
    The improved route, or None if no accepted move was found.
delta : float or None
    Objective improvement of the returned move (negative means cost
    reduction), or None if no move was found.
"""

from avns.utils.route_util import route_objf_only_routing
from avns.local_search.decorators import LSOPT, setAsIntraRoute
from avns.eps_config import LARGE_NUM, S_EPS


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _init_route_distance(route, dm, cm, q):
    """Return the current route distance needed for q-constraint validation.

    When q is inactive (q >= LARGE_NUM), the distance is set to 0 because
    the constraint will always be satisfied and computing the actual distance
    would be wasted effort.

    Parameters
    ----------
    route : list of int
        Current route node sequence.
    dm : array-like or None
        Distance matrix. When None, cm is used instead.
    cm : array-like
        Cost matrix, used as a distance proxy when dm is None.
    q : float
        Maximum allowed route distance.

    Returns
    -------
    float
        Current route distance, or 0 if q is inactive.
    """
    if q < LARGE_NUM:
        return route_objf_only_routing(route, cm if dm is None else dm)
    # q constraint is inactive; any route distance will satisfy it
    return 0


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

@setAsIntraRoute
def do_2opt_move(route, dm, cm, q, strategy, best_delta):
    """Perform an intra-route 2-opt move.

    Removes two edges from the route and reconnects the resulting segments
    in the only non-trivial way, effectively reversing the sub-sequence
    between the two cut points::

        Before:  ... -> a -> b -> ... -> c -> d -> ...
        After:   ... -> a -> c -> ... -> b -> d -> ...
                              (segment b..c reversed)
    """

    # 1. Initialize
    r_n = len(route)
    best_move = None
    accept_move = False

    # 2. 2-opt on routes with at most 2 facilities never changes the solution -> skip it
    if r_n <= 4:
        return None, None

    # 3. Compute current route distance for q-constraint validation
    route_distance = _init_route_distance(route, dm, cm, q)

    # 4. Evaluate all possible 2-opt moves
    for i in range(r_n - 1):
        for j in range(i + 2, r_n - 1):  # Start at i+2: j=i+1 would reverse an empty segment
            a = route[i]
            b = route[i + 1]
            c = route[j]
            d = route[j + 1]

            # 4.1 If a and d are both the depot and b and c are the first and last facility,
            #     reversing the entire interior yields the same route -> skip it
            if i == 0 and j == r_n - 2:
                continue

            # 4.2 Compute the 2-opt cost and distance deltas
            # a->c b->d (2-opt move)
            #        _____
            #       /     \
            # >--a  b-<-c  -->d
            #     \____/
            delta = cm[a, c] + cm[b, d] - cm[a, b] - cm[c, d]
            delta_dist = dm[a, c] + dm[b, d] - dm[a, b] - dm[c, d] if dm is not None else delta

            # 4.3 If move satisfies q constraint and is the best found so far: store it
            if route_distance + delta_dist <= q and delta + S_EPS < best_delta:
                best_move = (i, j)
                best_delta = delta
                if strategy == LSOPT.FIRST_ACCEPT:
                    accept_move = True
                    break  # j loop
        if accept_move:
            break  # i loop

    # 5. Apply and return the best move found
    if best_move:
        i, j = best_move
        return route[:i + 1] + route[j:i:-1] + route[j + 1:], best_delta

    return None, None


@setAsIntraRoute
def do_relocate_move(route, dm, cm, q, strategy, best_delta):
    """Perform an intra-route relocate move.

    Removes one facility from its current position and reinserts it at the
    best (or first improving) position elsewhere in the same route. The
    relocate search space is a subset of 3-opt.
    """

    # 1. Initialize
    r_n = len(route)
    best_move = None
    accept_move = False

    # 2. Relocate moves on routes with at most 2 facilities never change the solution -> skip it
    if r_n <= 4:
        return None, None

    # 3. Compute current route distance for q-constraint validation
    route_distance = _init_route_distance(route, dm, cm, q)

    # 4. Evaluate all possible relocate moves
    for i in range(1, r_n - 1):
        for j in range(1, r_n):
            if i == j or j == i - 1:
                continue

            # 4.1 Get the to-be-relocated node b and its current neighbors
            a = route[i - 1]
            b = route[i]
            c = route[i + 1]

            # 4.2 Get the insertion target slot (between d and e)
            d = route[j - 1]
            e = route[j]

            # 4.3 Skip non-changing moves where b would be reinserted at its current position
            if d == b or e == b:
                continue

            # 4.4 Compute cost and distance delta of moving b from (a,c) to (d,e)
            delta = -cm[a, b] - cm[b, c] + cm[a, c] - cm[d, e] + cm[d, b] + cm[b, e]
            delta_dist = (-dm[a, b] - dm[b, c] + dm[a, c] - dm[d, e] + dm[d, b] + dm[b, e]
                          if dm is not None else delta)

            # 4.5 If move satisfies q constraint and is the best found so far: store it
            if route_distance + delta_dist <= q and delta + S_EPS < best_delta:
                best_move = (i, j)
                best_delta = delta
                if strategy == LSOPT.FIRST_ACCEPT:
                    accept_move = True
                    break  # j loop
        if accept_move:
            break  # i loop

    # 5. Apply and return the best move found
    if best_move:
        i, j = best_move
        if i < j:
            return route[:i] + route[i + 1:j] + [route[i]] + route[j:], best_delta
        else:
            return route[:j] + [route[i]] + route[j:i] + route[i + 1:], best_delta

    return None, None


@setAsIntraRoute
def do_exchange_move(route, dm, cm, q, strategy, best_delta):
    """Perform an intra-route exchange (node swap) move.

    Checks whether swapping two facilities within the same route reduces
    the total route cost. The exchange search space is a subset of 4-opt.
    Neighboring nodes require a slightly different delta formula because
    they share an edge.
    """

    # 1. Initialize
    r_n = len(route)
    best_move = None
    accept_move = False

    # 2. Exchange moves on routes with at most 2 facilities never change the solution -> skip it
    if r_n <= 4:
        return None, None

    # 3. Compute current route distance for q-constraint validation
    route_distance = _init_route_distance(route, dm, cm, q)

    # 4. Evaluate all possible exchange moves
    for i in range(1, r_n - 1):
        for j in range(i + 1, r_n - 1):
            # 4.1 On a 3-facility route, swapping the first and last facility reverses the
            #     interior and yields the same route for symmetric cost matrices -> skip it
            if r_n == 5 and i == 1 and j == r_n - 2:
                continue

            # 4.2 Get the two to-be-exchanged nodes and their neighboring nodes
            a = route[i - 1]
            b = route[i]
            c = route[i + 1]

            d = route[j - 1]
            e = route[j]
            f = route[j + 1]

            # 4.3 Compute cost and distance delta; neighboring nodes (c == e) share an edge
            #     and require a different formula
            if c == e:
                delta = -cm[a, b] - cm[b, e] - cm[e, f] + cm[a, e] + cm[e, b] + cm[b, f]
                delta_dist = (-dm[a, b] - dm[b, e] - dm[e, f] + dm[a, e] + dm[e, b] + dm[b, f]
                              if dm is not None else delta)
            else:
                delta = (-cm[a, b] - cm[b, c] + cm[a, e] + cm[e, c]
                         - cm[d, e] - cm[e, f] + cm[d, b] + cm[b, f])
                delta_dist = (-dm[a, b] - dm[b, c] + dm[a, e] + dm[e, c]
                              - dm[d, e] - dm[e, f] + dm[d, b] + dm[b, f]
                              if dm is not None else delta)

            # 4.4 If move satisfies q constraint and is the best found so far: store it
            if route_distance + delta_dist <= q and delta + S_EPS < best_delta:
                best_move = (i, j)
                best_delta = delta
                if strategy == LSOPT.FIRST_ACCEPT:
                    accept_move = True
                    break  # j loop
        if accept_move:
            break  # i loop

    # 5. Apply and return the best move found
    if best_move:
        i, j = best_move
        return route[:i] + [route[j]] + route[i + 1:j] + [route[i]] + route[j + 1:], best_delta

    return None, None