"""Shaking constructive heuristic for the CTLRP.

This module mirrors the structure of constructive_heuristic.py closely,
but instead of building a solution from scratch it *repairs* a skeleton
solution produced by the AVNS shaking step. The skeleton is a partial,
infeasible solution obtained from the current best solution by
removing a subset of customer coverings, facilities, and depots. The goal is
to restore feasibility — every customer must be assigned to a facility, and
every facility must be part of a route — while respecting all capacity and
route-length constraints.

The two construction phases mirror those in ConstructiveHeuristic:

1. **Customer assignment**
   (fctn ConstructiveShakeHeuristic.assign_customers_heuristic):
   Customers removed by the shaking step are reassigned. The procedure first
   tries to fill already-opened skeleton facilities (Phase 2.1), then falls
   back to the same random greedy procedure used in the plain constructive
   heuristic for any customers that could not be covered that way (Phase 2.2).

2. **Route construction**
   (fctn ConstructiveShakeHeuristic.alternative_depot_route_construction):
   Skeleton routes that already have a depot are kept as-is where feasible.
   Depot-less skeleton routes are assigned to the nearest feasible depot.
   Remaining unassigned facilities are then greedily inserted into routes
   (which can also be empty in the skeleton solution)

Both phases are orchestrated by
fctn ConstructiveShakeHeuristic.apply_constructive_heuristic.
"""

import copy
import math
from collections import defaultdict

import numpy as np

from avns.data_structures.solution_classes import CoveringRoute, CoveringRoutePool
from avns.utils.route_util import route_objf, route_objf_only_routing

class ConstructiveShakeHeuristic:

    @staticmethod
    def assign_customers_heuristic(data, solution, custs_to_remove, facils_to_remove,
                                   cm, ccc, rng, print_info=False):
        """Assign every removed customer back to a facility.

        Operates in two sequential sub-phases:

        **Phase 2.1 — fill skeleton facilities:** Iterates over already-opened
        facilities in a random order and packs as many unassigned customers
        into each as capacity allows, respecting both facility capacity and
        (when the facility belongs to a skeleton route) vehicle and depot
        capacity.

        **Phase 2.2 — open new facilities:** For customers still unassigned
        after Phase 2.1, applies the same random greedy procedure as
        fctn ConstructiveHeuristic.assign_customers_heuristic: pick the
        customer with the fewest remaining facility options, randomly select a
        feasible facility, pack as many customers into it as possible.

        Unlike the plain constructive heuristic, this method also receives and
        mutates the solution object so that the coverings and loads of
        skeleton routes reflect the new assignments.

        Parameters
        ----------
        data : instance data object
            Must expose facility_list, facility_dict,
            customer_list, customer_dict, coverings_json
            (customer -> list of covering facilities), facility_cover
            (facility -> list of coverable customers), vehicle_capacity,
            and general_dict.
        solution : CoveringRoutePool
            The skeleton solution to repair. Modified in place: coverings,
            loads, and costs of skeleton routes are updated to reflect the
            newly assigned customers.
        custs_to_remove : set of int
            Customers that were removed by the shaking step and must be
            reassigned.
        facils_to_remove : set of int
            Facilities that were removed by the shaking step. Used only to
            validate that the skeleton solution is consistent (raises if any
            removed facility still appears in it).
        ccc : dict
            Customer covering costs per (customer, facility) pair.
        cm : array-like
            Cost matrix.
        rng : numpy.random.Generator
            Random number generator.
        print_info : bool, optional
            When True, prints diagnostic messages on infeasibility.

        Returns
        -------
        facility_customer_cover : dict mapping int -> list of int, or None
            Maps each facility to the list of customers assigned to it.
            None on failure.
        opened_facilities : set of int, or None
            Facilities that have at least one customer assigned to them.
            None on failure.
        facility_demand : dict mapping int -> float, or None
            Total demand assigned to each facility.
            None on failure.
        solution : CoveringRoutePool or None
            The repaired skeleton solution with updated coverings and loads,
            or None on failure.
        """

        # 1. Initialize
        # 1.1 Effective facility capacity is the tighter of facility capacity and vehicle capacity
        facility_capacity = {j: min(data.facility_dict[j]["Capacity"], data.vehicle_capacity)
                             for j in data.facility_list}
        cust_demand = {c: data.customer_dict[c]["Demand"] for c in data.customer_list}

        # 1.2 Track assignment state
        # 1.2.1 Customers not in custs_to_remove are already assigned in the skeleton solution
        assigned_customers = set(c for c in data.customer_list if c not in custs_to_remove)

        # 1.2.2 Accumulated demand per facility, derived from the skeleton solution's coverings
        facility_demand = defaultdict(lambda: 0)
        for route in solution.routes.values():
            for f in route.coverings:
                facility_demand[f] = sum(data.customer_dict[c]["Demand"]
                                         for c in route.coverings[f])

        # 1.2.3 Facility-customer coverings as recorded in the skeleton solution;
        # closed facilities (not in solution.coverings) start with an empty list
        facility_customer_cover = {}
        for j in data.facility_list:
            if j in solution.coverings:
                facility_customer_cover[j] = list(solution.coverings[j])
                if j in facils_to_remove:
                    raise Exception(
                        "Skeleton solution still contains covering info for a removed facility"
                    )
            else:
                facility_customer_cover[j] = []

        # 1.2.4 Set of currently opened (skeleton) facilities
        opened_facilities = set(solution.coverings.keys())

        # 1.3 num_cust_assignments[c] = number of not-yet-checked *closed* facilities that can still cover c
        # Initialized sorted ascending so the customer with fewest options is processed first
        num_cust_assignments = dict(sorted(
            [(c, len([j for j in cover if j not in opened_facilities]))
             for c, cover in data.coverings_json.items()
             if c not in assigned_customers],
            key=lambda x: int(x[1]),
        ))

        # 1.4 num_cust_assignments_total[c] = number of not-yet-checked facilities (open or closed) for c;
        # used to detect global infeasibility (customer unreachable from any remaining facility)
        num_cust_assignments_total = dict(sorted(
            [(c, len(cover))
             for c, cover in data.coverings_json.items()
             if c not in assigned_customers],
            key=lambda x: int(x[1]),
        ))

        # 1.5 Cumulative demand served by routes originating at each depot
        depot_demand = {}
        for route in solution.routes.values():
            if route.contains_depot:
                d = route.tour[0]
                depot_demand.setdefault(d, 0)
                depot_demand[d] += route.load
        for d in data.depot_dict:
            depot_demand.setdefault(d, 0)

        # 1.6 Map from facility index to the skeleton route index that visits it
        route_idx_per_skeleton_facil = {
            f: route_idx
            for route_idx, route in solution.routes.items()
            for f in route.visits
        }

        # 2. Assign all removed customers back to facilities
        # Phase 2.1: fill already-opened skeleton facilities first
        opened_facils_list = rng.permutation(list(opened_facilities))
        for j in opened_facils_list:

            # 2.1.1 Collect all unassigned customers coverable by j, sorted by remaining options
            # (fewest options first, to protect the most constrained customers)
            sorted_cust = sorted(
                [(c, num_cust_assignments[c]) for c in data.facility_cover[j]
                 if c not in assigned_customers],
                key=lambda x: int(x[1]),
            )
            not_j_assigned = []

            # 2.1.2 Pack as many customers into facility j as capacity allows
            while sorted_cust:
                c2, _ = sorted_cust.pop(0)

                # a) Check facility capacity
                if facility_demand[j] + cust_demand[c2] > facility_capacity[j]:
                    not_j_assigned.append(c2)
                    continue

                is_feasible = True
                add_to_depot_demand = False
                add_to_vehicle_load = False

                # b) If j belongs to a skeleton route: also check vehicle and depot capacity
                if j in route_idx_per_skeleton_facil:
                    add_to_vehicle_load = True
                    route_idx = route_idx_per_skeleton_facil[j]

                    # c) Check vehicle capacity of the skeleton route
                    if (solution.routes[route_idx].load + cust_demand[c2]
                            > data.general_dict["Vehicle Capacity"]):
                        is_feasible = False

                    # d) Check depot capacity if the skeleton route contains a depot
                    if solution.routes[route_idx].contains_depot:
                        add_to_depot_demand = True
                        d = solution.routes[route_idx].tour[0]
                        if cust_demand[c2] + depot_demand[d] > data.depot_dict[d]["Capacity"]:
                            is_feasible = False

                # 2.1.3 If assignment is feasible: update all tracking variables
                if is_feasible:
                    assigned_customers.add(c2)
                    facility_customer_cover[j].append(c2)
                    facility_demand[j] += cust_demand[c2]
                    del num_cust_assignments_total[c2]
                    del num_cust_assignments[c2]
                    if add_to_depot_demand:
                        depot_demand[d] += cust_demand[c2]
                    if add_to_vehicle_load:
                        solution.routes[route_idx].load += cust_demand[c2]
                else:
                    not_j_assigned.append(c2)

            # 2.1.4 If any customer has no remaining facility options (open or closed): return None
            for c2 in not_j_assigned:
                if num_cust_assignments_total[c2] > 1:
                    num_cust_assignments_total[c2] -= 1
                else:
                    return None, None, None, None

        # Phase 2.2: open new (closed) facilities for customers still unassigned
        # Mirrors the plain constructive heuristic exactly
        while num_cust_assignments:

            # 2.2.1 Pick the first customer in num_cust_assignments (fewest remaining options at
            # initialization; order is maintained cheaply without re-sorting)
            c = next(iter(num_cust_assignments))

            # 2.2.2 Find feasible facilities for customer c
            # A facility is only feasible when its current demand is zero: once any demand
            # has been accumulated the filling loop below will have exhausted its capacity
            feasible_facilities = [j for j in data.coverings_json[c] if facility_demand[j] == 0]
            if not feasible_facilities:
                if print_info:
                    print(f"No feasible solution available: customer {c} has no remaining facilities")
                return None, None, None, None

            # 2.2.3 Select a facility uniformly at random from the feasible candidates
            j = rng.choice(feasible_facilities)

            # 2.2.4 Collect all not-yet-assigned customers coverable by j, sorted by remaining options
            # (fewest options first, to protect the most constrained customers)
            sorted_cust = sorted(
                [(c2, num_cust_assignments[c2]) for c2 in data.facility_cover[j]
                 if c2 not in assigned_customers],
                key=lambda x: int(x[1]),
            )
            not_j_assigned = []

            # 2.2.5 Pack as many customers into facility j as its capacity allows
            while sorted_cust:
                c2, _ = sorted_cust.pop(0)
                if facility_demand[j] + cust_demand[c2] <= facility_capacity[j]:
                    # Assign c2 to j and remove it from the pool of unassigned customers
                    assigned_customers.add(c2)
                    facility_customer_cover[j].append(c2)
                    facility_demand[j] += cust_demand[c2]
                    del num_cust_assignments[c2]
                else:
                    # c2 did not fit; remember it to update its option count below
                    not_j_assigned.append(c2)

            # 2.2.6 Open facility j only if at least one customer was assigned to it
            if facility_demand[j] > 0:
                opened_facilities.add(j)

            # 2.2.7 Update the remaining-option count for customers that were not assigned to j
            for c2 in not_j_assigned:
                if num_cust_assignments[c2] > 1:
                    # c2 still has other candidate facilities; decrement its counter
                    num_cust_assignments[c2] -= 1
                else:
                    # c2 has no remaining candidate facilities and cannot be covered
                    return None, None, None, None

        # 2.3 Propagate the updated assignments back into the solution object
        for route in solution.routes.values():
            for f in route.coverings:
                # 2.3.1 Update coverings in both the route and the top-level solution object
                route.coverings[f] = facility_customer_cover[f]
                solution.coverings[f] = facility_customer_cover[f]
            # 2.3.2 Recompute derived route quantities from the updated coverings
            route.covered_customers = route._covered_customers()
            route.cost = route_objf(route.tour, cm, route.coverings, ccc)
            route.load = route._compute_load(data.customer_dict)
            if route.load > data.general_dict["Vehicle Capacity"]:
                raise Exception("Vehicle capacity violated by customer assignment")

        return facility_customer_cover, opened_facilities, facility_demand, solution

    @staticmethod
    def alternative_depot_route_construction(data, dm, cm,
                                             facility_customer_cover,
                                             opened_facilities,
                                             facility_demand,
                                             solution, debug, cc, ccc, cd, node_cap, indices,
                                             rng, print_info):
        """Assign unrouted facilities to existing skeleton routes.

        Unlike fctn ConstructiveHeuristic.alternative_depot_route_construction,
        this method does *not* open new routes. Instead it works with the fixed
        set of routes inherited from the skeleton solution and tries to insert
        all remaining unassigned facilities into them. The procedure is:

        1. **Inherit skeleton routes** — routes that already have a depot are
           kept; their distances and facility counts are recomputed.
        2. **Assign depot-less skeleton routes** — partial routes without a
           depot are assigned to the nearest feasible depot (checking depot
           capacity and the q constraint). Routes that cannot be feasibly
           assigned are deleted and their facilities marked as unassigned.
        3. **Greedy insertion** — unassigned facilities are shuffled and then
           greedily inserted into each route in turn (random route order),
           subject to vehicle capacity, depot capacity, the p constraint, and
           the q constraint.

        Parameters
        ----------
        data : instance data object
            Must expose depot_list, depot_dict, vehicle_capacity,
            vehicle_number, cost_json, p, q,
            covering_cost_json, distance_json, has_distance_data,
            and customer_dict.
        dm : array-like or None
            Distance matrix. When None, cm is used for both cost and distance.
        cm : array-like
            Cost matrix.
        facility_customer_cover : dict mapping int -> list of int
            Output of fctn assign_customers_heuristic.
        opened_facilities : set of int
            All facilities that must be routed.
        facility_demand : dict mapping int -> float
            Demand of each facility.
        solution : CoveringRoutePool
            The skeleton solution (after customer reassignment).
        debug : bool
            When True, validates the constructed solution and raises on error.
        cc, cd, node_cap, indices : various
            Passed to the solution validator when debug is True.
        ccc : dict
            Customer covering costs per (customer, facility) pair.
        rng : numpy.random.Generator
            Random number generator used to shuffle route and facility order.
        print_info : bool
            When True, prints diagnostic messages on infeasibility.

        Returns
        -------
        route_sol : CoveringRoutePool or None
            The repaired solution, or None if construction failed.
        """

        # 1. Initialize
        depot_capacity = {d: data.depot_dict[d]["Capacity"] for d in data.depot_list}
        v_cap = data.vehicle_capacity
        v_num = data.vehicle_number

        # 1.1 Route and depot tracking state
        # 1.1.1 Facilities already present in skeleton routes are considered assigned
        assigned_facilities = set(v for route in solution.routes.values() for v in route.visits)

        # 1.1.2 Route node sequences and their vehicle demands; skeleton routes are pre-populated
        routes = {idx: [] for idx in range(v_num)}
        routes_demand = {idx: 0 for idx in range(v_num)}
        for route_idx, route in solution.routes.items():
            routes[route_idx] = route.tour
            routes_demand[route_idx] = route.load   # load is updated by assign_customers_heuristic

        # 1.1.3 Per-depot tracking: facilities visited, cumulative demand, and opened-depot set
        depot_facility_cover = defaultdict(list)   # Maps each depot to its assigned facilities
        depot_demand = {}                           # Cumulative demand served by routes from each depot
        opened_depots = set()
        for route in solution.routes.values():
            if route.contains_depot:
                depot_facility_cover[route.tour[0]] += route.visits
                depot_demand.setdefault(route.tour[0], 0)
                depot_demand[route.tour[0]] += route.load
                opened_depots.add(route.tour[0])
        for d in data.depot_dict:
            depot_demand.setdefault(d, 0)

        # 1.2 Compute current routing distance and facility count for every skeleton route
        # (needed for q and p constraint checks during insertion)
        distance_per_route = {}
        facil_cnt_per_route = {}
        for route_idx, route_nodes in routes.items():
            if route_nodes:
                distance_per_route[route_idx] = (
                    route_objf_only_routing(route_nodes, cm) if dm is None
                    else route_objf_only_routing(route_nodes, dm)
                )
                # Routes with a depot bookend have 2 extra nodes that are not facilities
                if solution.routes[route_idx].contains_depot:
                    facil_cnt_per_route[route_idx] = len(route_nodes) - 2
                else:
                    facil_cnt_per_route[route_idx] = len(route_nodes)
            else:
                distance_per_route[route_idx] = 0
                facil_cnt_per_route[route_idx] = 0

        # 1.3 Assign depot-less skeleton routes to the nearest feasible depot
        for route_idx, route in solution.routes.items():
            if route.contains_depot:
                continue

            first_facil = routes[route_idx][0]
            last_facil = routes[route_idx][-1]

            # 1.3.1 Find the closest depot with sufficient residual capacity
            closest_depots = sorted(
                [(d, min(data.cost_json[d, first_facil], data.cost_json[last_facil, d]))
                 for d, demand in depot_demand.items()
                 if demand + routes_demand[route_idx] <= depot_capacity[d]],
                key=lambda x: x[1],
            )

            is_feasible = True

            # 1.3.2 No depot has sufficient capacity: delete this skeleton route
            if not closest_depots:
                is_feasible = False
                if print_info:
                    print(f"Skeleton route {route_idx} exceeds all depot capacities — deleting it")
            else:
                # 1.3.3 Check q constraint for the cheapest depot connection
                d_candidate = closest_depots[0][0]
                delta_cost = (cm[d_candidate, routes[route_idx][0]]
                              + cm[routes[route_idx][-1], d_candidate])
                delta_dist = (delta_cost if dm is None else
                              dm[d_candidate, routes[route_idx][0]]
                              + dm[routes[route_idx][-1], d_candidate])
                if distance_per_route[route_idx] + delta_dist > data.q:
                    is_feasible = False
                    if print_info:
                        print(f"Skeleton route {route_idx} violates q constraint for all depots — deleting it")

            # 1.4 If infeasible: delete route and return its facilities to the unassigned pool
            if not is_feasible:
                for f in routes[route_idx]:
                    assigned_facilities.discard(f)
                routes[route_idx] = []
                facil_cnt_per_route[route_idx] = 0
                routes_demand[route_idx] = 0

            # 1.5 If feasible: prepend and append the depot, then update tracking variables
            else:
                d = closest_depots[0][0]
                routes[route_idx].insert(0, d)
                routes[route_idx].append(d)
                depot_demand[d] += routes_demand[route_idx]
                opened_depots.add(d)
                # 1.5.1 Recompute distance now that the depot bookends are included
                if dm is None:
                    route_objf_only_routing(routes[route_idx], cm)   # Return value discarded
                else:
                    distance_per_route[route_idx] = route_objf_only_routing(routes[route_idx], dm)

        # 2. Greedily insert remaining unassigned facilities into existing routes
        not_assigned_facilities = [f for f in opened_facilities if f not in assigned_facilities]
        route_idxs_perm = rng.permutation(list(routes.keys()))

        for route_idx in route_idxs_perm:
            # 2.1 All facilities have been assigned — feasible solution found
            if not not_assigned_facilities:
                break

            # 2.2 If this route slot is currently empty: assign it to a depot before inserting
            # Note: only depot assignment happens here; no facilities are inserted yet, so
            # the q constraint does not need to be checked at this stage
            if not routes[route_idx]:
                j = rng.choice(not_assigned_facilities)

                # 2.2.1 Find the nearest closed (zero-demand) depot for facility j
                closest_depots = sorted(
                    [(d, data.cost_json[d, j])
                     for d, demand in depot_demand.items() if demand == 0],
                    key=lambda x: x[1],
                )

                # 2.2.2 If all depots are already open: fall back to the nearest open depot
                # with sufficient residual capacity
                if not closest_depots:
                    closest_depots = sorted(
                        [(d, data.cost_json[d, j])
                         for d, demand in depot_demand.items()
                         if demand + facility_demand[j] <= depot_capacity[d]],
                        key=lambda x: x[1],
                    )
                    if not closest_depots:
                        if print_info:
                            print(
                                f"No depot with sufficient capacity for facility {j} "
                                f"(demand={facility_demand[j]}); "
                                f"{routes=}, {routes_demand=}, {depot_demand=}, "
                                f"{depot_capacity=}, {not_assigned_facilities=}"
                            )
                        return None

                # 2.2.3 Assign empty route slot to the selected depot
                d = closest_depots[0][0]
                routes[route_idx] = [d, d]
                routes_demand[route_idx] = 0

            d = routes[route_idx][0]

            # 2.3 Try to insert as many unassigned facilities into this route as possible
            sorted_facil = list(opened_facilities.difference(assigned_facilities))
            rng.shuffle(sorted_facil)

            for facil in sorted_facil:
                # 2.3.1 Randomly relax the depot-capacity threshold to allow more insertions
                cutoff = (1 - rng.uniform(0, 0.2)) if rng.uniform(0, 1) > 0.2 else 1
                if facility_demand[facil] + depot_demand[d] > depot_capacity[d] * cutoff:
                    continue

                # 2.3.2 Check vehicle capacity
                if facility_demand[facil] + routes_demand[route_idx] > v_cap:
                    continue

                # 2.3.3 Check p constraint
                if facil_cnt_per_route[route_idx] >= data.p:
                    continue

                # 2.3.4 Find the cheapest insertion position for facil in the current route
                if dm is None:
                    insertion_idx, delta = min(
                        [(idx,
                          - cm[routes[route_idx][idx - 1], routes[route_idx][idx]]
                          + cm[routes[route_idx][idx - 1], facil]
                          + cm[facil, routes[route_idx][idx]])
                         for idx in range(1, len(routes[route_idx]))],
                        key=lambda x: x[1],
                    )
                else:
                    insertion_idx, delta = min(
                        [(idx,
                          - dm[routes[route_idx][idx - 1], routes[route_idx][idx]]
                          + dm[routes[route_idx][idx - 1], facil]
                          + dm[facil, routes[route_idx][idx]])
                         for idx in range(1, len(routes[route_idx]))],
                        key=lambda x: x[1],
                    )

                # 2.3.5 Check q constraint
                delta = (- cm[routes[route_idx][-2], routes[route_idx][-1]]
                         + cm[routes[route_idx][-2], facil]
                         + cm[facil, routes[route_idx][-1]])
                delta_dist = (delta if dm is None else
                              - dm[routes[route_idx][-2], routes[route_idx][-1]]
                              + dm[routes[route_idx][-2], facil]
                              + dm[facil, routes[route_idx][-1]])
                if distance_per_route[route_idx] + delta_dist > data.q:
                    continue

                # 2.3.6 Commit the insertion: update route and all tracking variables
                routes[route_idx].insert(insertion_idx, facil)
                routes_demand[route_idx] += facility_demand[facil]
                assigned_facilities.add(facil)
                depot_facility_cover[d].append(facil)
                depot_demand[d] += facility_demand[facil]
                not_assigned_facilities.remove(facil)
                facil_cnt_per_route[route_idx] += 1
                distance_per_route[route_idx] += delta_dist

        # 3. If any facilities remain unassigned: construction failed
        if not_assigned_facilities:
            if print_info:
                print(f"Some facilities were left unassigned: {not_assigned_facilities}")
            return None

        # 4. Assign empty route slots to a random opened depot
        for r, route in routes.items():
            if not route:
                dep = rng.choice(list(opened_depots))
                routes[r] = [dep, dep]

        # 5. Build and return the final CoveringRoutePool solution
        route_sol = CoveringRoutePool()
        for route in routes.values():
            route_sol.add_route(CoveringRoute(
                tour=route,
                coverings={j: set(facility_customer_cover[j]) for j in route[1:-1]},
                cost_json=data.cost_json,
                facility_list=list(opened_facilities),
                customer_dict=data.customer_dict,
                covering_cost_json=data.covering_cost_json,
                distance_json=data.distance_json,
                has_distance_data=data.has_distance_data,
                cm=cm,
                dm=dm,
                ccc=ccc
            ))

        if print_info:
            print(f"Constructed solution with cost: {route_sol.cost}")

        if debug:
            error_found, error_string = route_sol.validateCorrectness(
                cc, cd, node_cap, v_cap, indices
            )
            if error_found:
                raise Exception(
                    f"At least one error found in the shaken solution:\n{error_string}"
                )

        return route_sol

    @staticmethod
    def apply_constructive_heuristic(data, skeleton_solution, custs_to_remove, facils_to_remove,
                                     cc, ccc, cd, node_cap, indices, dm, cm, rng, debug,
                                     print_info=False):
        """Run both repair phases and return the resulting solution.

        Calls fctn assign_customers_heuristic followed by
        fctn alternative_depot_route_construction. Returns 0 on failure
        (matching the convention of
        fctn ConstructiveHeuristic.apply_constructive_heuristic), so that
        the caller can distinguish a failed attempt from an uninitialised
        variable.

        Parameters
        ----------
        data : instance data object
            Passed through to both sub-methods unchanged.
        skeleton_solution : CoveringRoutePool
            Partial solution produced by the shaking step.
        custs_to_remove : set of int
            Customers removed by the shaking step.
        facils_to_remove : set of int
            Facilities removed by the shaking step.
        cc, cd, node_cap, indices : various
            Passed to the route validator when debug is True.
        ccc : dict
            Customer covering costs per (customer, facility) pair.
        dm : array-like or None
            Distance matrix. When None, cm is used for both cost and distance.
        cm : array-like
            Cost matrix.
        rng : numpy.random.Generator
            Random number generator.
        debug : bool
            When True, the constructed solution is validated and an exception
            is raised if any constraint is violated.
        print_info : bool, optional
            When True, diagnostic messages are printed on failure.

        Returns
        -------
        route_sol : CoveringRoutePool or int
            The repaired solution, or 0 if either phase failed.
        """

        # 1. Assign removed customers back to facilities
        (facility_customer_cover, opened_facilities,
         facility_demand, skeleton_solution) = ConstructiveShakeHeuristic.assign_customers_heuristic(
            data, skeleton_solution, custs_to_remove, facils_to_remove, cm, ccc, rng,
            print_info=print_info,
        )
        if facility_customer_cover is None:
            return 0

        # 2. Insert unrouted facilities into existing skeleton routes
        route_sol = ConstructiveShakeHeuristic.alternative_depot_route_construction(
            data, dm, cm,
            facility_customer_cover, opened_facilities, facility_demand,
            skeleton_solution, debug, cc, ccc, cd, node_cap, indices, rng,
            print_info=print_info,
        )
        if route_sol is None:
            return 0

        return route_sol


# ---------------------------------------------------------------------------
# Shaking selector and constructive heuristic caller
# ---------------------------------------------------------------------------

def shake_constructive_heur(data_instance, current_solution, dm, cm,
                            cc, cd, ff, ccc, node_cap, indices,
                            shaking_neighborhood, constructive_shaking_probs,
                            shaking_heur_iter_cnt, rng_shaking, print_info, debug):
    """Shake the current solution using the constructive shaking heuristic.

    Derives a skeleton solution from current_solution by removing a
    fraction of its customers, facilities, and depots, then calls
    :meth:ConstructiveShakeHeuristic.apply_constructive_heuristic to repair
    it into a new feasible solution. The removal fractions are determined by
    shaking_neighborhood, which indexes into constructive_shaking_probs
    and controls the intensity of the perturbation: higher neighborhoods remove
    larger fractions, enabling more aggressive exploration of the solution
    space.

    The repair attempt is retried up to shaking_heur_iter_cnt times. If
    no feasible solution is found within that budget, the original
    current_solution is returned unchanged with a status of "failed".

    Parameters
    ----------
    data_instance : instance data object
        Passed through to :meth:ConstructiveShakeHeuristic.apply_constructive_heuristic
        unchanged.
    current_solution : CoveringRoutePool
        The solution to perturb. Never modified; used only to derive the
        skeleton solution.
    dm : array-like or None
        Distance matrix. When None, cm is used for both cost and distance.
    cm : array-like
        Cost matrix.
    cc : array-like
        Customer coverings; cc[customer_index] is the set of feasible
        facilities for that customer.
    cd : array-like
        Customer demands; cd[customer_index] is the demand of that customer.
    ff : set of int
        Fixed facilities that must remain open and may not be removed by the
        shaking step.
    ccc : array-like
        Cost matrix for customer-to-facility assignments.
    node_cap : array-like
        Per-depot capacity. node_cap[depot] is the maximum demand the depot
        can serve.
    indices : dict
        Node-index sets: {"d": [...], "f": [...], "c": [...]}.
    shaking_neighborhood : int
        Index into constructive_shaking_probs that selects the current
        removal percentages. Higher values correspond to more aggressive
        shaking.
    constructive_shaking_probs : list of tuple of float
        List of (perc_customers, perc_facilities, perc_depots) triples,
        one per neighborhood level.
    shaking_heur_iter_cnt : int
        Maximum number of repair attempts before giving up and returning the
        input solution.
    rng_shaking : numpy.random.Generator
        Random number generator used for all stochastic decisions during
        skeleton generation and repair.
    print_info : bool
        When True, diagnostic messages are printed on each failed attempt.
        Note: some status messages are always printed regardless of this flag
        (see inline comment below).
    debug : bool
        When True, the repaired solution is validated and an exception is
        raised if any constraint is violated.

    Returns
    -------
    shaken_solution : CoveringRoutePool
        The perturbed feasible solution, or current_solution if all
        repair attempts failed.
    shake_delta : float
        Difference in solution cost between shaken_solution and
        current_solution. Zero when shaking failed.
    shaking_status : str
        "success" if a new feasible solution was found, "failed"
        otherwise.
    """

    # 1. Unpack removal fractions for the current neighborhood level
    perc_customers_to_remove = constructive_shaking_probs[shaking_neighborhood][0]
    perc_facils_to_remove = constructive_shaking_probs[shaking_neighborhood][1]
    perc_depots_to_remove = constructive_shaking_probs[shaking_neighborhood][2]

    it = 1
    while True:

        # 1.1 Exceeded the retry budget: return the original solution unchanged
        if it > shaking_heur_iter_cnt:
            # NOTE: this message is unconditional and not gated on print_info,
            # unlike the print_info pattern used elsewhere in this module
            print(f"Shaking failed. Returning input solution instead")
            return current_solution, 0, "failed"

        # 2. Generate a skeleton solution by removing the selected subsets
        (skeleton_solution, custs_to_remove, facils_to_remove,
         depots_to_remove, no_add_custs_removed) = select_subset_to_remove(
            current_solution, data_instance,
            perc_customers_to_remove, perc_facils_to_remove, perc_depots_to_remove,
            ff, rng_shaking, dm, cm, ccc,
        )

        # 3. Attempt to repair the skeleton into a feasible solution
        shaken_solution = ConstructiveShakeHeuristic.apply_constructive_heuristic(
            data_instance, skeleton_solution,
            custs_to_remove, facils_to_remove,
            cc, ccc, cd, node_cap, indices,
            dm, cm, rng_shaking, debug,
            print_info=print_info,
        )

        if shaken_solution != 0:
            # NOTE: unconditional print, not gated on print_info
            print(
                f"No. of customers removed in addition to facility removals: "
                f"{no_add_custs_removed} (out of {len(custs_to_remove)})"
            )
            shaking_status = "success"
            break

        # NOTE: unconditional print, not gated on print_info
        print("Shaking unsuccessful.")
        it += 1

    # 4. Compute cost delta for the shaken solution
    shake_delta = shaken_solution.cost - current_solution.cost

    return shaken_solution, shake_delta, shaking_status


def check_shaking(new_solution_cost, incumbent_solution_cost,
                  no_iterations_without_new_best_sol,
                  max_iterations_without_new_best_sol):
    """Decide whether the AVNS should perform a shaking step.

    Shaking is triggered when the best solution in the current neighborhood
    has not improved for max_iterations_without_new_best_sol consecutive
    iterations. When a new best solution is found, the stagnation counter is
    reset to zero.

    Parameters
    ----------
    new_solution_cost : float
        Cost of the solution found in the current iteration.
    incumbent_solution_cost : float
        Cost of the best solution found so far.
    no_iterations_without_new_best_sol : int
        Number of consecutive iterations since the last improvement to the
        incumbent solution.
    max_iterations_without_new_best_sol : int
        Stagnation threshold: shaking is triggered when
        no_iterations_without_new_best_sol reaches this value.

    Returns
    -------
    shake : bool
        True if shaking should be performed in the next iteration.
    no_iterations_without_new_best_sol : int
        Updated stagnation counter (reset to 0 after a new best solution or
        after shaking is triggered, incremented otherwise).
    incumbent_solution_cost : float
        Updated incumbent cost (the minimum of the old incumbent and
        new_solution_cost).
    """

    if new_solution_cost < incumbent_solution_cost:
        # New best solution found: reset stagnation counter
        no_iterations_without_new_best_sol = 0
        shake = False
    elif no_iterations_without_new_best_sol >= max_iterations_without_new_best_sol:
        # Stagnation threshold reached: trigger shaking and reset counter
        shake = True
        no_iterations_without_new_best_sol = 0
    else:
        # No improvement and no shaking yet: increment stagnation counter
        no_iterations_without_new_best_sol += 1
        shake = False

    incumbent_solution_cost = min(incumbent_solution_cost, new_solution_cost)

    return shake, no_iterations_without_new_best_sol, incumbent_solution_cost



# ---------------------------------------------------------------------------
# Helper functions for select_subset_to_remove
# ---------------------------------------------------------------------------

def _softmax_selection_probs(deltas, invert=False):
    """Compute softmax selection probabilities from a dict of removal deltas.

    Parameters
    ----------
    deltas : dict
        Maps each candidate key to its scalar removal delta.
    invert : bool, optional
        When True the exponent sign is flipped so that *larger* deltas
        receive higher probability (used for customer selection).
        When False (default) smaller deltas receive higher probability
        (used for facility selection).

    Returns
    -------
    list of float
        Relative selection probabilities in the same iteration order as
        deltas.
    """
    max_delta = max(abs(v) for v in deltas.values())
    if max_delta == 0:
        # All deltas are zero: assign uniform probability
        max_delta = 1
    sign = 1 if invert else -1
    abs_probs = {k: np.exp(sign * deltas[k] / max_delta) for k in deltas}
    total = sum(abs_probs.values())
    return [abs_probs[k] / total for k in abs_probs]


def _select_facilities_to_remove(skeleton_solution, skeleton_routes, removal_deltas,
                                  facil_positions, no_facils_to_remove, rng):
    """Iteratively select facilities for removal using softmax-weighted sampling.

    At each step a facility is drawn with probability proportional to its
    removal delta (higher delta → higher removal probability). Once selected,
    the facility is removed from skeleton_routes and its customers are
    collected for later removal.

    Parameters
    ----------
    skeleton_solution : CoveringRoutePool
        Skeleton copy of the current solution; used to look up customer
        coverings per facility.
    skeleton_routes : dict
        Maps route index to a list of node indices representing the route
        tour. Modified in place as facilities are removed.
    removal_deltas : dict
        Maps each candidate facility to its removal delta. Modified in place
        (selected facilities are deleted).
    facil_positions : dict
        Maps each facility to a tuple (route_idx, position_in_route).
    no_facils_to_remove : int
        Target number of facilities to remove.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    custs_to_remove : list of int
        All customers that were assigned to the selected facilities.
    facils_to_remove : list of int
        The selected facilities, in order of removal.
    """
    custs_to_remove = []
    facils_to_remove = []

    print("shaking...")
    while len(facils_to_remove) < no_facils_to_remove and removal_deltas:

        # 1. Compute softmax selection probabilities (lower delta → higher probability)
        selection_probs = _softmax_selection_probs(removal_deltas, invert=False)

        # 2. Draw one facility according to the computed probabilities
        facil = rng.choice(list(removal_deltas.keys()), p=selection_probs)

        # 3. Record the facility and its customers
        facils_to_remove.append(facil)
        custs_to_remove += list(skeleton_solution.coverings[facil])

        # 4. Remove the facility from the delta dict and from skeleton_routes
        del removal_deltas[facil]
        skeleton_routes[facil_positions[facil][0]].remove(facil)

    return custs_to_remove, facils_to_remove


def _select_additional_customers(solution, data_instance, custs_to_remove,
                                  no_customers_to_remove, rng):
    """Select extra customers to reach the target removal count.

    Called when facility removal alone did not yield enough customer removals.
    Customers already in custs_to_remove are excluded. Selection
    probability is proportional to the saving potential of each customer
    (i.e., the difference between the customer's current assignment cost
    and its cheapest possible assignment cost).

    Parameters
    ----------
    solution : CoveringRoutePool
        Current solution; used to read customer–facility assignment costs.
    data_instance : instance data object
        Must expose covering_cost_json and min_covering_cost_json.
    custs_to_remove : list of int
        Customers already scheduled for removal; used to build the
        complement set.
    no_customers_to_remove : int
        Total target number of customers to remove.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    add_custs_to_remove : list of int
        Additional customers selected for removal (not including those
        already in custs_to_remove).
    """
    leftover_customers = [c for c in data_instance.customer_list
                          if c not in custs_to_remove]

    # 1. Compute saving potential per customer: current cost minus cheapest possible cost
    max_savings_per_cust = {}
    for rd in solution.routes.values():
        for facil in rd.coverings:
            for cust in rd.coverings[facil]:
                max_savings_per_cust[cust] = (
                    data_instance.covering_cost_json[cust, facil]
                    - data_instance.min_covering_cost_json[cust]
                )

    # 2. Compute softmax selection probabilities (higher saving → higher probability)
    max_delta = max(max_savings_per_cust.values())
    if max_delta > 0:
        abs_probs = {c: np.exp(max_savings_per_cust[c] / max_delta)
                     for c in leftover_customers}
    else:
        abs_probs = {c: 1 for c in leftover_customers}
    total = sum(abs_probs.values())
    selection_probs = [abs_probs[c] / total for c in abs_probs]

    # 3. Sample the required number of additional customers
    n_additional = no_customers_to_remove - len(custs_to_remove)
    add_custs_to_remove = list(rng.choice(leftover_customers,
                                          size=n_additional,
                                          p=selection_probs))
    return add_custs_to_remove


def _select_depots_to_remove(skeleton_solution, all_depots, no_depots_to_remove, rng):
    """Select depots for removal using softmax-weighted sampling.

    Depots that carry more demand are more likely to be selected, which tends
    to create larger reconstruction challenges and drives exploration.

    Parameters
    ----------
    skeleton_solution : CoveringRoutePool
        Skeleton copy of the current solution; used to compute demand per
        depot.
    all_depots : list of int
        All depots that are active in the skeleton solution.
    no_depots_to_remove : int
        Number of depots to remove.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    depots_to_remove : numpy.ndarray
        Selected depot indices.
    """
    # 1. Aggregate demand over all routes starting at each depot
    demand_per_depot = {dep: 0 for dep in all_depots}
    for route in skeleton_solution.routes.values():
        if len(route.tour) > 2:
            demand_per_depot[route.tour[0]] += route.load

    # 2. Compute softmax selection probabilities (higher demand → higher probability)
    max_demand = max(demand_per_depot.values())
    abs_probs = {dep: np.exp(demand_per_depot[dep] / max_demand)
                 for dep in all_depots}
    total = sum(abs_probs.values())
    selection_probs = [abs_probs[dep] / total for dep in all_depots]

    return rng.choice(all_depots, size=no_depots_to_remove, p=selection_probs)


def _finalize_skeleton_solution(skeleton_solution, custs_to_remove, facils_to_remove,
                                 depots_to_remove, data_instance):
    """Update the skeleton solution to reflect all planned removals.

    Adjusts coverings, route tours, loads, and visit sets so the skeleton
    solution is consistent and ready to be handed to the repair heuristic.
    Empty routes created by the removals are pruned, and route indices are
    renumbered to be contiguous starting from 0.

    Parameters
    ----------
    skeleton_solution : CoveringRoutePool
        The skeleton solution to update. Modified in place.
    custs_to_remove : list of int
        Customers to remove from all facility coverings.
    facils_to_remove : list of int
        Facilities to close and remove from routes.
    depots_to_remove : array-like of int
        Depots to remove from routes.
    data_instance : instance data object
        Must expose customer_dict and facility_list.
    """
    # 1. Update facility coverings
    # 1.1 Compute the set of customers that will remain for each facility
    leftover_custs_per_facil = {
        facil: set(c for c in skeleton_solution.coverings[facil]
                   if c not in custs_to_remove)
        for facil in skeleton_solution.coverings
    }

    # 1.2 Identify covering entries that belong to removed facilities
    facils_to_remove_from_covering = []
    for route_idx in skeleton_solution.routes:
        route = skeleton_solution.routes[route_idx]
        for f in route.coverings:
            if f in facils_to_remove:
                facils_to_remove_from_covering.append((f, route_idx))
            else:
                # Update coverings in both the route and the top-level solution
                route.coverings[f] = leftover_custs_per_facil[f]
                skeleton_solution.coverings[f] = leftover_custs_per_facil[f]

    # 1.3 Remove covering entries for closed facilities
    for (f, route_idx) in facils_to_remove_from_covering:
        del skeleton_solution.coverings[f]
        del skeleton_solution.routes[route_idx].coverings[f]

    if len(facils_to_remove) != len(set(facils_to_remove)):
        raise Exception("Tried to remove a facility multiple times")

    # 2. Update route tours: strip removed facilities and depots
    empty_route_idxs = []
    for route_idx in skeleton_solution.routes:
        route = skeleton_solution.routes[route_idx]
        route.contains_depot = route.tour[0] not in depots_to_remove
        route.tour = [n for n in route.tour
                      if n not in facils_to_remove and n not in depots_to_remove]
        route.load = route._compute_load(data_instance.customer_dict)
        route.visits = route._compute_visits(data_instance.facility_list)
        if len(route.visits) == 0:
            empty_route_idxs.append(route_idx)

    # 3. Prune empty routes and renumber remaining routes to start at 0
    for route_idx in empty_route_idxs:
        del skeleton_solution.routes[route_idx]
    skeleton_solution.routes = {
        idx: route for idx, route in enumerate(skeleton_solution.routes.values())
    }


def calculate_removal_delta(skeleton_solution, cost_json, ff, data_instance):
    '''Calculate the removal delta for each facility. Removal delta consists of:
    - routing savings if current facility was to be removed
    - maximum potential covering savings if all covered customers are reassigned to their cheapest facility (open or closed)
    '''
    removal_deltas = {}
    facil_positions = {}    # keys: facil names, values: tuple (route_idx, facil_position_idx)
    for route_idx in skeleton_solution.routes:
        route = skeleton_solution.routes[route_idx]
        for i in range(1, len(route.tour) - 1):
            if route.tour[i] not in ff:   # forced facils are skipped
                # 1. calculate routing delta
                removal_deltas[route.tour[i]] = - cost_json[(route.tour[i - 1], route.tour[i])] - cost_json[(route.tour[i], route.tour[i + 1])]
                # if route has at least two facilities: add edge cost (i,k)
                if len(route.tour) > 3:
                    removal_deltas[route.tour[i]] += cost_json[(route.tour[i - 1], route.tour[i + 1])]
                facil_positions[route.tour[i]] = (route_idx, i)
                # 2. calculate best-case covering delta
                covering_delta = 0
                for cust in route.coverings[route.tour[i]]:
                    covering_delta = covering_delta + data_instance.min_covering_cost_json[cust] - data_instance.covering_cost_json[cust, route.tour[i]]
                removal_deltas[route.tour[i]] += covering_delta

    return removal_deltas, facil_positions

# ---------------------------------------------------------------------------
# Main customer/facility/depot removal function
# ---------------------------------------------------------------------------

def select_subset_to_remove(solution, data_instance,
                             perc_customers_to_remove, perc_facils_to_remove,
                             perc_depots_to_remove,
                             ff, rng, dm, cm, ccc):
    """Select subsets of customers, facilities, and depots to remove from a solution.

    Produces a skeleton solution by removing a fraction of the current
    solution's facilities (and their customers), additional customers if
    needed to meet the customer removal target, and a fraction of depots.
    Selection probabilities are softmax-weighted by removal deltas, so
    inefficient parts of the solution are preferred for removal while the
    procedure retains a random character.

    The returned skeleton solution has its coverings, tours, loads, and
    visit sets updated to reflect all removals, and is ready to be handed
    to :meth:ConstructiveShakeHeuristic.apply_constructive_heuristic.

    Parameters
    ----------
    solution : CoveringRoutePool
        The current solution to perturb. Not modified.
    data_instance : instance data object
        Must expose cost_json, facility_list, customer_dict,
        customer_list, covering_cost_json,
        min_covering_cost_json, distance_json, and
        covering_cost_json.
    perc_customers_to_remove : float
        Fraction of all customers to remove (in [0, 1]).
    perc_facils_to_remove : float
        Fraction of currently selected facilities to remove (in [0, 1]).
    perc_depots_to_remove : float
        Fraction of active depots to remove (in [0, 1]).
    ff : set of int
        Fixed facilities that must not be removed.
    rng : numpy.random.Generator
        Random number generator.
    dm : array-like or None
        Distance matrix. When None, cm is used for both cost and distance.
    cm : array-like
        Cost matrix.
    ccc : dict
        Customer covering costs per (customer, facility) pair.

    Returns
    -------
    skeleton_solution : CoveringRoutePool
        A modified copy of solution with the selected subsets removed.
    custs_to_remove : list of int
        All customers selected for removal.
    facils_to_remove : list of int
        All facilities selected for removal.
    depots_to_remove : numpy.ndarray of int
        All depots selected for removal.
    no_add_custs_removed : int
        Number of customers removed independently of facility removal
        (i.e., customers removed in addition to those freed by facility
        closures).
    """

    # 1. Build a safe copy of the solution used as the skeleton
    skeleton_solution = solution.safe_copy(
        data_instance.cost_json, data_instance.facility_list,
        data_instance.customer_dict, data_instance.covering_cost_json,
        data_instance.distance_json, dm, cm, ccc,
    )
    # Keep a snapshot of route tours for the removal-delta calculation below
    skeleton_routes = {idx: copy.copy(skeleton_solution.routes[idx].tour)
                       for idx in skeleton_solution.routes}

    # 2. Collect the candidate sets
    all_customers = data_instance.customer_list
    all_facilities = list(skeleton_solution.coverings.keys())
    all_depots = []
    for route in skeleton_solution.routes.values():
        if route.tour[0] not in all_depots and len(route.tour) > 2:
            all_depots.append(route.tour[0])

    # 3. Compute target removal counts
    no_customers_to_remove = max(1, math.floor(perc_customers_to_remove * len(all_customers)))
    no_facils_to_remove = max(1, math.floor(perc_facils_to_remove * len(all_facilities)))
    # At least one depot must remain active, hence the min with len(all_depots) - 1
    no_depots_to_remove = min(
        len(all_depots) - 1,
        max(1, math.floor(perc_depots_to_remove * len(all_depots))),
    )

    # 4. Select facilities to remove
    # 4.1 Compute removal deltas for all facilities
    removal_deltas, facil_positions = calculate_removal_delta(
        skeleton_solution, data_instance.cost_json, ff, data_instance,
    )

    # 4.2 Iteratively sample facilities weighted by their removal delta
    custs_to_remove, facils_to_remove = _select_facilities_to_remove(
        skeleton_solution, skeleton_routes, removal_deltas, facil_positions,
        no_facils_to_remove, rng,
    )

    # 5. Select additional customers if facility removal alone is insufficient
    no_add_custs_removed = max(no_customers_to_remove - len(custs_to_remove), 0)
    if len(custs_to_remove) < no_customers_to_remove:
        add_custs_to_remove = _select_additional_customers(
            solution, data_instance, custs_to_remove, no_customers_to_remove, rng,
        )
        custs_to_remove += add_custs_to_remove

        # 5.1 Postprocessing: also close facilities whose entire customer set
        # has been removed but that are not already in facils_to_remove
        for route in skeleton_solution.routes.values():
            for facil in route.coverings:
                if (route.coverings[facil].issubset(set(custs_to_remove))
                        and facil not in facils_to_remove):
                    facils_to_remove.append(facil)

    # 6. Select depots to remove
    depots_to_remove = _select_depots_to_remove(
        skeleton_solution, all_depots, no_depots_to_remove, rng,
    )

    # 7. Update skeleton_solution to reflect all planned removals
    _finalize_skeleton_solution(
        skeleton_solution, custs_to_remove, facils_to_remove,
        depots_to_remove, data_instance,
    )

    return (skeleton_solution, custs_to_remove, facils_to_remove,
            depots_to_remove, no_add_custs_removed)

