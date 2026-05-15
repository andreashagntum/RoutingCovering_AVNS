"""Greedy constructive heuristic for the CTLRP.

The heuristic builds a feasible initial solution in two sequential phases:

1. **Customer assignment** (fctn ConstructiveHeuristic.assign_customers_heuristic):
   Customers are assigned to facilities one by one. At each step the customer
   with the fewest remaining feasible facility choices is selected first
   (a greedy coverage-minimization criterion). A facility is randomly chosen
   from the set of feasible candidates, and as many customers as possible are
   packed into it before moving on. The phase fails and returns None if
   any customer cannot be covered.

2. **Route construction**
   (fctn ConstructiveHeuristic.alternative_depot_route_construction):
   Given the set of opened facilities and their customer assignments, routes
   are built one at a time. For each new route, a random unassigned facility
   is selected to seed the route, the nearest feasible depot is chosen, and
   remaining facilities are inserted greedily using a cheapest-insertion
   criterion maintained via a lazy-deletion min-heap. The phase fails and
   returns None if any facility cannot be routed.

Both phases are orchestrated by
fctn ConstructiveHeuristic.apply_constructive_heuristic, which retries
with a fresh random seed on failure (retry logic lives in the caller).
"""

import heapq

from avns.data_structures.solution_classes import CoveringRoute, CoveringRoutePool


class ConstructiveHeuristic:

    @staticmethod
    def assign_customers_heuristic(data, rng, print_info=False):
        """Assign every customer to exactly one facility.

        Customers are processed in ascending order of the number of facilities
        that can still cover them (ties are broken by insertion order). For
        each selected customer, a facility is chosen uniformly at random from
        its feasible candidates. The facility is then filled greedily with as
        many of its coverable customers as possible, again prioritizing those
        with the fewest remaining choices.

        A facility is considered *feasible* for a customer only when its
        current accumulated demand is zero, because the filling logic below
        exhausts an opened facility's capacity in one shot before moving on.

        Parameters
        ----------
        data : instance data object
            Must expose facility_list, facility_dict,
            customer_list, customer_dict, coverings_json
            (customer -> list of covering facilities), facility_cover
            (facility -> list of coverable customers), and
            vehicle_capacity.
        rng : numpy.random.Generator
            Random number generator used when selecting a facility for each customer.
        print_info : bool, optional
            When True, prints a diagnostic message if no feasible assignment
            exists for a customer.

        Returns
        -------
        facility_customer_cover : dict mapping int -> list of int, or None
            Maps each facility to the list of customers assigned to it.
            None on failure.
        opened_facilities : set of int, or None
            Facilities that received at least one customer assignment.
            None on failure.
        facility_demand : dict mapping int -> float, or None
            Total demand assigned to each facility.
            None on failure.
        """

        # 1. Initialize
        # 1.1 Effective facility capacity is the tighter of facility capacity and vehicle capacity
        facility_capacity = {j: min(data.facility_dict[j]["Capacity"], data.vehicle_capacity)
                             for j in data.facility_list}
        cust_demand = {c: data.customer_dict[c]["Demand"] for c in data.customer_list}

        # 1.2 Track assignment state
        assigned_customers = set()
        opened_facilities = set()
        facility_demand = {j: 0 for j in data.facility_list}   # Accumulated demand per facility
        facility_customer_cover = {j: [] for j in data.facility_list}  # Customers assigned to each facility

        # 1.3 num_cust_assignments[c] = number of not-yet-checked facilities that can cover customer c
        # Initialized sorted ascending so the customer with fewest options is processed first
        num_cust_assignments = dict(sorted(
            [(c, len([j for j in cover if j not in opened_facilities]))
             for c, cover in data.coverings_json.items()
             if c not in assigned_customers],
            key=lambda x: int(x[1]),
        ))

        # 2. Iteratively assign customers to facilities until all are assigned
        while num_cust_assignments:

            # 2.1 Pick the first customer in num_cust_assignments (fewest remaining options at initialization;
            # order is maintained cheaply without re-sorting after each iteration)
            c = next(iter(num_cust_assignments))

            # 2.2 Find feasible facilities for customer c
            # A facility is only feasible when its current demand is zero: once any demand has been
            # accumulated, the filling loop below (step 2.5) will have already exhausted its capacity
            feasible_facilities = [j for j in data.coverings_json[c] if facility_demand[j] == 0]
            if not feasible_facilities:
                if print_info:
                    print(f"No feasible solution available: customer {c} has no remaining facilities")
                return None, None, None

            # 2.3 Select a facility uniformly at random from the feasible candidates
            j = rng.choice(feasible_facilities)

            # 2.4 Collect all not-yet-assigned customers coverable by j, sorted by their remaining options
            # (fewest options first, to protect the most constrained customers)
            sorted_cust = sorted(
                [(c2, num_cust_assignments[c2]) for c2 in data.facility_cover[j]
                 if c2 not in assigned_customers],
                key=lambda x: int(x[1]),
            )
            not_j_assigned = []   # Customers coverable by j but excluded due to capacity

            # 2.5 Pack as many customers into facility j as its capacity allows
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

            # 2.6 Open facility j only if at least one customer was assigned to it
            if facility_demand[j] > 0:
                opened_facilities.add(j)

            # 2.7 Update the remaining-option count for customers that were not assigned to j
            for c2 in not_j_assigned:
                if num_cust_assignments[c2] > 1:
                    # c2 still has other candidate facilities; decrement its counter
                    num_cust_assignments[c2] -= 1
                else:
                    # c2 has no remaining candidate facilities and cannot be covered
                    return None, None, None

        return facility_customer_cover, opened_facilities, facility_demand

    @staticmethod
    def alternative_depot_route_construction(data, dm, cm, rng, ccc,
                                             facility_customer_cover: dict,
                                             opened_facilities: set,
                                             facility_demand: dict,
                                             print_info: bool):
        """Construct vehicle routes for the set of opened facilities.

        Routes are built one at a time. Each iteration seeds a new route with
        a randomly chosen unassigned facility, assigns it to the nearest
        feasible depot, and then greedily extends the route with additional
        facilities using a cheapest-insertion criterion. The insertion costs
        are maintained in a lazy-deletion min-heap: after each insertion the
        heap is repopulated with updated costs for all remaining facilities,
        and stale entries are discarded on pop via a version counter.

        Parameters
        ----------
        data : instance data object
            Must expose depot_list, depot_dict, vehicle_capacity,
            vehicle_number, cost_json, p, q,
            covering_cost_json, distance_json, has_distance_data,
            and customer_dict.
        dm : array-like or None
            Distance matrix. When None, cm is used for distance.
        cm : array-like
            Cost matrix.
        ccc : dict
            Customer covering costs per (customer, facility) pair.
        rng : numpy.random.Generator
            Random number generator used to select the seed facility for each
            new route.
        facility_customer_cover : dict mapping int -> list of int
            Output of fctn assign_customers_heuristic; customers assigned
            to each facility.
        opened_facilities : set of int
            Facilities that must be routed.
        facility_demand : dict mapping int -> float
            Demand of each facility (sum of demands of its assigned customers).
        print_info : bool
            When True, prints diagnostic messages when construction fails.

        Returns
        -------
        route_sol : CoveringRoutePool or None
            Complete feasible solution, or None if construction failed.
        """

        # 1. Initialize
        depot_capacity = {d: data.depot_dict[d]["Capacity"] for d in data.depot_list}
        v_cap = data.vehicle_capacity
        v_num = data.vehicle_number
        distmat = cm if dm is None else dm   # Distance matrix used for all insertion cost computations

        # 1.1 Route and depot tracking state
        assigned_facilities = set()          # Facilities that have been assigned to a route
        assigned_vehicles = 0                # Number of routes committed so far
        routes = {idx: [] for idx in range(v_num)}  # route index -> node sequence
        opened_depots = set()                # Depots that have at least one route assigned
        depot_demand = {d: 0 for d in data.depot_list}  # Cumulative demand served by routes from each depot
        not_assigned_facilities = list(opened_facilities)   # Facilities still waiting to be routed

        # 2. Build one route per iteration until all facilities are assigned
        while not_assigned_facilities:

            # 2.1 Seed the new route with a random unassigned facility and find its nearest feasible depot
            j = rng.choice(not_assigned_facilities)
            feasible_depots = sorted(
                [(d, data.cost_json[d, j]) for d in data.depot_list
                 if depot_demand[d] + facility_demand[j] <= depot_capacity[d]],
                key=lambda x: x[1],
            )
            if not feasible_depots:
                if print_info:
                    print(f"No feasible depot for facility {j}")
                return None
            d = feasible_depots[0][0]   # Nearest feasible depot for facility j

            # 2.2 Ensure at least one vehicle is still available
            if v_num - assigned_vehicles < 1:
                if print_info:
                    print("All vehicles used up.")
                return None

            # 2.3 Initialize state for the new route
            new_vehicle_route = [d, d]    # Route node sequence; starts and ends at depot d
            new_vehicle_capacity = v_cap  # Remaining vehicle capacity
            distance = 0                  # Accumulated route travel distance
            facil_cnt = 0                 # Number of facilities inserted so far

            # 2.4 Build a lazy-deletion min-heap of (insertion_cost, facility, version) triples
            # current_best[f] = (cost, version) stores the most recent valid heap entry per facility;
            # entries with a mismatched version are treated as stale and skipped on pop
            heap = []
            route_version = 0      # Incremented after each insertion to invalidate prior heap entries
            current_best = {}

            # 2.4.1 Populate the heap with the initial round-trip cost from depot d to each facility
            for f in opened_facilities.difference(assigned_facilities):
                cost = 2 * distmat[d, f]
                current_best[f] = (cost, route_version)
                heapq.heappush(heap, (cost, f, route_version))

            # 2.4.2 Greedily insert facilities into the route in order of cheapest insertion cost
            while heap:
                cost, f, version = heapq.heappop(heap)

                # 2.4.3 Discard stale heap entries (facility already assigned or cost outdated)
                if (f in assigned_facilities
                        or current_best.get(f) != (cost, version)
                        or version != route_version):
                    continue

                # 2.4.4 Skip if vehicle capacity or depot capacity would be exceeded
                if facility_demand[f] > min(new_vehicle_capacity,
                                            depot_capacity[d] - depot_demand[d]):
                    continue

                # 2.4.5 Skip if the maximum facility count per route would be exceeded
                if facil_cnt >= data.p:
                    continue

                # 2.4.6 Find the cheapest insertion position for f in the current route
                best_ins = None
                for idx in range(1, len(new_vehicle_route)):
                    ins_delta = (- distmat[new_vehicle_route[idx - 1], new_vehicle_route[idx]]
                                 + distmat[new_vehicle_route[idx - 1], f]
                                 + distmat[f, new_vehicle_route[idx]])
                    if best_ins is None or ins_delta < best_ins[1]:
                        best_ins = (idx, ins_delta)

                # 2.4.7 Skip if inserting f would violate the maximum route distance q
                insertion_idx, ins_delta = best_ins
                if distance + ins_delta > data.q:
                    continue

                # 2.4.8 Commit the insertion: update route and all tracking variables
                new_vehicle_route.insert(insertion_idx, f)
                new_vehicle_capacity -= facility_demand[f]
                facil_cnt += 1
                distance += ins_delta
                assigned_facilities.add(f)
                depot_demand[d] += facility_demand[f]
                not_assigned_facilities.remove(f)
                current_best.pop(f, None)   # Invalidate this facility's heap entry

                # 2.4.9 Increment the route version and recompute insertion costs for all
                # remaining facilities so the heap reflects the updated route
                route_version += 1
                for f2 in opened_facilities.difference(assigned_facilities):
                    best_cost2 = min(
                        - distmat[new_vehicle_route[idx2 - 1], new_vehicle_route[idx2]]
                        + distmat[new_vehicle_route[idx2 - 1], f2]
                        + distmat[f2, new_vehicle_route[idx2]]
                        for idx2 in range(1, len(new_vehicle_route))
                    )
                    current_best[f2] = (best_cost2, route_version)
                    heapq.heappush(heap, (best_cost2, f2, route_version))

            # 2.5 Commit the completed route
            if depot_demand[d] > 0:
                opened_depots.add(d)
                r_demand = v_cap - new_vehicle_capacity   # Demand served by this route
                # Skip if no facility was actually inserted (heap was empty or all insertions
                # were infeasible): the route is empty and should not be recorded
                if r_demand == 0:
                    continue
                routes[assigned_vehicles] = new_vehicle_route
                assigned_vehicles += 1

        # 2.6 Assign leftover empty route slots to a random opened depot
        for r, route in routes.items():
            if not route:
                dep = rng.choice(list(opened_depots))
                routes[r] = [dep, dep]

        # 2.7 Build and return the final CoveringRoutePool solution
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
                cm = cm,
                dm = dm,
                ccc = ccc
            ))

        if print_info:
            print(f"Constructed solution with cost: {route_sol.cost}")

        return route_sol

    @staticmethod
    def apply_constructive_heuristic(data, dm, cm, ccc, rng, print_info=False):
        """Run both construction phases and return the resulting solution.

        Calls fctn assign_customers_heuristic followed by
        fctn alternative_depot_route_construction. Returns a sentinel
        value of 0 (rather than None) on failure so that the caller
        can distinguish a failed run from an uninitialised variable.

        Parameters
        ----------
        data : instance data object
            Passed through to both sub-methods unchanged.
        dm : array-like or None
            Distance matrix. When None, cm is used for both cost and distance.
        cm : array-like
            Cost matrix.
        ccc : dict
            Customer covering costs per (customer, facility) pair.
        rng : numpy.random.Generator
            Random number generator; a different seed produces a different
            solution, enabling multi-start restarts in the AVNS.
        print_info : bool, optional
            When True, diagnostic messages are printed on failure.

        Returns
        -------
        route_sol : CoveringRoutePool or int
            The constructed solution, or 0 if either phase failed.
        solution_hash : int or None
            Unique identifier of the solution (via
            CoveringRoutePool.unique_identifier()), or None on
            failure.
        """

        # 1. Assign customers to facilities
        facility_customer_cover, opened_facilities, facility_demand = (
            ConstructiveHeuristic.assign_customers_heuristic(data, rng, print_info=print_info)
        )
        if facility_customer_cover is None:
            return 0

        # 2. Construct routes for the opened facilities
        route_sol = ConstructiveHeuristic.alternative_depot_route_construction(
            data, dm, cm, rng, ccc,
            facility_customer_cover, opened_facilities, facility_demand,
            print_info=print_info,
        )
        if route_sol is None:
            return 0

        return route_sol


def construct_initial_solution(data_instance, dm, cm, ccc, construction_heur_iter_cnt, rng):
    '''Call constructive_heuristic.apply_constructive_heuristic to construct initial solution.
    Parameters
    ----------

    Returns
    -------
    best_sol None
       Best (cost-wise) solution found during all trials; None if no solution was found
    '''


    print("Constructing initial solution...")
    # 1. Call construction heuristic multiple times
    while True:
        sol_obj = {}
        for i in range(construction_heur_iter_cnt):
            route_sol = ConstructiveHeuristic.apply_constructive_heuristic(data_instance, dm, cm, ccc, rng)
            if route_sol != 0:
                sol_obj[route_sol.cost] = route_sol


        # 2. Get best solution w.r.t objective function value and return it
        if len(sol_obj) > 0:
            best_sol = sorted(sol_obj.items(), key=lambda x: x[0])[0][1]
            best_sol.cost = min(sol_obj)  # remember solution cost
            return best_sol
        # 3. If no solution was found: return None tuple
        else:
            return None
