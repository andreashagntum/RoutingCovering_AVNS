"""Classes for routes with customer covering information for the CTLRP.

This module defines two main data structures:
  - CoveringRoute: Represents a single vehicle route with customer coverings
  - CoveringRoutePool: Manages a collection of CoveringRoute objects

Each CoveringRoute stores its vehicle tour (node sequence), the customer
assignments to each facility on the route, and all relevant metrics (cost,
distance, routing cost, covering cost, vehicle load).
"""

from collections import defaultdict
from avns.utils.route_util import route_objf, route_objf_only_routing


# ---------------------------------------------------------------------------
# Single route class
# ---------------------------------------------------------------------------

class CoveringRoute:
    """A single vehicle route with customer-to-facility covering assignments.

    Stores a tour (sequence of depot and facility nodes), the assignment of
    customers to each facility on the tour, and all metrics needed for
    solution evaluation and constraint checking.

    Parameters
    ----------
    tour : list of int
        Route node sequence [depot, facility_1, ..., facility_k, depot].
    coverings : dict mapping int -> set of int
        For each facility f in tour[1:-1], coverings[f] = set of customers
        assigned to f.
    cost_json : dict, optional
        Cost data (not used directly by this class).
    facility_list : list of int, optional
        List of all facility indices (used in _compute_visits).
    customer_dict : dict, optional
        Mapping from customer ID to customer attributes (used in _compute_load).
    covering_cost_json : dict, optional
        Covering costs per customer (not used directly).
    distance_json : dict, optional
        Distance data (not used directly).
    has_distance_data : bool, optional
        Whether distance matrix differs from cost matrix.
    dm : 2D array-like or None
        Distance matrix for computing route distance.
    cm : 2D array-like
        Cost matrix for computing route cost.
    ccc : float or dict
        Covering cost coefficient(s).
    """

    def __init__(self, tour, coverings, cost_json, facility_list, customer_dict,
                 covering_cost_json, distance_json, has_distance_data, dm, cm, ccc):
        # 1. Store tour and coverings
        self.tour = tour
        self.coverings = coverings

        # 2. Compute canonical forms for consistent comparison and hashing
        self.canonical_tour = self._canonical_tour()
        self.canonical_coverings = self._canonical_coverings()
        self.hash = self.unique_identifier()

        # 3. Extract route structure information
        self.visits = self._compute_visits(facility_list)
        self.covered_customers = self._covered_customers()
        self.start = self.tour[0]

        # 4. Compute route costs
        self.cost = route_objf(self.tour, cm, self.coverings, ccc)
        self.routing_cost = route_objf_only_routing(self.tour, cm)
        self.covering_cost = self.cost - self.routing_cost

        # 5. Compute vehicle load (total demand of assigned customers)
        self.load = self._compute_load(customer_dict)

        # 6. Compute route distance
        self.has_distance_data = has_distance_data
        if has_distance_data:
            self.distance = route_objf_only_routing(self.tour, dm)
        else:
            # 7. When no independent distance data, distance equals cost
            self.distance = self.cost

    def __str__(self):
        """Return a human-readable string representation of the route."""
        s = ("Route:\t\t" + "".join([f"{i} -> " for i in self.tour]).rstrip(" -> ")
             + (f"\nCoverings:\t{self.coverings}\nLoad:\t\t{self.load}"
                f"\nCost:\t\t{self.cost}\nRouting Cost:\t\t{self.routing_cost}"
                f"\nCovering Cost:\t\t{self.covering_cost}\nDistance:\t{self.distance}"))
        return s

    def __len__(self):
        """Return the length of the tour (number of nodes)."""
        return len(self.tour)

    def __getitem__(self, k):
        """Return the k-th node in the tour.

        Parameters
        ----------
        k : int
            Index into tour.

        Returns
        -------
        int
            Node ID at position k.
        """
        if k <= len(self.tour) - 1:
            return self.tour[k]

    def __eq__(self, other):
        """Check if two routes are equivalent.

        Compares cost, depot, tour sequence (or its reverse), and coverings.

        Parameters
        ----------
        other : CoveringRoute
            Route to compare against.

        Returns
        -------
        bool
            True if routes are equivalent, False otherwise.
        """
        # 1. Compare costs and start depot
        if self.cost == other.cost:
            if self.start == other.start:
                # 2. Compare tours (allowing for reversed tours)
                if self.tour == other.tour or self.tour == other.tour[::-1]:
                    # 3. Compare covering assignments
                    if set(self.coverings) == set(other.coverings):
                        return True
        return False

    def __ge__(self, other):
        """Check if this route dominates another (same tour, at least equal coverings).

        Parameters
        ----------
        other : CoveringRoute
            Route to compare against.

        Returns
        -------
        bool
            True if self covers all customers that other covers, False otherwise.
        """
        # 1. Compare costs and start depot
        if self.cost == other.cost:
            if self.start == other.start:
                # 2. Same tour
                if self.tour == other.tour:
                    # 3. Check if self covers at least the customers that other covers
                    for f in self.visits:
                        if not other.coverings[f].issubset(self.coverings[f]):
                            return False
                    return True
        return False

    def _canonical_tour(self):
        """Return tour in canonical form for consistent comparison.

        Reverses the tour if the first visited facility has a higher index
        than the last visited facility, ensuring a canonical representation
        independent of traversal direction.

        Returns
        -------
        list
            The tour or its reverse, whichever is lexicographically smaller.
        """
        # 1. Compute reversed tour
        rev = self.tour[::-1]

        # 2. Return canonical ordering
        return self.tour if self.tour <= rev else rev

    def _canonical_coverings(self):
        """Return coverings in canonical form for hashing.

        Converts the coverings dict to a sorted tuple representation so it
        can be hashed consistently.

        Returns
        -------
        tuple
            Sorted tuple of (facility, sorted_customers) pairs.
        """
        # 1. Convert coverings dict to sorted tuple (key, sorted_values)
        return tuple(sorted((k, tuple(v)) for k, v in self.coverings.items()))

    def unique_identifier(self):
        """Compute a unique hash identifier for the route.

        Returns
        -------
        int
            Hash combining canonical tour and canonical coverings.
        """
        # 1. Hash canonical tour and coverings together
        return hash((tuple(self.canonical_tour), self.canonical_coverings))

    def safe_copy(self, cost_json, facility_list, customer_dict, covering_cost_json,
                  distance_json, dm, cm, ccc):
        """Create a deep copy of this route.

        More runtime-efficient than deepcopy while maintaining proper isolation
        of all mutable attributes.

        Parameters
        ----------
        cost_json, facility_list, customer_dict, covering_cost_json, distance_json : various
            Same parameters as __init__, passed unchanged.
        dm, cm, ccc : various
            Same parameters as __init__, passed unchanged.

        Returns
        -------
        CoveringRoute
            A new independent copy of this route.
        """
        # 1. Deep copy tour and coverings
        tour = self.tour.copy()
        coverings = {}
        for f in self.coverings:
            coverings[f] = self.coverings[f].copy()

        # 2. Create new route object
        route = CoveringRoute(tour, coverings, cost_json, facility_list, customer_dict,
                             covering_cost_json, distance_json, self.has_distance_data,
                             dm, cm, ccc)

        # 3. Copy all computed attributes from original
        route.canonical_tour = route._canonical_tour()
        route.canonical_coverings = route._canonical_coverings()
        route.hash = self.hash
        route.visits = self.visits.copy()
        route.covered_customers = self.covered_customers.copy()
        route.cost = self.cost
        route.routing_cost = self.routing_cost
        route.covering_cost = self.covering_cost
        route.load = self.load
        route.start = self.start

        return route

    def _compute_visits(self, facility_list: list):
        """Extract visited facilities from tour.

        Parameters
        ----------
        facility_list : list of int
            List of all facility IDs.

        Returns
        -------
        list of int
            Facilities in tour[1:-1] that belong to facility_list.
        """
        # 1. Filter tour to keep only facilities
        return [j for j in self.tour if j in facility_list]

    def _covered_customers(self):
        """Collect all customers covered by facilities on this route.

        Returns
        -------
        list of int
            All customers assigned to any facility on the route.
        """
        # 1. Flatten customer assignments across all visited facilities
        return [i for j in self.visits for i in self.coverings[j]]

    def _compute_load(self, customer_dict: dict):
        """Compute total vehicle load (sum of assigned customer demands).

        Parameters
        ----------
        customer_dict : dict
            Mapping from customer ID to customer attributes (must include "Demand").

        Returns
        -------
        float
            Sum of demands of all customers assigned to facilities on this route.
        """
        # 1. Sum demands of all covered customers
        return sum([sum([customer_dict[c]["Demand"] for c in cov])
                   for cov in self.coverings.values()])

    def _compute_used_edges(self):
        """Compute the edges traversed by the route.

        Returns
        -------
        list of tuple
            List of (from_node, to_node) pairs representing tour edges.
        """
        # 1. Extract consecutive node pairs
        return [(self.tour[i], self.tour[i + 1]) for i in range(len(self.tour) - 1)]

    def _compute_distance(self, distance_json: dict):
        """Compute route distance from distance matrix.

        Parameters
        ----------
        distance_json : dict
            Mapping from edge (i, j) to distance.

        Returns
        -------
        float
            Sum of distances along all tour edges.
        """
        # 1. Sum distances of all used edges
        distance_edges = sum([distance_json[edge] for edge in self._compute_used_edges()])
        return distance_edges


# ---------------------------------------------------------------------------
# Route pool class
# ---------------------------------------------------------------------------

class CoveringRoutePool:
    """A collection of CoveringRoute objects representing a complete solution.

    Manages multiple routes, tracks depot demands, and provides solution-level
    metrics and validation. Deprecation note: Some methods are obsolete and
    not compatible with current codebase (marked as deprecated).

    Attributes
    ----------
    routes : dict mapping int -> CoveringRoute
        Routes indexed by ID.
    coverings : dict mapping int -> set of int
        Merged customer coverings: coverings[f] = set of customers assigned to f.
    demand_per_depot : defaultdict(int)
        Total demand served from each depot.
    cost : float or None
        Total solution cost.
    hash : int or None
        Unique solution identifier.
    """

    def __init__(self):
        # 1. Initialize route storage
        self.routes = {}
        self.coverings = {}

        # 2. Initialize demand tracking per depot
        self.demand_per_depot = defaultdict(int)

        # 3. Initialize solution-level metrics
        self.cost = None
        self.hash = None

    def __len__(self):
        """Return the number of routes in the pool."""
        return len(self.indices)

    def __str__(self):
        """Return string representation of all routes in the pool."""
        s = ""
        for k in self.routes.keys():
            s += f"{k}\n" + self.routes[k].__str__() + "\n"
        return s.rstrip("\n")

    def __getitem__(self, k):
        """Return the route with index k.

        Parameters
        ----------
        k : int
            Route index.

        Returns
        -------
        CoveringRoute or None
            Route at index k, or None if not found.
        """
        # 1. Retrieve route by index
        if k in self.routes.keys():
            return self.routes[k]

    @property
    def indices(self):
        """Return list of all route indices."""
        return list(self.routes.keys())

    def unique_identifier(self):
        """Compute a unique hash for the complete solution.

        Returns
        -------
        int
            Hash combining all route hashes.
        """
        # 1. Hash sorted list of route identifiers
        ids = sorted(r.hash for r in self.routes.values())
        return hash(tuple(ids))

    def add_route(self, route: CoveringRoute):
        """Add a new route to the pool.

        Updates all solution-level metrics (cost, demand tracking, hash).

        Parameters
        ----------
        route : CoveringRoute
            Route to add to the pool.
        """
        # 1. Assign index to new route
        if len(self.routes) > 0:
            index = max(self.routes.keys()) + 1
        else:
            index = 0

        # 2. Store route
        self.routes[index] = route

        # 3. Merge route coverings into pool-level coverings
        for f in route.tour[1:-1]:
            self.coverings[f] = route.coverings[f]

        # 4. Update depot demand
        self.demand_per_depot[route.tour[0]] += route.load

        # 5. Recompute solution cost and hash
        self.cost = self.compute_sol_cost()
        self.hash = self.unique_identifier()

    def safe_copy(self, cost_json, facility_list, customer_dict, covering_cost_json,
                  distance_json, dm, cm, ccc):
        """Create a deep copy of this route pool.

        More runtime-efficient than deepcopy while maintaining proper isolation
        of all mutable attributes.

        Parameters
        ----------
        cost_json, facility_list, customer_dict, covering_cost_json, distance_json : various
            Same parameters as CoveringRoute, passed through to route copies.
        dm, cm, ccc : various
            Same parameters as CoveringRoute, passed through to route copies.

        Returns
        -------
        CoveringRoutePool
            A new independent copy of this pool and all its routes.
        """
        # 1. Create new pool
        new_pool = CoveringRoutePool()

        # 2. Deep copy all routes using each route's safe_copy method
        for idx, route in self.routes.items():
            new_route = route.safe_copy(cost_json, facility_list, customer_dict,
                                       covering_cost_json, distance_json, dm, cm, ccc)
            new_pool.routes[idx] = new_route

        # 3. Deep copy coverings dictionary
        new_pool.coverings = {f: c_set.copy() for f, c_set in self.coverings.items()}

        # 4. Copy demand tracking
        new_pool.demand_per_depot = defaultdict(int, self.demand_per_depot.copy())

        # 5. Copy solution metrics
        new_pool.cost = self.cost
        new_pool.hash = self.hash

        return new_pool

    def compute_sol_cost(self):
        """Compute total cost of all routes in the pool.

        Returns
        -------
        float
            Sum of costs of all routes.
        """
        # 1. Sum route costs
        cost = sum([route.cost for route in self.routes.values()])
        return cost

    def compute_assignment_demand(self, data):
        """Extract facility-customer assignments and compute demand dict.

        Computes facility-customer coverings, depot-facility assignments, and
        a demand array indexed by facility/depot ID.

        Parameters
        ----------
        data : instance data object
            Must expose depot_number, depot_list, facility_list, customer_dict.

        Returns
        -------
        tuple
            (fca, dfa, opened_facilities, opened_depots, demand_array) where:
            - fca (dict): facility -> set of customers assigned to it.
            - dfa (dict): depot -> set of facilities served from it.
            - opened_facilities (list): facilities with >= 1 customer.
            - opened_depots (list): depots with >= 1 route.
            - demand_array (list): demand at each node [0, depot_demands..., facility_demands...].
        """
        # 1. Initialize assignment dictionaries
        fca = {}  # facility customer assignment
        dfa = {}  # depot facility assignment

        # 2. Iterate through routes and extract coverings and depot assignments
        for route in self.routes.values():
            if route.start not in dfa:
                dfa[route.start] = set()
            for f in route.coverings:
                fca[f] = route.coverings[f]
                dfa[route.start].add(f)

        # 3. Identify opened facilities and depots
        of = sorted(list(fca.keys()))
        od = sorted(list(dfa.keys()))

        # 4. Compute facility demands (sum of customer demands assigned to each facility)
        facil_demand = [sum(data.customer_dict[c]["Demand"] for c in fca[j]) if j in of else 0
                       for j in data.facility_list]

        # 5. Compute depot demands (sum of facility demands served from each depot)
        depot_demand = [sum(facil_demand[j - data.depot_number - 1] for j in dfa[d]) if d in od else 0
                       for d in data.depot_list]

        # 6. Combine into single demand array indexed by node ID
        d = [0] + depot_demand + facil_demand

        return fca, dfa, of, od, d

    def validateCorrectness(self, cc, cd, node_cap, v_cap, indices):
        """Validate solution feasibility across all constraints.

        Performs comprehensive checks:
        - Each customer is assigned to exactly one feasible facility
        - All assigned facilities are visited in some route
        - All visited facilities cover at least one customer
        - Facility, depot, and vehicle capacities are satisfied
        - No facility appears in multiple routes

        Deprecation note: This method is partially obsolete. Use the standalone
        print_correct_implicit_computation_check function instead for better
        diagnostics and cleaner error reporting.

        Parameters
        ----------
        cc : dict
            Customer coverage: cc[c] = set of facilities that can cover customer c.
        cd : array-like
            Customer demands: cd[c] = demand of customer c.
        node_cap : dict
            Node capacity limits: node_cap[node] = capacity.
        v_cap : float
            Vehicle capacity limit.
        indices : dict
            Problem structure with keys: 'c' (customers), 'd' (depots), 'f' (facilities).

        Returns
        -------
        tuple
            (error_found, error_log) where:
            - error_found (bool): True if any feasibility violation detected.
            - error_log (str): Multi-line string documenting all violations found.
        """
        error_found = False
        error_string = ""

        # 1. Check 1: customers are covered by exactly one suitable facility
        # 1.1 According to pool-level coverings
        covered_customers = []
        for f in self.coverings:
            for c in self.coverings[f]:
                if f not in cc[c]:
                    error_found = True
                    error_string += f"Customer {c} covered by unsuitable facility {f}.\n"
                covered_customers.append(c)

        # 2. Verify all customers are covered
        if len(covered_customers) != len(indices["c"]):
            error_found = True
            error_string += (f"No. of covered customers ({len(covered_customers)}) != "
                           f"total customers ({len(indices['c'])})\n")

        # 3. Check 1.2 according to route-level coverings
        covered_customers = []
        for i in range(len(self.routes)):
            route = self.routes[i]
            for f in route.tour[1:-1]:
                # 4. Verify route contains covering information for facility
                if f not in route.coverings:
                    error_found = True
                    error_string += (f"Facility {f} in route {i} but no covering info present.\n")

                # 5. Verify each covered customer can be covered by this facility
                for c in route.coverings[f]:
                    if f not in cc[c]:
                        error_found = True
                        error_string += f"Customer {c} covered by unsuitable facility {f}.\n"
                    covered_customers.append(c)

        if len(covered_customers) != len(indices["c"]):
            error_found = True
            error_string += (f"Route-level: covered customers ({len(covered_customers)}) != "
                           f"total customers ({len(indices['c'])})\n")

        # 6. Check 2: facility is visited iff it covers at least one customer
        used_facils = []
        visited_facils = []

        for f in self.coverings:
            if len(self.coverings[f]) == 0:
                error_string += f"Facility {f} does not cover any customers\n"
            else:
                used_facils.append(f)

        for route in self.routes.values():
            visited_facils += route.tour[1:-1]

        # 7. Check for duplicate facility visits
        if len(visited_facils) != len(set(visited_facils)):
            error_string += f"Some facilities visited multiple times: {sorted(visited_facils)}\n"

        used_facils = set(used_facils)
        visited_facils = set(visited_facils)

        # 8. Check that all used facilities are visited
        if len(used_facils.difference(visited_facils)) > 0:
            error_string += (f"Facilities used but not visited: "
                           f"{used_facils.difference(visited_facils)}\n")

        # 9. Check that all visited facilities are used
        if len(visited_facils.difference(used_facils)) > 0:
            error_string += (f"Facilities visited but not used: "
                           f"{visited_facils.difference(used_facils)}\n")

        # 10. Check 3: facility capacities
        demand_per_route = {}
        for i in range(len(self.routes)):
            route = self.routes[i]
            demand_per_route[i] = 0
            for f in route.tour[1:-1]:
                covered_demand = sum([cd[c] for c in route.coverings[f]])
                demand_per_route[i] += covered_demand

                if covered_demand > node_cap[f]:
                    error_found = True
                    error_string += f"Facility {f} exceeds capacity: {covered_demand} > {node_cap[f]}\n"

        # 11. Check 4: depot capacities
        demand_per_depot = {d: 0 for d in indices["d"]}
        for i in range(len(self.routes)):
            depot = self.routes[i].tour[0]
            demand_per_depot[depot] += demand_per_route[i]

        for d in demand_per_depot:
            if demand_per_depot[d] > node_cap[d]:
                error_found = True
                error_string += f"Depot {d} exceeds capacity: {demand_per_depot[d]} > {node_cap[d]}\n"

        # 12. Check 5: vehicle capacities
        for i in range(len(self.routes)):
            if demand_per_route[i] > v_cap:
                error_found = True
                error_string += f"Route {i} exceeds vehicle capacity: {demand_per_route[i]} > {v_cap}\n"

        if error_found:
            print(error_string)

        return error_found, error_string