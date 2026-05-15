"""Data integration and standardization for problem instances.

This module provides classes for reading input data from CSV and JSON files
and converting them into a standardized format suitable for problem solving.

The primary workflow is:
  1. DataIntegration reads raw files (depots, facilities, customers, costs, etc.)
  2. Data objects (CSVData, JSONData) handle file I/O and format conversion
  3. InstanceData standardizes all data: converts string keys to integers,
     precomputes derived structures (facility_cover, neighbor relationships),
     and exposes complete problem specification via numpy arrays and dicts
"""

import os
import pandas as pd
import json
import numpy as np


# ---------------------------------------------------------------------------
# Abstract base classes for data sources
# ---------------------------------------------------------------------------

class Data:
    """Abstract base class for reading and converting data from files.

    Defines the interface for subclasses that handle different file formats
    (CSV, JSON, etc.). Subclasses must implement read() and to_normal_dict().
    """

    def __init__(self, name: str):
        # 1. Store data source name
        self.name = name


# ---------------------------------------------------------------------------
# CSV data source
# ---------------------------------------------------------------------------

class CSVData(Data):
    """Data source for reading CSV files.

    Parameters
    ----------
    name : str
        Name/identifier for this data source.
    path : str
        Absolute path to the CSV file.
    sep : str, optional
        Field separator character (default: ";").
    decimal : str, optional
        Decimal separator character (default: ",").
    """

    def __init__(self, name: str, path: str, sep: str = ";", decimal: str = ","):
        super().__init__(name)
        # 1. Store file path and format parameters
        self.path = path
        self.sep = sep
        self.decimal = decimal

    def read(self):
        """Read CSV file into a pandas DataFrame.

        Returns
        -------
        pandas.DataFrame
            Parsed DataFrame with rows and columns from CSV.
        """
        # 1. Read CSV with specified separators
        return pd.read_csv(self.path, sep=self.sep, decimal=self.decimal)

    def to_normal_dict(self):
        """Convert DataFrame to dictionary (list of dicts per column).

        Returns
        -------
        dict
            Each column becomes a key mapping to a dict of row values.
        """
        # 1. Convert DataFrame to dict format
        return self.read().to_dict()

    def to_index_dict(self, orient='index'):
        """Convert DataFrame to dictionary indexed by 'Name' column.

        Parameters
        ----------
        orient : str, optional
            Format of resulting dict values (default: 'index' = dict of dicts).

        Returns
        -------
        dict
            Maps row name (from 'Name' column) to dict of attributes.
        """
        # 1. Set 'Name' column as index and convert to dict
        return self.read().set_index("Name").to_dict(orient=orient)

    def to_records_dict(self):
        """Convert single-row DataFrame to a dictionary.

        Assumes the CSV contains exactly one data row. Raises IndexError if
        the file contains multiple rows.

        Returns
        -------
        dict
            Single dictionary with column names as keys and row values.
        """
        # 1. Extract first (and typically only) row as dict
        return self.read().to_dict(orient="records")[0]


# ---------------------------------------------------------------------------
# JSON data source
# ---------------------------------------------------------------------------

class JSONData(Data):
    """Data source for reading JSON files.

    Parameters
    ----------
    name : str
        Name/identifier for this data source.
    path : str
        Absolute path to the JSON file.
    """

    def __init__(self, name: str, path: str):
        super().__init__(name)
        # 1. Store file path
        self.path = path

    def read(self):
        """Read JSON file into a Python object.

        Returns
        -------
        dict or list
            Parsed JSON data structure.
        """
        # 1. Read and parse JSON file
        with open(self.path, "r") as f:
            return json.load(f)

    def to_normal_dict(self):
        """Return JSON data as-is (assumed to be dict).

        Returns
        -------
        dict
            Parsed JSON data.
        """
        # 1. Return parsed JSON directly
        return self.read()


# ---------------------------------------------------------------------------
# Data integration coordinator
# ---------------------------------------------------------------------------

class DataIntegration:
    """Orchestrates reading and combining data from multiple files.

    Reads raw CSV and JSON files (depots, facilities, customers, costs,
    distances, coverings, etc.) and passes them to InstanceData for
    standardization and preprocessing.

    Parameters
    ----------
    instance_name : str
        Name of the problem instance (used to construct file names).
    instance_path : str
        Directory path containing instance files.
    is_mctp_p : bool
        When True, sets q=inf in the resulting InstanceData (for m-CTP(p)
        variants where distance constraint is inactive).
    """

    def __init__(self, instance_name: str, instance_path: str, is_mctp_p: bool):
        # 1. Store instance identifier and configuration
        self._instance_name = instance_name
        self.is_mctp_p = is_mctp_p # if set to True, q value of instance will be set to inf

        # 2. Create data source objects for each input file type
        self._depot_data = CSVData("depot", os.path.join(instance_path, f"{instance_name}_depots.csv"))
        self._facility_data = CSVData("facility", os.path.join(instance_path, f"{instance_name}_facilities.csv"))
        self._general_data = CSVData("general", os.path.join(instance_path, f"{instance_name}_general.csv"))
        self._customer_data = CSVData("customer", os.path.join(instance_path, f"{instance_name}_customers.csv"))

        # 3. Distance data is optional; only read if file exists
        distance_file = os.path.join(instance_path, f"{instance_name}_distances.json")
        if not os.path.isfile(distance_file):
            self._distance_data = None
            self.has_distance_data = False
        else:
            self._distance_data = JSONData("distance", distance_file)
            self.has_distance_data = True

        # 4. Create data sources for costs and coverings
        self._cost_data = JSONData("cost", os.path.join(instance_path, f"{instance_name}_costs.json"))
        self._covering_data = JSONData("covering", os.path.join(instance_path, f"{instance_name}_coverings.json"))
        self._covering_cost_data = JSONData("covering_cost",
                                           os.path.join(instance_path, f"{instance_name}_covering_costs.json"))

    def integrate(self):
        """Read all data sources and combine into standardized format.

        Converts all CSV and JSON data to dicts, renormalizes string keys
        to tuple format, and derives facility_cover from coverings.

        Returns
        -------
        tuple
            (depot_dict, facility_dict, general_dict, customer_dict, cost_json,
             distance_json, coverings_json, facility_cover, covering_cost_json,
             has_distance_data, is_mctp_p)
        """
        # 1. Read and convert all data sources to dictionaries
        depot_dict = self._depot_data.to_index_dict()
        facility_dict = self._facility_data.to_index_dict()
        general_dict = self._general_data.to_records_dict()
        customer_dict = self._customer_data.to_index_dict()
        cost_json = self._cost_data.to_normal_dict()
        distance_json = self._distance_data.to_normal_dict() if self._distance_data is not None else None
        coverings_json = self._covering_data.to_normal_dict()
        covering_cost_json = self._covering_cost_data.to_normal_dict()

        # 2. Normalize keys: convert "facil_1, depot_1" strings to ("facil_1", "depot_1") tuples
        cost_json = dict([(tuple(k.split(", ")), v) for k, v in cost_json.items()])
        distance_json = (dict([(tuple(k.split(", ")), v) for k, v in distance_json.items()])
                        if distance_json is not None else None)
        covering_cost_json = dict([(tuple(k.split(", ")), v) for k, v in covering_cost_json.items()])

        # 3. Derive facility_cover: maps facility -> customers it can cover
        facility_cover = dict(
            (j, [i for i in customer_dict.keys() if j in coverings_json[i]])
            for j in facility_dict.keys()
        )

        return (depot_dict, facility_dict, general_dict, customer_dict, cost_json, distance_json,
                coverings_json, facility_cover, covering_cost_json, self.has_distance_data, self.is_mctp_p)


# ---------------------------------------------------------------------------
# Standardized instance data
# ---------------------------------------------------------------------------

class InstanceData:
    """Problem instance in standardized format with derived data structures.

    Consolidates all problem data (depots, facilities, customers, costs,
    constraints). Converts string keys to integers, precomputes derived
    structures (facility coverage, neighbor relationships), and exposes
    data via numpy arrays for fast constraint checking and move evaluation.

    Parameters
    ----------
    depot_dict : dict
        Maps depot ID -> {attributes: "Capacity", "Cost", ...}.
    facility_dict : dict
        Maps facility ID -> {attributes: "Capacity", ...}.
    general_dict : dict
        Global parameters: "No. of vehicles", "Vehicle Capacity", "p", "q".
    customer_dict : dict
        Maps customer ID -> {"Demand": value, ...}.
    cost_json : dict
        Maps (from_node, to_node) -> cost.
    distance_json : dict or None
        Maps (from_node, to_node) -> distance; None if not available.
    coverings_json : dict
        Maps customer -> list of facilities that can cover it.
    facility_cover : dict
        Maps facility -> list of customers it can cover (derived).
    covering_cost_json : dict
        Maps (customer, facility) -> covering cost.
    has_distance_data : bool
        Whether distance_json differs from cost_json.
    is_mctp_p : bool
        When True, q will be set to inf (for m-CTP(p) variants).
    """

    def __init__(self, depot_dict: dict, facility_dict: dict, general_dict: dict,
                 customer_dict: dict, cost_json: dict, distance_json: dict, coverings_json: dict,
                 facility_cover: dict, covering_cost_json: dict, has_distance_data: bool, is_mctp_p: bool):
        # 1. Store input data structures directly
        self.depot_dict = depot_dict
        self.facility_dict = facility_dict
        self.general_dict = general_dict
        self.customer_dict = customer_dict
        self.cost_json = cost_json
        self.distance_json = distance_json
        self.coverings_json = coverings_json
        self.covering_cost_json = covering_cost_json
        self.facility_cover = facility_cover
        self.has_distance_data = has_distance_data

        # 2. Initialize mapping between string names and integer IDs
        self.name_map = {}
        self.name_map_inverse = {}

        # 3. Precompute minimum covering cost for each customer
        covering_costs_per_cust = {cust: [] for cust in self.coverings_json}
        for (cust, facil) in self.covering_cost_json:
            covering_costs_per_cust[cust].append(self.covering_cost_json[(cust, facil)])
        self.min_covering_cost_json = {
            cust: min(covering_costs_per_cust[cust]) for cust in covering_costs_per_cust
        }

        # 4. Convert all string keys to integers
        self.change_str_to_int_keys()

        # 5. Precompute customer reassignment deltas (cost change when moving customer from one facility to another)
        self.customer_reassignment_delta = {cust: {} for cust in self.coverings_json}
        for cust in self.coverings_json:
            for facil_from in self.coverings_json[cust]:
                for facil_to in self.coverings_json[cust]:
                    # 6. Skip if already computed (symmetric computation)
                    if (facil_from, facil_to) in self.customer_reassignment_delta[cust]:
                        continue
                    # 7. Store delta (covering cost at new facility minus cost at old facility)
                    self.customer_reassignment_delta[cust][facil_from, facil_to] = (
                        self.covering_cost_json[cust, facil_to] - self.covering_cost_json[cust, facil_from]
                    )

        # 8. Extract and store list views of all entity types
        self.depot_list = list(self.depot_dict.keys())
        self.facility_list = list(self.facility_dict.keys())
        self.customer_list = list(self.customer_dict.keys())

        # 9. Store counts
        self.depot_number = len(self.depot_dict.keys())
        self.facility_number = len(self.facility_dict.keys())
        self.customer_number = len(self.customer_dict.keys())

        # 10. Extract global problem parameters
        self.vehicle_number = int(self.general_dict['No. of vehicles'])
        self.vehicle_capacity = self.general_dict['Vehicle Capacity']
        self.p = np.inf if str(self.general_dict["p"]) == "inf" else int(self.general_dict["p"])
        # 11. Override q if this is an m-CTP(p) instance
        self.q = (np.inf if is_mctp_p else
                 (np.inf if str(self.general_dict["q"]) == "inf" else float(self.general_dict["q"])))

        # 12. Track original facilities (useful when facility copies exist)
        if "ClearName" not in self.facility_dict[list(self.facility_dict.keys())[0]]:
            # 13. No facility copies: each facility is its own "original"
            self.original_facil_idxs = {idx: idx for idx in self.facility_dict}
        else:
            # 14. Facility copies exist: map each copy to its original facility ID
            self.original_facil_idxs = {}
            idx_per_clearname = {}
            for idx in self.facility_dict:
                # 15. Original facilities always come first (assumption in data format)
                if not self.facility_dict[idx]["is_copy"]:
                    idx_per_clearname[self.facility_dict[idx]["ClearName"]] = idx
                self.original_facil_idxs[idx] = idx_per_clearname[self.facility_dict[idx]["ClearName"]]

    def __str__(self):
        """Return a human-readable summary of the instance.

        Returns
        -------
        str
            Multi-line summary with entity counts, demands, and capacities.
        """
        # 1. Compute summary statistics
        avg_coverings = round(
            sum([len(c) for c in self.coverings_json.values()]) / self.customer_number, 2)
        total_demand = sum([self.customer_dict[c]['Demand'] for c in self.customer_list])
        avg_depot_cap = round(
            sum([self.depot_dict[d]['Capacity'] for d in self.depot_list]) / self.depot_number)

        # 2. Format summary string
        s = (f"#Vehicles:\t\t{self.vehicle_number}\n"
             f"#Depots:\t\t{self.depot_number}\n"
             f"#Facilities:\t\t{self.facility_number}\n"
             f"#Customers:\t\t{self.customer_number}\n"
             f"#Avg coverings:\t\t{avg_coverings}\n"
             f"Total demand:\t\t{total_demand}\n"
             f"Avg depot cap:\t\t{avg_depot_cap}")
        return s

    def change_str_to_int_keys(self):
        """Convert all string entity keys to integers for efficient array indexing.

        Sequentially assigns integer IDs: depots (1 to D), facilities (D+1 to D+F),
        customers (D+F+1 to D+F+C). Updates all data structures accordingly.

        This normalization enables using integers as array indices in numpy matrices
        for O(1) lookups of costs, demands, and other attributes.
        """
        counter = 1

        # 1. Remap depot keys
        depot_str_key = list(self.depot_dict.keys())
        self.name_map.update({i + counter: depot_str_key[i] for i in range(len(depot_str_key))})
        self.depot_dict = {i + counter: self.depot_dict[depot_str_key[i]]
                          for i in range(len(depot_str_key))}
        counter += len(depot_str_key)

        # 2. Remap facility keys
        facility_str_key = list(self.facility_dict.keys())
        self.name_map.update({i + counter: facility_str_key[i] for i in range(len(facility_str_key))})
        self.facility_dict = {i + counter: self.facility_dict[facility_str_key[i]]
                             for i in range(len(facility_str_key))}
        counter += len(facility_str_key)

        # 3. Remap customer keys
        customer_str_key = list(self.customer_dict.keys())
        self.name_map.update({i + counter: customer_str_key[i] for i in range(len(customer_str_key))})
        self.customer_dict = {i + counter: self.customer_dict[customer_str_key[i]]
                             for i in range(len(customer_str_key))}

        # 4. Build inverse mapping (string -> int)
        self.name_map_inverse = {v: k for k, v in self.name_map.items()}

        # 5. Remap cost_json keys (node pair tuples)
        self.cost_json = {
            (self.name_map_inverse[k[0]], self.name_map_inverse[k[1]]): v
            for k, v in self.cost_json.items()
        }

        # 6. Remap distance_json keys (if available)
        self.distance_json = (
            {(self.name_map_inverse[k[0]], self.name_map_inverse[k[1]]): v
             for k, v in self.distance_json.items()}
            if self.distance_json is not None else None
        )

        # 7. Remap coverings_json (customer -> facilities)
        self.coverings_json = {
            self.name_map_inverse[k]: [self.name_map_inverse[f] for f in v]
            for k, v in self.coverings_json.items()
        }

        # 8. Remap covering_cost_json (customer, facility) pairs
        self.covering_cost_json = {
            (self.name_map_inverse[k[0]], self.name_map_inverse[k[1]]): v
            for k, v in self.covering_cost_json.items()
        }

        # 9. Remap min_covering_cost_json
        self.min_covering_cost_json = {
            self.name_map_inverse[k]: v for k, v in self.min_covering_cost_json.items()
        }

        # 10. Remap facility_cover (facility -> customers)
        self.facility_cover = {
            self.name_map_inverse[k]: [self.name_map_inverse[f] for f in v]
            for k, v in self.facility_cover.items()
        }

    def compute_distance_matrix_capacity_list(self):
        """Construct numpy arrays and derived structures for optimization.

        Synthesizes all problem data into dense numpy matrices and lists suitable
        for fast constraint checking and move evaluation. Includes:
        - Distance and cost matrices (dm, cm)
        - Depot opening costs (dc)
        - Covering costs (ccc, ccc_sorted)
        - Node capacities (node_cap)
        - Customer and facility relationships (cc, cd, fc)
        - Facility neighbor structures (fn, fnq)

        Also performs feasibility filtering: removes customer-facility pairs where
        the customer's single-unit demand exceeds facility capacity.

        Returns
        -------
        tuple
            (dm, cm, dc, ccc, ccc_sorted, node_cap, v_cap, ff, cc, cd, fc, fn, fnq)
            where:
            - dm : 2D array or None
              Distance matrix; dm[i, j] = distance from node i to j.
            - cm : 2D array
              Cost matrix; cm[i, j] = cost from node i to j.
            - dc : list
              Depot opening costs; index 0 unused, dc[d] = cost to open depot d.
            - ccc : 2D array
              Covering costs; ccc[c, f] = cost to cover customer c at facility f.
            - ccc_sorted : dict
              For each customer c, facilities sorted by covering cost (for greedy selection).
            - node_cap : list
              Node capacities; index 0 unused.
            - v_cap : float
              Vehicle capacity.
            - ff : set
              Forced facilities (customers with only one covering option).
            - cc : list
              Customer coverings; cc[c] = set of facilities that can cover c.
            - cd : list
              Customer demands; cd[c] = demand of customer c.
            - fc : list
              Facility coverings; fc[f] = set of customers f can cover (post-filtering).
            - fn : list
              Facility neighbors; fn[f] = set of facilities sharing >= 1 customer with f.
            - fnq : list
              Facility neighbor percentages; fnq[f][f2] = coverage overlap fraction.
        """
        dist_type = np.float64

        # 1. Initialize distance and cost matrices
        matrix_size = self.depot_number + self.facility_number + 1
        if self.distance_json is not None:
            dm = np.zeros((matrix_size, matrix_size), dist_type)
        else:
            dm = None
        cm = np.zeros((matrix_size, matrix_size), dist_type)

        # 2. Populate cost and distance matrices from input dicts
        for (i, j) in self.cost_json:
            if self.distance_json is not None:
                dm[i, j] = self.distance_json[i, j]
            cm[i, j] = self.cost_json[i, j]

        # 3. Build depot opening cost list
        dc = [0] + [self.depot_dict[d]["Cost"] for d in self.depot_list]

        # 4. Build covering cost matrix (3D-like, indexed by customer and facility)
        ccc_matrix_size = self.depot_number + self.facility_number + self.customer_number + 1
        ccc = np.zeros((ccc_matrix_size, ccc_matrix_size), dist_type)
        for cust, facil in self.covering_cost_json:
            ccc[cust, facil] = self.covering_cost_json[cust, facil]

        # 5. Precompute covering costs sorted by facility for each customer
        # This massive runtime improvement for greedy operators (e.g., greedyString)
        ccc_sorted = {}
        for c in self.coverings_json:
            ccc_sorted[c] = sorted(self.coverings_json[c], key=lambda x: ccc[c][x])

        # 6. Build capacity list: vehicles and facilities
        v_cap = self.vehicle_capacity
        facil_cap = [min(v_cap, self.facility_dict[j]["Capacity"]) for j in self.facility_list]
        depot_cap = [self.depot_dict[d]["Capacity"] for d in self.depot_list]
        node_cap = [0] + depot_cap + facil_cap

        # 7. Extract customer relationships and detect forced facilities
        ff = set()  # Forced facilities (customers with single covering option)
        cc = [None for _ in range(ccc_matrix_size)]
        cd = [None for _ in range(ccc_matrix_size)]

        for cust, facilities in self.coverings_json.items():
            cc[cust] = set(facilities)
            cd[cust] = self.customer_dict[cust]["Demand"]
            # 8. Mark facilities as forced if customer has only one option
            if len(facilities) == 1:
                ff.add(facilities[0])

        # 9. Extract facility-to-customer relationships with feasibility filtering
        fc = [None for _ in range(self.depot_number + self.facility_number + 1)]
        for f, customers in self.facility_cover.items():
            fc[f] = set()
            for c in customers:
                # 10. Filter out infeasible (customer, facility) pairs
                if cd[c] <= node_cap[f]:
                    fc[f].add(c)
                else:
                    # 11. Customer demand exceeds facility capacity: remove this pair
                    print(f"Delete customer {c} from facility {f}: "
                          f"demand {cd[c]} > capacity {node_cap[f]}")
                    cc[c].remove(f)

        # 12. Compute facility neighbors (facilities sharing customers)
        fn = [None for _ in range(self.depot_number + self.facility_number + 1)]
        fnq = [None for _ in range(self.depot_number + self.facility_number + 1)]

        for f, customers in self.facility_cover.items():
            fn[f] = set()
            fnq[f] = {}
            len_fc_f = len(fc[f])

            # 13. Find all other facilities with customer overlap
            for f_other in set(self.facility_list) - {f}:
                intersect = len(fc[f].intersection(fc[f_other]))
                if intersect >= 1:
                    fn[f].add(f_other)
                    # 14. Store overlap as fraction of f's customers
                    fnq[f][f_other] = intersect / len_fc_f

        return dm, cm, dc, ccc, ccc_sorted, node_cap, v_cap, ff, cc, cd, fc, fn, fnq


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

def get_data(path, instance_folder, instance, covering_instance):
    """Load and standardize problem instance data.

    Reads CSV and JSON files from the specified directory and returns a
    fully preprocessed InstanceData object.

    Parameters
    ----------
    path : str
        Root data directory path.
    instance_folder : str
        Subdirectory containing instance variant.
    instance : str
        Instance name (used to construct file names).
    covering_instance : str
        Instance name within the folder.

    Returns
    -------
    InstanceData
        Problem instance in standardized format.
    """
    # 1. Construct paths to instance files
    distance_path = os.path.join(path, instance_folder, instance)
    customer_path = os.path.join(path, instance_folder, instance, covering_instance)

    # 2. Integrate data from files
    data_obj = DataIntegration(instance, covering_instance, distance_path, customer_path)
    data = InstanceData(*data_obj.integrate())

    return data