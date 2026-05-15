"""MILP formulation for the Set Covering Routing Problem (SCRP).

Implements the 2-index arc-flow formulation described in Section 3.1 of the
paper, using Gurobi as the solver backend.  Three public functions cover the
full workflow:

1. fctn read_instance  — load raw CSV / JSON files for one instance.
2. fctn parse_data     — convert raw data into solver-ready Python dicts.
3. fctn build_mip      — construct the Gurobi model (MIP or LP relaxation).

The module can be run directly as a script (see ``__main__`` block at the
bottom) to solve a single instance and print the result.

Notes on the formulation
------------------------
The model follows equations (1)–(21) of the paper exactly.  Two sets of
variables that are present in a more general formulation but not required for
the instances considered here (depot-selection variables y and
facility-to-depot allocation variables v) are omitted; the corresponding
constraints (depot capacity (11) and the bilinear v–x linking constraints)
are therefore also omitted.

An additional set of flow variables ``f`` (not in the published formulation)
is included to ensure that every facility route originates at a depot.  This
strengthens the LP relaxation without affecting MIP feasibility or optimality.
"""

import json
import math
import os

import gurobipy as grb
import pandas as pd
from gurobipy import GRB


# ---------------------------------------------------------------------------
# Instance I/O
# ---------------------------------------------------------------------------


def read_instance(base_path, inst_name):
    """Load all raw data files for a single instance.

    Parameters
    ----------
    base_path : str
        Directory that contains one sub-folder per instance.
    inst_name : str
        Name of the instance sub-folder (also used as the file-name prefix).

    Returns
    -------
    dict
        Raw data with keys ``customers_df``, ``facs_df``, ``depots_df``,
        ``general_df``, ``costs_raw``, ``dists_raw``, ``cover_costs_raw``.
    """
    fol = f"{base_path}/{inst_name}"

    # 1. Build file paths
    customers_fp   = os.path.join(fol, f"{inst_name}_customers.csv")
    facs_fp        = os.path.join(fol, f"{inst_name}_facilities.csv")
    depots_fp      = os.path.join(fol, f"{inst_name}_depots.csv")
    general_fp     = os.path.join(fol, f"{inst_name}_general.csv")
    costs_fp       = os.path.join(fol, f"{inst_name}_costs.json")
    dists_fp       = os.path.join(fol, f"{inst_name}_distances.json")
    cover_costs_fp = os.path.join(fol, f"{inst_name}_covering_costs.json")

    # 2. Read CSVs
    customers_df = pd.read_csv(customers_fp,   sep=";", decimal=",")
    facs_df      = pd.read_csv(facs_fp,        sep=";", decimal=",")
    depots_df    = pd.read_csv(depots_fp,      sep=";", decimal=",")
    general_df   = pd.read_csv(general_fp,     sep=";", decimal=",")

    # 3. Read JSONs
    with open(costs_fp, "r") as fh:
        costs_raw = json.load(fh)
    with open(cover_costs_fp, "r") as fh:
        cover_costs_raw = json.load(fh)
    # read *_distances.json if it exists, else fall back to *_costs.json
    if os.path.isfile(dists_fp):
        with open(dists_fp, "r") as fh:
            dists_raw = json.load(fh)
    else:
        with open(costs_fp, "r") as fh:
            dists_raw = json.load(fh)


    return {
        "customers_df":    customers_df,
        "facs_df":         facs_df,
        "depots_df":       depots_df,
        "general_df":      general_df,
        "costs_raw":       costs_raw,
        "dists_raw":       dists_raw,
        "cover_costs_raw": cover_costs_raw,
    }


# ---------------------------------------------------------------------------
# Data parsing
# ---------------------------------------------------------------------------


def _parse_json_key(k):
    """Split a ``"nodeA, nodeB"`` JSON key into a (nodeA, nodeB) tuple.

    Parameters
    ----------
    k : str
        Comma-separated key string as found in the cost / distance JSON files.

    Returns
    -------
    tuple of str
        ``(node_a, node_b)`` with surrounding whitespace stripped.

    Raises
    ------
    ValueError
        If ``k`` does not contain exactly one comma separator.
    """
    parts = [p.strip() for p in k.split(",")]
    if len(parts) != 2:
        raise ValueError(f"JSON key malformed (expected 'nodeA, nodeB'): '{k}'")
    return parts[0], parts[1]


def parse_data(data):
    """Convert raw instance data into solver-ready Python dicts.

    Parameters
    ----------
    data : dict
        Output of fctn read_instance.

    Returns
    -------
    dict
        Parsed instance data with the following keys:

        - ``customers``        : list of str — customer names
        - ``cust_demand``      : dict str → float — demand per customer
        - ``facilities``       : list of str — facility names
        - ``fac_capacity``     : dict str → float — capacity per facility
        - ``depots``           : list of str — depot names
        - ``dep_capacity``     : dict str → float — capacity per depot
        - ``dep_costs``        : dict str → float — opening cost per depot
        - ``no_vehicles``      : int — fleet size M
        - ``vehicle_capacity`` : float — vehicle capacity Q
        - ``arc_cost``         : dict (str, str) → float — routing costs c_{ij}
        - ``dists``            : dict (str, str) → float — routing distances dist_{ij}
        - ``cover_cost``       : dict (str, str) → float — assignment costs a_{li}
        - ``p``                : int or float — max facilities per route (inf if unbounded)
        - ``q``                : float — max route distance (inf if unbounded)
    """
    customers_df    = data["customers_df"]
    facs_df         = data["facs_df"]
    depots_df       = data["depots_df"]
    general_df      = data["general_df"]
    costs_raw       = data["costs_raw"]
    dists_raw       = data["dists_raw"]
    cover_costs_raw = data["cover_costs_raw"]

    # 1. Customers
    customers  = list(customers_df["Name"].astype(str))
    cust_demand = {row["Name"]: float(row["Demand"])
                   for _, row in customers_df.iterrows()}

    # 2. Facilities
    facilities   = list(facs_df["Name"].astype(str))
    fac_capacity = {row["Name"]: float(row["Capacity"])
                    for _, row in facs_df.iterrows()}

    # 3. Depots
    depots       = list(depots_df["Name"].astype(str))
    dep_capacity = {row["Name"]: float(row["Capacity"])
                    for _, row in depots_df.iterrows()}
    dep_costs    = {row["Name"]: float(row["Cost"])
                    for _, row in depots_df.iterrows()}

    # 4. General parameters
    required_cols = {"No. of vehicles", "Vehicle Capacity", "p", "q"}
    missing = required_cols - set(general_df.columns)
    if missing:
        raise ValueError(
            f"general CSV is missing required column(s): {missing}"
        )
    no_vehicles      = int(general_df.loc[0, "No. of vehicles"])
    vehicle_capacity = float(general_df.loc[0, "Vehicle Capacity"])
    p_raw = general_df.at[0, "p"]
    q_raw = general_df.at[0, "q"]
    p = int(p_raw)    if p_raw < math.inf else math.inf
    q = float(q_raw)  if q_raw < math.inf else math.inf

    # 5. Arc costs and distances (keys of the form "nodeA, nodeB")
    arc_cost = {_parse_json_key(k): float(v) for k, v in costs_raw.items()}
    dists    = {_parse_json_key(k): float(v) for k, v in dists_raw.items()}

    # 6. Covering costs (keys of the form "cust_X, facil_Y")
    cover_cost = {_parse_json_key(k): float(v)
                  for k, v in cover_costs_raw.items()}

    return {
        "customers":        customers,
        "cust_demand":      cust_demand,
        "facilities":       facilities,
        "fac_capacity":     fac_capacity,
        "depots":           depots,
        "dep_capacity":     dep_capacity,
        "dep_costs":        dep_costs,
        "no_vehicles":      no_vehicles,
        "vehicle_capacity": vehicle_capacity,
        "arc_cost":         arc_cost,
        "cover_cost":       cover_cost,
        "dists":            dists,
        "p":                p,
        "q":                q,
    }


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def _build_arc_index(arc_cost):
    """Build incoming- and outgoing-arc lookup dicts from the arc-cost dict.

    Parameters
    ----------
    arc_cost : dict of (str, str) → float
        All arcs present in the instance.

    Returns
    -------
    incoming : dict of str → list of str
        Maps each node to the list of nodes with an arc *into* it.
    outgoing : dict of str → list of str
        Maps each node to the list of nodes with an arc *out of* it.
    """
    incoming = {}
    outgoing = {}
    for (i, j) in arc_cost:
        outgoing.setdefault(i, []).append(j)
        incoming.setdefault(j, []).append(i)
    return incoming, outgoing


def _build_covering_index(cover_cost):
    """Build facility-per-customer and customer-per-facility lookup dicts.

    Parameters
    ----------
    cover_cost : dict of (str, str) → float
        All (customer, facility) covering pairs present in the instance.

    Returns
    -------
    facils_per_cust : dict of str → list of str
        F_l in the paper: feasible facilities for each customer l.
    custs_per_facil : dict of str → list of str
        Inverse map: customers that can be assigned to each facility.
    """
    facils_per_cust = {}
    custs_per_facil = {}
    for (cust, facil) in cover_cost:
        facils_per_cust.setdefault(cust, []).append(facil)
        custs_per_facil.setdefault(facil, []).append(cust)
    return facils_per_cust, custs_per_facil


def build_mip(parsed, relax=False, time_limit=3600.0, mip_gap=1e-4,
              verbose=True):
    """Construct and return a Gurobi model for the SCRP formulation.

    Implements the MILP from Section 3.1 of the paper (equations (1)–(21)),
    with depot-capacity and bilinear v–x constraints omitted (not required
    for the considered instances; see module docstring).

    The model is *not* solved here; call ``model.optimize()`` on the returned
    object.  This separation makes it easy to add cuts, warm starts, or
    callback functions before solving.

    Parameters
    ----------
    parsed : dict
        Output of fctn parse_data.
    relax : bool, optional
        When True, the LP relaxation is built instead of the MIP (all
        binary variables become continuous in [0, 1]).  Useful for computing
        lower bounds.
    time_limit : float, optional
        Gurobi time limit in seconds.
    mip_gap : float, optional
        Relative MIP optimality gap tolerance (ignored when ``relax=True``).
    verbose : bool, optional
        When False, Gurobi output is suppressed.

    Returns
    -------
    model : gurobipy.Model
        Fully constructed, ready-to-solve Gurobi model.
    """
    # 0. Unpack parsed data into short local names (matching paper notation)
    C  = parsed["customers"]
    F  = parsed["facilities"]
    D  = parsed["depots"]
    M  = parsed["no_vehicles"]
    Q  = parsed["vehicle_capacity"]
    p  = parsed["p"]
    q  = parsed["q"]

    cust_demand  = parsed["cust_demand"]
    fac_capacity = parsed["fac_capacity"]
    arc_cost     = parsed["arc_cost"]
    cover_cost   = parsed["cover_cost"]
    dists        = parsed["dists"]

    vtype_bin = GRB.CONTINUOUS if relax else GRB.BINARY

    # 0.1 Build arc and covering index structures
    incoming, outgoing = _build_arc_index(arc_cost)
    facils_per_cust, custs_per_facil = _build_covering_index(cover_cost)

    # 1. Initialize model and set solver parameters
    model = grb.Model("SCRP")
    model.Params.OutputFlag = 1 if verbose else 0
    model.Params.TimeLimit  = time_limit
    if not relax:
        model.Params.MIPGap = mip_gap

    # ---------------------------------------------------------------------------
    # 2. Decision variables (paper Section 3.1)
    # ---------------------------------------------------------------------------

    # 2.1 x[i, j] ∈ {0,1} — arc (i,j) is traversed by a vehicle [eq. (16)]
    x = {
        (i, j): model.addVar(lb=0.0, ub=1.0, name=f"x[{i},{j}]", vtype=vtype_bin)
        for (i, j) in arc_cost
    }

    # 2.2 z[l, i] ∈ {0,1} — customer l is assigned to facility i [eq. (17)]
    z = {
        (l, i): model.addVar(lb=0.0, ub=1.0, name=f"z[{l},{i}]", vtype=vtype_bin)
        for (l, i) in cover_cost
    }

    # 2.3 w[i] ∈ {0,1} — facility i is open (visited by a vehicle) [eq. (18)]
    w = {
        i: model.addVar(lb=0.0, ub=1.0, name=f"w[{i}]", vtype=vtype_bin)
        for i in F
    }

    # 2.4 u[i] ≥ 0 — vehicle load before serving facility i [eq. (19)]
    #     Upper bound Q is encoded directly on the variable (tightens LP relaxation)
    u = {
        i: model.addVar(lb=0.0, ub=Q, name=f"u[{i}]")
        for i in F
    }

    # 2.5 π[i] ≥ 0 — number of facilities already visited before i [eq. (20)]
    #     Upper bound p−1 encoded on the variable [eq. (12)]
    #     Only defined over F; constraints only apply to F×F pairs
    pi_ub = (p - 1) if p < math.inf else len(F)
    pi = {
        i: model.addVar(lb=0.0, ub=pi_ub, name=f"pi[{i}]")
        for i in F
    }

    # 2.6 δ[i] ≥ 0 — cumulative route distance upon arriving at i [eq. (21)]
    #     Upper bound q encoded on the variable
    #     Only defined over F; constraints only apply to F×F and F×D pairs
    delta_ub = q if q < math.inf else GRB.INFINITY
    delta = {
        i: model.addVar(lb=0.0, ub=delta_ub, name=f"delta[{i}]")
        for i in F
    }

    # 2.7 f[i, j] ≥ 0 — flow variable ensuring routes originate at depots
    #     (not in the published formulation; see module docstring)
    f_ub = p if p < math.inf else len(F)
    f = {
        (i, j): model.addVar(lb=0.0, ub=f_ub, name=f"f[{i},{j}]")
        for (i, j) in arc_cost
    }

    # ---------------------------------------------------------------------------
    # 3. Constraints (paper equations referenced in brackets)
    # ---------------------------------------------------------------------------

    # 3.1 At most M vehicles leave / return to the depot set [eq. (2), (3)]
    model.addConstr(
        grb.quicksum(x[d, i] for d in D for i in F) <= M,
        name="vehicle_cnt_leave",
    )
    model.addConstr(
        grb.quicksum(x[i, d] for d in D for i in F) <= M,
        name="vehicle_cnt_return",
    )

    # 3.2 Flow conservation at depots: departures = arrivals [eq. (4)]
    for d in D:
        model.addConstr(
            grb.quicksum(x[i, d] for i in F) == grb.quicksum(x[d, i] for i in F),
            name=f"depot_flow_cons_{d}",
        )

    # 3.3 Flow conservation at facilities [eq. (5)]
    #     The second constraint links w[i] to the arc flow through i
    for i in F:
        model.addConstr(
            grb.quicksum(x[i, j] for j in outgoing[i])
            == grb.quicksum(x[j, i] for j in incoming[i]),
            name=f"flow_cons_{i}",
        )
        model.addConstr(
            grb.quicksum(x[i, j] for j in outgoing[i]) == w[i],
            name=f"flow_cons_w_{i}",
        )

    # 3.4 Each customer assigned to exactly one facility [eq. (6)]
    for l in C:
        model.addConstr(
            grb.quicksum(z[l, i] for i in facils_per_cust[l]) == 1,
            name=f"cust_assigned_{l}",
        )

    # 3.5 Customers may only be assigned to open facilities [eq. (7)]
    for (l, i) in cover_cost:
        model.addConstr(z[l, i] <= w[i], name=f"z_w_link_{l}_{i}")

    # 3.6 Facility capacity constraints [eq. (8)]
    for i in F:
        if not math.isinf(fac_capacity[i]):
            model.addConstr(
                grb.quicksum(cust_demand[l] * z[l, i] for l in custs_per_facil[i])
                <= fac_capacity[i] * w[i],
                name=f"fac_cap_{i}",
            )

    # 3.7 MTZ vehicle-load constraints [eq. (9), (10)]
    #     (9): u[j] ≤ u[i] − Σ_l r_l z[l,i] + Q(1 − x[i,j])  ∀ i,j ∈ F, i≠j
    #     (10): Σ_l r_l z[l,i] ≤ u[i]  ∀ i ∈ F
    #           u[i] ≤ Q is encoded as the variable upper bound
    for i in F:
        demand_i = grb.quicksum(cust_demand[l] * z[l, i] for l in custs_per_facil[i])
        for j in F:
            if i == j:
                continue
            model.addConstr(
                u[j] <= u[i] - demand_i + Q * (1 - x[i, j]),
                name=f"MTZ_load_{i}_{j}",
            )
        model.addConstr(u[i] >= demand_i, name=f"u_lb_{i}")

    # 3.8 p-constraint: at most p facilities per route [eq. (11), (12)]
    #     (11): π[j] ≥ π[i] + x[i,j] − (p−1)(1 − x[i,j])  ∀ i,j ∈ F, i≠j
    #     (12): π[i] ≤ p−1  encoded as the variable upper bound
    if p < math.inf:
        for i in F:
            for j in F:
                if i == j:
                    continue
                model.addConstr(
                    pi[j] >= pi[i] + x[i, j] - (p - 1) * (1 - x[i, j]),
                    name=f"pi_{i}_{j}",
                )

    # 3.9 q-constraint: maximum route distance [eq. (13), (14), (15)]
    #     (13): δ[j] ≥ δ[i] + dist[i,j] x[i,j] − q(1 − x[i,j])  ∀ i,j ∈ F, i≠j
    #     (14): δ[i] ≥ dist[d,i] x[d,i]  ∀ i ∈ F, d ∈ D
    #     (15): δ[i] + dist[i,d] x[i,d] ≤ q  ∀ i ∈ F, d ∈ D
    if q < math.inf:
        for i in F:
            for j in F:
                if i == j:
                    continue
                model.addConstr(
                    delta[j] >= delta[i] + dists[i, j] * x[i, j] - q * (1 - x[i, j]),
                    name=f"delta_ff_{i}_{j}",
                )
            for d in D:
                model.addConstr(
                    delta[i] >= dists[d, i] * x[d, i],
                    name=f"delta_lb_{d}_{i}",
                )
                model.addConstr(
                    delta[i] + dists[i, d] * x[i, d] <= q,
                    name=f"delta_ub_{i}_{d}",
                )

    # 3.10 Flow constraints ensuring every facility route originates at a depot
    #      (additional strengthening constraints not in the published formulation)
    #      Σ_{j→i} f[j,i] − Σ_{i→j} f[i,j] = w[i]  ∀ i ∈ F
    #      f[i,j] ≤ (p or |F|) · x[i,j]  ∀ (i,j) ∈ A
    for i in F:
        model.addConstr(
            grb.quicksum(f[j, i] for j in incoming[i])
            - grb.quicksum(f[i, j] for j in outgoing[i]) == w[i],
            name=f"depot_origin_{i}",
        )
    for (i, j) in arc_cost:
        model.addConstr(f[i, j] <= f_ub * x[i, j], name=f"f_ub_{i}_{j}")

    # ---------------------------------------------------------------------------
    # 4. Objective function: minimize routing costs + assignment costs [eq. (1)]
    # ---------------------------------------------------------------------------
    model.setObjective(
        grb.quicksum(arc_cost[i, j] * x[i, j] for (i, j) in arc_cost)
        + grb.quicksum(cover_cost[l, i] * z[l, i] for (l, i) in cover_cost),
        GRB.MINIMIZE,
    )

    model.update()
    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    # -------------------------------------------------------------------------
    # 2. Parameter definition: Specify the following parameters to run and solve the MIP (or its LP relaxation)
    # -------------------------------------------------------------------------

    # 1. instance_type: selects the benchmark set and determines which config
    # file is read by unpack_from_config_file. Choose from:
    #   "AFG"
    #   "m-CTP (Pham)"
    #   "m-CTP-p (Glize)"
    #   "mandatory m-CTP-p (Oliveira)"
    #   "non-mandatory m-CTP-p (Oliveira)"
    #   "VRDAP (Ghoniem)"
    instance_type = "VRDAP (Ghoniem)"

    # 2. inst_name: name of the specific instance file to solve (without
    # extension). Must match a file present under instance_path/instance_type/.
    inst_name = "s10k20m1-alpha0.25"

    # 3. instance_path: base directory under which all instances of target instance set are stored
    instance_path = f"{os.getcwd()}/RoutingCovering_Instances/{instance_type}/"


    # 4. relax: indicates if the LP relaxation of the problem should be solved
    relax = False

    # 5. time_limit: maximum MIP runtime (in seconds)
    time_limit = 3600 # 1 hour

    # 6. mip_gap: gurobi terminates once this gap is reached
    mip_gap = 0.001

    # 7. quiet: can be used to disable gurobi log print to console
    quiet = False


    # -------------------------------------------------------------------------
    # 2. Run
    # -------------------------------------------------------------------------

    # 1. Read instance
    raw    = read_instance(instance_path, inst_name)
    parsed = parse_data(raw)

    # 2. Set LP or MIP solving and print model size
    mode = "LP relaxation" if relax else "MIP"
    print(f"Instance has {len(parsed['customers'])} customers, {len(parsed['facilities'])} facilities, "
          f"{len(parsed['depots'])} depots — solving {mode}"
    )

    # 3. Build and solve model
    model = build_mip(parsed, relax=relax, time_limit=time_limit, mip_gap=mip_gap, verbose=not quiet)
    model.optimize()

    # 3. Report results
    if model.Status == GRB.OPTIMAL:
        print(f"Optimal objective value: {model.ObjVal:.6f}")
    elif model.Status == GRB.TIME_LIMIT and model.SolCount > 0:
        print(
            f"Time limit reached — best objective: {model.ObjVal:.6f}  "
            f"(MIP gap: {model.MIPGap * 100:.2f} %)"
        )
    elif model.Status == GRB.INFEASIBLE:
        print("Model is infeasible")
    else:
        print(f"Solver finished with status code {model.Status} and no solution")