"""Auxiliary functions used during batch instance construction via afg_instance_generation.instance_set_constructor.
"""
import os
import pandas as pd


def parse_number_string(s):
    """Parse a numeric string to int if it represents a whole number, else to float.

    Parameters
    ----------
    s : str

    Returns
    -------
    int or float
    """
    x = float(s)
    return int(x) if x.is_integer() else x


def round_input(affected_individual_factor, facil_capacity, max_covering_duration,  service_threshold, no_vehicles,
                routing_cost_scaling, p):
    """Round all instance parameters to their canonical precision.

    Fractional parameters are rounded to 3 decimal places. Integer parameters use standard rounding, except no_vehicles,
    which uses floor-rounding (a small epsilon is subtracted first) to prevent boundary values from exceeding the
    intended upper bound.

    Parameters
    ----------
    affected_individual_factor : float
        Multiplier applied to individual counts and demands
    facil_capacity : float
        Hard upper bound on facility capacity in kg
    max_covering_duration : float
        Maximum ground travel duration in hours
    service_threshold : float
        Customers whose closest facility exceeds this duration are excluded
    no_vehicles : int
        Fleet size (number of helicopters)
    routing_cost_scaling : float
        Multiplicative scaling factor for routing costs
    p : int
        Maximum number of facility stops per route

    Returns
    -------
    tuple
        Rounded values in the same order as the inputs.
    """
    affected_individual_factor = round(affected_individual_factor, 3)
    max_covering_duration = round(max_covering_duration, 3)
    service_threshold = round(service_threshold, 3)
    routing_cost_scaling = round(routing_cost_scaling, 3)
    # Subtract epsilon before rounding so that e.g. 1.5 rounds down to 1
    no_vehicles = max(int(round(no_vehicles - 1e-4)), 1)
    p = int(round(p))
    facil_capacity = int(round(facil_capacity))

    return (affected_individual_factor, facil_capacity, max_covering_duration,service_threshold, no_vehicles,
            routing_cost_scaling, p)


def get_instance_name(affected_individual_factor, max_covering_duration, service_threshold,
                      no_vehicles, routing_cost_scaling):
    """Build the canonical instance name string from its defining parameters.

    Parameters
    ----------
    affected_individual_factor : float
        Multiplier applied to individual counts and demands
    max_covering_duration : float
        Maximum ground travel duration in hours
    service_threshold : float
        Customers whose closest facility exceeds this duration are excluded
    no_vehicles : int
        Fleet size (number of helicopters)
    routing_cost_scaling : float
        Multiplicative scaling factor for routing costs

    Returns
    -------
    string encoding the instance characteristics
    """
    return (f"Baghlan ai{affected_individual_factor}_vCnt{no_vehicles}"
            f"_cD{max_covering_duration}_sT{service_threshold}_rcS{routing_cost_scaling}")


def keys_to_tuples(covering_dists, routing_dists):
    """Convert "a, b" string keys in both dicts to (a, b) tuples in-place.

    JSON requires string keys; tuple keys are more convenient for internal manipulation.
    Called once after loading the baseline JSON files.

    Parameters
    ----------
    covering_dists : dict
        Maps (customer, facility) tuples to road-network distance in km; modified in-place
    covering_dists : dict
        Maps (facility, facility/depot) tuples to haversine distance in km; modified in-place

    Returns
    -------
    covering_dists : dict
    routing_dists : dict
    """
    for k in list(covering_dists):
        cust, facil = k.split(", ")
        covering_dists[(cust, facil)] = covering_dists.pop(k)
    for k in list(routing_dists):
        fr, to = k.split(", ")
        routing_dists[(fr, to)] = routing_dists.pop(k)
    return covering_dists, routing_dists


def keys_to_strings(dicts):
    """Convert (a, b) tuple keys back to "a, b" strings in-place for JSON serialization.

    Parameters
    ----------
    dicts : list
        Each element is a dict with tuple keys; all modified in-place.
    """
    for d in dicts:
        for k in list(d):
            d[f"{k[0]}, {k[1]}"] = d.pop(k)


def summarize_instances(inst_path, baseline_instance="baseline_instance"):
    """Collect size and parameter metadata for all derived instances into a summary CSV.

    Solution-quality columns (costs, route lengths, etc.) are initialized to None and can be populated later by the
    solver pipeline.

    Parameters
    ----------
    inst_path : str
        Root directory containing the versioned instance folders
    baseline_instance : str
        Name of the baseline folder; excluded from the summary
    """
    # Solution-quality columns are filled in post-hoc by the solver
    solution_cols = [
        "total cost", "routing cost", "covering cost", "routing distance",
        "total covering distance", "mean covering distance per household",
        "median covering distance per household", "std. covering distance per household",
        "mean route utilization (%)", "95% quantile covering distances per household",
        "unique facility count", "longest route length", "route lengths",
        "nonempty routes", "nonsingle routes", "VNS iterations",
    ]
    results = {
        "Name": [], "Affected Individual Factor": [], "Covering Duration (hours)": [],
        "Service Threshold (hours)": [], "Vehicle Count": [], "Route Cost Scaling Factor": [],
        "#Depots": [], "#Facilities": [], "#Customers": [],
        "#Modeled Individuals": [], "Total Demand": [], "p": [],
        **{col: [] for col in solution_cols},
    }

    for folder_name in os.listdir(inst_path):
        folder_path = os.path.join(inst_path, folder_name)
        if not os.path.isdir(folder_path) or folder_name == baseline_instance:
            continue

        depot_df = pd.read_csv(f"{folder_path}/{folder_name}_depots.csv", sep=";", decimal=",")
        customer_df = pd.read_csv(f"{folder_path}/{folder_name}_customers.csv", sep=";", decimal=",")
        facil_df = pd.read_csv(f"{folder_path}/{folder_name}_facilities.csv", sep=";", decimal=",")
        general_df = pd.read_csv(f"{folder_path}/{folder_name}_general.csv", sep=";", decimal=",")

        # Parse parameter values from the folder name (format set by get_instance_name)
        parts = folder_name.split("_")
        results["Name"].append(folder_name)
        results["Affected Individual Factor"].append(parse_number_string(parts[0].split("ai")[1]))
        results["Covering Duration (hours)"].append(parts[2][2:])
        results["Service Threshold (hours)"].append(parts[3][2:])
        results["Vehicle Count"].append(parts[1][4:])
        results["Route Cost Scaling Factor"].append(general_df.at[0, "routing_cost_scaling_factor"])
        results["#Depots"].append(depot_df.shape[0])
        results["#Facilities"].append(facil_df.shape[0])
        results["#Customers"].append(customer_df.shape[0])
        results["#Modeled Individuals"].append(customer_df["No. of modeled individuals"].sum())
        results["Total Demand"].append(customer_df["Demand"].sum())
        results["p"].append(general_df.at[0, "p"])
        for col in solution_cols:
            results[col].append(None)

    pd.DataFrame(results).to_csv( f"{inst_path}/instance_summary.csv", sep=";", decimal=",", index=False)
