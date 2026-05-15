"""Function to identify all suitable helipads or airports, which act as depots in the considered application.
"""

import pandas as pd
import numpy as np
from afg_instance_generation.utils.geodata import haversine_vectorized
import math

def construct_depot_dict(base_path, customer_df, facility_df, min_depot_dist, max_depot_dist, to_path, inst_name):
    """Computes all suitable helipads or airports, that can be used as depots in the considered disaster situation.
    Based on a publicly available list of airports and helipads, filter out all of said objects that are too close
    to any customer nodes (i.e., that are located inside the affected region and thus probably not usable), too
    far way from all customer nodes (as these would not be used in practice anyway), or are not the closest depot
    for any of the facilities. Note that the latter condition is only valid if depots are uncapacitated and their usage
    comes at no cost.

    Parameters
    ----------
    base_path : str
        Root directory of the Afghanistan input data
    customer_df : pd.DataFrame
        Customer nodes with columns "Name", "Latitude", "Longitude", "Demand"
    facility_df : pd.DataFrame
        Facility DataFrame with one row per selected landing site
    min_depot_dist : float
        Minimum distance of depot candidate to any customer in order to be considered as a depot candidate
    max_depot_dist : float
        Maximum distance of depot candidate to its closest customer in order to be considered as a depot candidate
    inst_name : str
        Instance name; used as the base filename for all output files
    to_path : str
        Output directory; the depot .csv is written here

    Returns
    -------
    depot_df : pd.DataFrame
        Depot DataFrame with one row per depot

    """
    # 1. Read data on all afghan airports
    airports_df = pd.read_csv(f"{base_path}/Depot Input Data/DE af-airports pruned with helipads.csv",
                              sep = ";", decimal = ",")

    # 2. Create depot dict
    # 2.1 Pre-extract customer coords
    cust_lat = customer_df["Latitude"].values
    cust_lon = customer_df["Longitude"].values

    # 2.2 Get total customer demand (for dummy capacity computation)
    total_customer_demand = np.sum(customer_df["Demand"])

    # 2.2 Create dictionary and fill with dummy capacities and dummy costs
    depot_dict = {"Name": [], "Latitude": [], "Longitude": [], "Cost": [], "Capacity": [], "ClearName": [], "Type": []}
    counter = 1
    for idx in airports_df.index:
        airport_lat = airports_df.loc[idx, "latitude_deg"]
        airport_lon = airports_df.loc[idx, "longitude_deg"]
        # if airport is (a) sufficiently close to at least one customer and (b) not inside one of the whitelisted
        # provinces: add it to depot list
        # criteria (b) is checked via the minimum distance
        distances = haversine_vectorized(np.array([airport_lat]), np.array([airport_lon]), cust_lat, cust_lon)
        if distances.min() > max_depot_dist or distances.min() <= min_depot_dist:
            continue
        depot_dict["Name"].append(f"depot_{counter}")
        depot_dict["Latitude"].append(airports_df.loc[idx, "latitude_deg"])
        depot_dict["Longitude"].append(airports_df.loc[idx, "longitude_deg"])
        # costs are zero, because we do not assume any depot costs
        depot_dict["Cost"].append(0)
        depot_dict["Capacity"].append(math.ceil(total_customer_demand))
        depot_dict["ClearName"].append(airports_df.loc[idx, "name"])
        depot_dict["Type"].append(airports_df.loc[idx, "type"])
        counter += 1

    # 3. Filter out all depots that are not closest to any of the facilities
    dep_fac_haversine_dists = haversine_vectorized(depot_dict["Latitude"], depot_dict["Longitude"],
                                                   facility_df["Latitude"].tolist(), facility_df["Longitude"].tolist())
    # 3.1 Compute all depots that are not the closest one for at least one facility
    closest_depots = set([dep_fac_haversine_dists[:, i].argmin() for i in range(dep_fac_haversine_dists.shape[1])])
    non_closest_depots = set([i for i in range(len(depot_dict["Name"]))]).difference(closest_depots)
    # 3.2 Remove suboptimal depots
    for idx in sorted(non_closest_depots, reverse = True):
        for col in depot_dict:
            depot_dict[col].pop(idx)
    # 3.3 Rename leftover depots
    counter = 1
    for i in range(len(depot_dict["Name"])):
        depot_dict["Name"][i] = f"depot_{counter}"
        counter += 1

    # 4. Convert to dataframe and return
    depot_df = pd.DataFrame.from_dict(depot_dict)
    depot_df.to_csv(f"{to_path}/{inst_name}_depots.csv", sep = ";", decimal = ",", index = False)

    return depot_df
