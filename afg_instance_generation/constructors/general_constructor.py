"""Function to construct a .csv file, which contains general pieces of information for the constructed instance,
such as facility/depot count, vehicle specifications, covering duration, and facility capacities.
"""

import pandas as pd

def construct_general_dict(depot_df, facility_df, aircraft_capacity, aircraft_range, road_dist_inflation_factor,
                           household_size, p, no_vehicles, ground_speed,
                           max_covering_duration, facil_capacity, to_path, inst_name):
    """Create .csv file containing general instance information.

    Parameters
    ----------
    depot_df : pd.DataFrame
        Depot nodes with columns "Name", "Latitude", "Longitude"
    facility_df : pd.DataFrame
        Facility nodes with columns "Name", "Latitude", "Longitude"
    aircraft_capacity: float
        Maximum capacity of each aircraft (in kg)
    aircraft_range: float
        Aircraft range (in kg)
    road_dist_inflation_factor : float
        Factor applied to road distances to account for non-straight ground travel
    household_size : int
        Number of individuals per household; used to convert individual counts to household counts for cost weighting
    p: int
        Maximum number of stops (facility visits) per route
    no_vehicles: int
        Number of available vehicles
    ground_speed : float
        Ground travel speed in km/h
    max_covering_duration : float
        Maximum ground travel duration in hours
    facil_capacity : float
        Maximum capacity (kg) for a single landing site
    inst_name : str
        Instance name; used as the base filename for all output files
    to_path : str
        Output directory; the depot .csv is written here

    """

    general_dict = {"#Depots": [depot_df.shape[0]],
                    "#Facilities": [facility_df.shape[0]],
                    "Vehicle Capacity": [aircraft_capacity],
                    "No. of vehicles": [no_vehicles],
                    "p": [p],
                    "q": [aircraft_range],
                    "affected_individuals_factor": [1.0],
                    "ground_speed": [ground_speed],
                    "road_dist_inflation_factor": [road_dist_inflation_factor],
                    "routing_cost_scaling_factor": [1],
                    "household_size": [household_size],
                    "max_covering_duration": [max_covering_duration],
                    "service_threshold": [max_covering_duration],
                    "facility_capacity": [facil_capacity]}

    general_df = pd.DataFrame.from_dict(general_dict)

    # store
    general_df.to_csv(f"{to_path}/{inst_name}_general.csv", sep=";", decimal=",", index=False)

    return
