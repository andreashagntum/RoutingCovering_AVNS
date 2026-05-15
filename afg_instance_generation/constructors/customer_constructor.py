"""Functions to generate the customer node set for the Afghanistan case study instances.

Each customer node represents all affected individuals located within a 1 km² raster cell.
The node inherits the aggregated demand of those individuals, computed as the weight of
high-energy biscuits (HEBs) required to cover their minimum daily calorie intake (see
Appendix B of Hagn et al. (2026) for details on the demand calculation).

The main entry point for external callers is construct_customer_dict(). The remaining
functions are internal helpers called by construct_customer_dict().
"""

import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import mask
from rapidfuzz import fuzz, process


def get_individuals_per_district(affected_sub_df, province_whitelist):
    """Build a mapping from district names to the number of affected individuals, along
    with two auxiliary data structures required by downstream constructors.

    The affected individual counts are read directly from the pre-filtered input
    DataFrame affected_sub_df. Districts belonging to provinces outside
    province_whitelist are silently skipped, so the returned mapping only contains
    districts inside the study region.

    Parameters
    ----------
    affected_sub_df : pd.DataFrame
        Subset of the affected-individuals CSV, already filtered to the relevant disaster event
    province_whitelist : list[str] or None
        Names of provinces to include. Districts in other provinces are ignored. Pass None to include all provinces
        present in affected_sub_df.

    Returns
    -------
    no_affected_individ_per_district : dict
        Maps each whitelisted district name to its total number of affected individuals.
    districts_to_provinces : dict
        Maps each district name to its province name. Used downstream to attach province metadata to customer nodes.
    district_whitelist : list[str]
        Unique district names present in affected_sub_df. Used during facility construction to restrict candidate
        landing sites to the affected area.
    """
    # 1. Collect all unique district names present in the filtered input data.
    district_whitelist = list(affected_sub_df["District"].unique())

    # 2. Build the district-to-individual-count mapping and the district-to-province lookup.
    no_affected_individ_per_district = {}
    districts_to_provinces = {}
    for idx in affected_sub_df.index:
        province = affected_sub_df.loc[idx, "Province"]
        district = affected_sub_df.loc[idx, "District"]
        districts_to_provinces[district] = province

        # Skip districts that fall outside the study provinces
        if province_whitelist is not None and province not in province_whitelist:
            continue

        affected_individuals_cnt = affected_sub_df.loc[idx, "Affected Individuals"]
        # Accumulate counts; initialize to 0 on first encounter
        if district not in no_affected_individ_per_district:
            no_affected_individ_per_district[district] = 0
        no_affected_individ_per_district[district] += affected_individuals_cnt

    return no_affected_individ_per_district, districts_to_provinces, district_whitelist


def check_and_rename_district_names(base_path, districts_geojson, no_affected_individ_per_district,
                                    affected_df, event_name):
    """Validate district names in the affected-individuals CSV against the GeoJSON boundary file, and interactively
     offer to correct any mismatches.

    District names in humanitarian data sources can differ from those used in official boundary files (e.g.,
    transliteration variants). This function uses fuzzy string matching to suggest likely corrections and, upon
    user confirmation, writes the corrected names back to the source CSV so that subsequent pipeline runs start clean.

    Parameters
    ----------
    base_path : str
        Root directory of the input data
    districts_geojson : gpd.GeoDataFrame
        GeoDataFrame loaded from the administrative boundary file
    no_affected_individ_per_district : dict
        District-to-individual-count mapping produced by get_individuals_per_district()
    affected_df : pd.DataFrame
        Full affected-individuals DataFrame (not pre-filtered)
    event_name : str
        Name of the disaster event. Used to construct the output file path when saving the corrected CSV.

    Returns
    -------
    affected_df : pd.DataFrame
        The (potentially corrected) affected-individuals DataFrame. If the user declined renaming or no renaming was
        needed, this is identical to the input.
    """

    # 1. Identify district names in the input data that are absent from the GeoJSON
    bad_district_names = set()
    for d in no_affected_individ_per_district:
        district = districts_geojson[districts_geojson["shapeName"] == d]
        if district.empty:
            bad_district_names.add(d)

    if len(bad_district_names) == 0:
        return affected_df

    # 2. For each unrecognized name, find the closest match in the GeoJSON using fuzzy matching
    best_matches = {}
    print("Warning: some district names were not recognised. Please check the affected individuals data.")
    print("Unrecognised names and their suggested counterparts in the GeoJSON boundary file:")
    for s in bad_district_names:
        best_match = process.extractOne(s, districts_geojson["shapeName"], scorer=fuzz.WRatio)
        best_matches[s] = best_match[0]
        print(f"  {s} -> {best_match[0]}")

    # 3. Ask the user whether to apply the suggested renames and persist the corrected CSV
    while True:
        response = input("Apply the recommended renamings and save the file? (y/n): ").strip().lower()
        if response in {"y", "n"}:
            break
        print("Invalid input. Please enter 'y' or 'n'.")

    if response == "y":
        bad_indices = affected_df.loc[affected_df["District"].isin(bad_district_names)]
        for idx in bad_indices.index:
            affected_df.loc[idx, "District"] = best_matches[affected_df.at[idx, "District"]]
        affected_df.to_csv(
            f"{base_path}/Customer Input Data/{event_name} affected_individuals_per_district.csv",
            sep=";", decimal=",", index=False
        )
        print("District names adjusted and updated CSV saved to disk.")
        time.sleep(1)
    else:
        print("Renaming skipped. Downstream steps may fail if district names remain unrecognised.")

    return affected_df


def construct_customer_dict(base_path, rng, province_whitelist, event_name, demand_in_kg, to_path, inst_name):
    """Construct the customer node set for a given disaster event and study region.

    Each customer node represents all affected individuals located within a single 1 km²
    raster cell. The workflow proceeds in three stages:

    1. Read the per-district affected-individual counts from the input CSV and validate district names against the
       official GeoJSON boundary file.
    2. For each district, spatially distribute the affected individuals across 1 km² raster cells in proportion to the
       district's population density (via sample_population()).
    3. Aggregate co-located individuals into a single customer node per occupied cell and compute each node's demand
       as demand_in_kg * number_of_individuals_in_cell.

    Parameters
    ----------
    base_path : str
        Root directory of the input data
    rng : np.random.Generator
        NumPy random generator used for reproducible population sampling
    province_whitelist : list[str]
        Names of provinces to include in the instance
    event_name : str
        Name of the disaster event
    demand_in_kg : float
        Demand per individual (in kg)
    to_path : str
        Output directory for the four JSON files
    inst_name : str
        Instance name; used as the base filename for all output files

    Returns
    -------
    customer_df : pd.DataFrame
        DataFrame encoding customer node names, locations, demand, and province/district of origin
    district_whitelist : list[str]
        Unique district names present in the filtered input data. Passed to the facility constructor to restrict
        candidate landing sites to the affected area.
    """

    # 1. Read affected-individual counts and filter to the target event and provinces
    affected_df = pd.read_csv(f"{base_path}/Customer Input Data/{event_name} affected_individuals_per_district.csv",
                              sep=";", decimal=",")

    affected_sub_df = affected_df.loc[(affected_df["Event"] == event_name) & (affected_df["Province"].isin(province_whitelist))]

    # 1.1 Build per-district individual counts and auxiliary lookups.
    no_affected_individ_per_district, districts_to_provinces, district_whitelist = get_individuals_per_district(affected_sub_df,
                                                                                                                province_whitelist)

    # 2. Validate district names against the official GeoJSON boundary file
    districts_geojson = gpd.read_file(f"{base_path}/Customer Input Data/geoBoundaries-AFG-ADM2.geojson")
    affected_df = check_and_rename_district_names(base_path, districts_geojson, no_affected_individ_per_district,
                                                  affected_df, event_name)
    # Re-filter after potential renaming so that corrected names propagate into downstream steps
    affected_sub_df = affected_df.loc[(affected_df["Event"] == event_name) & (affected_df["Province"].isin(province_whitelist))]

    # 3. Sample and aggregate the population for each district
    # 3.1 Initialize the customer data dictionary; will be converted to a DataFrame at the end
    customer_dict = {"Name": [], "Latitude": [], "Longitude": [], "Demand": [], "No. of modeled individuals": [],
                     "Cell ID": [], "Province": [], "District": []}

    # 3.2 Counters used for progress reporting and customer ID generation.
    no_individuals_sampled_per_province = {p: 0 for p in affected_sub_df["Province"].unique()}
    no_individuals_sampled_per_district = {p: 0 for p in affected_sub_df["District"].unique()}
    customer_iter = 1  # Customer nodes are named cust_1, cust_2, etc.

    # 3.3 Process each district: sample its population and create one customer node per occupied cell.
    for district in no_affected_individ_per_district:
        num_individuals = no_affected_individ_per_district[district]
        sampled_points_by_cells, initial_population = sample_population(district, districts_geojson, num_individuals,
                                                                        base_path, rng)

        # 3.3.1 Convert each occupied raster cell into a customer node entry.
        for cell_id in sampled_points_by_cells:
            cell = sampled_points_by_cells[cell_id]
            customer_dict["Name"].append(f"cust_{customer_iter}")
            customer_dict["Latitude"].append(cell["y"])
            customer_dict["Longitude"].append(cell["x"])
            customer_dict["Demand"].append(demand_in_kg * cell["cnt"])
            customer_dict["No. of modeled individuals"].append(cell["cnt"])
            customer_dict["Cell ID"].append(cell_id)
            customer_dict["Province"].append(districts_to_provinces[district])
            customer_dict["District"].append(district)
            no_individuals_sampled_per_province[districts_to_provinces[district]] += cell["cnt"]
            no_individuals_sampled_per_district[district] += cell["cnt"]
            customer_iter += 1

        if sampled_points_by_cells:
            print(
                f"Sampled district {district}: "
                f"{no_individuals_sampled_per_district[district]} individuals, "
                f"{len(sampled_points_by_cells)} customer nodes."
            )
        print("-" * 65)

    # 4. Assemble and return the customer DataFrame.
    print("Assembling customer DataFrame...")
    customer_df = pd.DataFrame.from_dict(customer_dict)
    print(f"Done. Total customer nodes: {len(customer_df)}. Total modeled individuals: "
          f"{sum(no_individuals_sampled_per_province.values())}.")

    # 5. Store
    customer_df.to_csv(f"{to_path}/{inst_name}_customers.csv", sep=";", decimal=",", index=False)

    return customer_df, district_whitelist


def sample_population(district_name, districts_geojson, num_individuals, base_path, rng):
    """Spatially distribute a given number of affected individuals across 1 km² raster cells
    within a district, using population density as a sampling weight.

    Each of the num_individuals individuals is independently assigned to a raster cell with probability proportional
    to that cell's population share. Cells are then aggregated: if multiple individuals are assigned to the same cell,
    they are represented by a single customer node in the output.

    Parameters
    ----------
    district_name : str
        Name of the district to process
    districts_geojson : gpd.GeoDataFrame
        GeoDataFrame of Afghan administrative boundaries at district level (ADM2)
    num_individuals : int
        Number of affected individuals to distribute across the district's raster cells
    base_path : str
        Root directory of the input data
    rng : np.random.Generator
        NumPy random generator used for reproducible sampling

    Returns
    -------
    sampled_points_by_cells : dict
        Maps each occupied raster cell to a dict with keys:
        - "cnt" (int): number of individuals assigned to this cell
        - "x" (float): WGS84 longitude of the cell center
        - "y" (float): WGS84 latitude of the cell center
        Returns an empty dict if the district has no population data.
    initial_population : float
        Total population of the district according to the raster data, before any sampling. Used for reporting and
        sanity checks by the caller.
    """
    # 1. Locate the district boundary in the GeoJSON file.
    district = districts_geojson[districts_geojson["shapeName"] == district_name]
    if district.empty:
        raise ValueError(f"District '{district_name}' not found in the GeoJSON boundary file.")

    # 2. Mask the population raster to the district boundary and read the cropped image.
    input_tif_path = f"{base_path}/Customer Input Data/Population raster data/afg_pop_2024_CN_1km_R2025A_UA_v1.tif"
    with rasterio.open(input_tif_path) as src:
        out_image, out_transform = mask.mask(src, district.geometry, crop=True)

    # 3. Extract the population array and clamp any no-data/negative values to zero
    population = out_image[0]
    population[population < 0] = 0

    initial_population = np.sum(population)
    print(f"  District population (raster total): {initial_population:.0f}")

    # 4. Build cell sampling probabilities proportional to population share
    flat_pop = population.flatten()
    total_pop = np.sum(flat_pop)
    if total_pop == 0:
        # No population data available; return empty results so the caller can skip this district.
        print(f"  No population data found for district '{district_name}'. Skipping.")
        return {}, initial_population
    probabilities = flat_pop / total_pop

    # 5. Precompute (row, col) grid coordinates for every flattened cell index
    rows, cols = np.unravel_index(np.arange(flat_pop.size), population.shape)

    # 6. Draw num_individuals cell indices with replacement, weighted by population density
    sampled_indices = rng.choice(np.arange(flat_pop.size), size=num_individuals, p=probabilities)

    # 7. Aggregate sampled individuals into customer nodes, one node per occupied raster cell
    sampled_points_by_cells = {}
    for idx in sampled_indices:
        row, col = rows[idx], cols[idx]
        # Convert raster (row, col) to geographic coordinates at the cell center
        x, y = rasterio.transform.xy(out_transform, row, col, offset="center")

        # Use a "row_col" string as a stable, readable cell identifier
        cell_id = f"{row}_{col}"
        if cell_id not in sampled_points_by_cells:
            sampled_points_by_cells[cell_id] = {"cnt": 0, "x": x, "y": y}
        sampled_points_by_cells[cell_id]["cnt"] += 1

    return sampled_points_by_cells, initial_population