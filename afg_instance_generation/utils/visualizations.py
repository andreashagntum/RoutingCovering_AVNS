"""This script contains functions to visualize test instances. Currently only folium maps.
"""
import json
import folium
from folium import GeoJson
from shapely.geometry import shape, MultiPolygon


# Helper functions

def _centroid_of_feature(feature):
    """Return a point guaranteed to lie inside the feature's geometry.

    Strategy
    --------
    1. Build a Shapely geometry from the GeoJSON feature.
    2. For MultiPolygon geometries, select the largest sub-polygon so the
       label lands in the main body rather than a tiny outlying fragment.
    3. Use Shapely's "representative_point()", which always returns a point
       strictly inside the polygon — unlike "centroid", which can fall
       outside concave or L-shaped regions.

    Returns (lat, lon) or (None, None) if the geometry cannot be parsed.

    Parameters
    ----------
    feature : dict
        District feature data extracted from the geojson district boundary file

    Returns
    -------
    pt.x, pt.y: float, float
        Latitude / Longitude of the computed point inside the area
    """
    try:
        geom = shape(feature["geometry"])
    except:
        return None, None

    if geom.is_empty:
        return None, None

    # For multipart geometries, label the largest part
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda g: g.area)

    pt = geom.representative_point()   # always inside
    return pt.y, pt.x                  # lat, lon

def add_boundary_layers(m, adm2_names, district_mapping,  adm2_geojson_path):
    """
    Add province and district boundary layers to a folium map m. Also adds the name of each district in its respective
    region.

    Boundary layers are added BEFORE customer/facility markers so that lines are rendered underneath point markers.

    Parameters
    ----------
    m : folium.Map
        Map to which boundary layer should be added; modified in-place
    adm2_names : list
      District names to show
    district_mapping: dict
        Mapping of district names in geojson file to the names that should be shown on the folium map
    adm2_geojson_path : str
        Path where the district boundary geojson lies
    """
    # 1. Read district boundaries
    with open(adm2_geojson_path, "r", encoding="utf-8") as f:
        adm2_full = json.load(f)

    # 1. Filter boundaries to only include the ones of the desired districts
    adm2_filtered = {"type": "FeatureCollection",
                     "features": [feat for feat in adm2_full["features"] if feat["properties"].get("shapeName") in adm2_names]}

    # 2. Paint district boundaries (thinner line, added first = bottom layer) ---
    district_layer = folium.FeatureGroup(name="District Boundaries", show=True)
    GeoJson(adm2_filtered, name="Districts",
            style_function=lambda _: {"color": "#333333", "weight": 1.8, "fillOpacity": 0.0,}).add_to(district_layer)
    district_layer.add_to(m)


    # 3. Paint district name labels: aims to paint them close to the region's center, or at least within the district's
    # boundaries
    label_layer = folium.FeatureGroup(name="District Labels", show=True)
    for feat in adm2_filtered["features"]:
        name = feat["properties"].get("shapeName", "")
        actual_name = district_mapping.get(name, name)
        clat, clon = _centroid_of_feature(feat)
        if clat is None:
            continue
        folium.Marker(
            location=[clat, clon],
            icon=folium.DivIcon(
                html=(
                    f'<div style="'
                    f'position:absolute;'
                    f'transform:translate(-50%,-50%);'
                    f'font-size:21px;'
                    f'font-weight:bold;'
                    f'color:#222222;'
                    f'text-shadow: 1px 1px 2px #ffffff, -1px -1px 2px #ffffff,'
                    f'             1px -1px 2px #ffffff, -1px 1px 2px #ffffff;'
                    f'white-space:nowrap;'
                    f'pointer-events:none;'
                    f'">{actual_name}</div>'
                ),
                icon_size=(0, 0),    # no Leaflet-level offset
                icon_anchor=(0, 0),  # anchor at the geographic point
            ),
            tooltip=actual_name,
        ).add_to(label_layer)
    label_layer.add_to(m)

    return

# Map creation

def create_map(customer_df, to_path, to_filename, facility_df, geojson_path, adm2_names, depot_df=None):
    """
    Create a full map containing depots, facilities and customers.

    Elements are separated into FeatureGroups for better control:
      (a) district / province boundary lines  ← added first (bottom)
      (b) district name labels                ← added second
      (c) customer CircleMarkers              ← on top of boundaries
      (d) facility Markers
      (e) depot Markers

    Parameters
    ----------
    customer_df : pd.DataFrame
        Customer DataFrame; must contain Name, Latitude, and Longitude of all nodes
    to_path : str
        Output directory; the coverings JSON is written here
    to_filename: str
        Name of to-be-created .html map file
    facility_df : pd.DataFrame
        Facility DataFrame; must contain Name, Latitude, and Longitude of all nodes
    geojson_path: str
        Path where the .geojson file containing district boundary info is located
    adm2_names : list | None
        District (ADM2) shapeName values to overlay.
    depot_df : pd.DataFrame
        Depot DataFrame; must contain Name, Latitude, and Longitude of all nodes
    """

    # 1. Center map on customer coordinates
    lon = customer_df["Longitude"]
    lat = customer_df["Latitude"]
    center_lat = sum(lat) / len(lat)
    center_lon = sum(lon) / len(lon)

    # 2. define a static mapping for districts whose name might differ between customer_df/facility_df and
    # the shapeFile
    district_mapping = {"Khwaja Hijran (Jilga Nahrin)": "Khwaja Hijran"}

    # 3. Define topographic tile layer (ESRI World Topo Map) – shows terrain/mountains
    m = folium.Map(location=[center_lat, center_lon],
                   zoom_start=10,
                   control_scale=True,
                   tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
                   attr="Tiles © Esri — Esri, DeLorme, NAVTEQ, TomTom, Intermap, iPC, USGS, FAO, NPS, NRCAN, GeoBase, "
                        "Kadaster NL, Ordnance Survey, Esri Japan, METI, Esri China (Hong Kong), and the GIS User Community",)

    # 3.1 Add alternative tile layer (backup style)
    folium.TileLayer('cartodbpositron', name='CartoDB Positron').add_to(m)

    # 4. Add layer containing district boundaries in black
    if adm2_names:
        add_boundary_layers(m, adm2_names or [], district_mapping,
                             adm2_geojson_path=f"{geojson_path}/geoBoundaries-AFG-ADM2.geojson")

    # 5. Add layer containing markers for all customers, facilities, and depots (if passed)
    customer_layer = folium.FeatureGroup(name="Customers", show=True)
    facility_marker_layer = folium.FeatureGroup(name="Facilities", show=True)
    depot_marker_layer = folium.FeatureGroup(name="Depots", show=True)

    # 5.1 Facility markers
    for _, row in facility_df.iterrows():
        f_lat = row["Latitude"]
        f_lon = row["Longitude"]
        site_type = row["Type"]

        if site_type == "greenfield":
            marker_color = "darkred"
        else:
            marker_color = "grey"

        folium.RegularPolygonMarker(location=[f_lat, f_lon], number_of_sides=3, radius=1.5, color=marker_color,
                                    fill=True, fill_color=marker_color, fill_opacity=0.3, popup=f"{row['Name']}"
                                    ).add_to(facility_marker_layer)

    # 5.2 Depot markers
    if depot_df is not None:
        for _, row in depot_df.iterrows():
            d_lat = row["Latitude"]
            d_lon = row["Longitude"]
            folium.Marker(location=[d_lat, d_lon], popup=f"{row['Name']}",
                          icon=folium.Icon(color="black", icon="industry", prefix="fa") ).add_to(depot_marker_layer)

    # 5.3 Customer markers
    for idx, row in customer_df.iterrows():
        name = row["Name"]
        folium.CircleMarker(location=[row["Latitude"], row["Longitude"]], radius=0.1, color='blue', fill=True,
                            fill_opacity=0.3,
                            tooltip=(f"Customer {name}, no. of modeled individuals: {row['No. of modeled individuals']}, "
                                     f"Cell ID: {row['Cell ID']}")).add_to(customer_layer)

    # 5.4 Add point layers to map ---
    customer_layer.add_to(m)
    facility_marker_layer.add_to(m)
    depot_marker_layer.add_to(m)

    # 5.5 Save
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(f"{to_path}/{to_filename}.html")

    return