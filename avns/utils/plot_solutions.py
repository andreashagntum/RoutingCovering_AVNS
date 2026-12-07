"""Plotting utilities for solutions produced by the AVNS.

Two distinct visualization types are provided:

- **Progress plots** (fctn plot_obj_vals / fctn generate_plot): interactive
  Plotly charts showing the objective-value trajectory over AVNS iterations,
  with color-coded markers for local improvements, SA-accepted moves, and
  shaking steps.

- **Map plots** (fctn plot_afg_solutions): Folium-based HTML maps for
  Afghanistan case-study instances that overlay customer locations, selected
  landing sites, depot markers, vehicle routes, and customer–facility
  assignment lines on a satellite base layer.
"""

import os
import random

import folium
import pandas as pd
import plotly.graph_objects as go
from folium import FeatureGroup, LayerControl


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SA_REASON_COLOR = {
    "local_improvement": "green",
    "SA_accepted": "orange",
    # Shaking moves are handled separately and colored black
}

# Human-readable legend labels for each dot color used in progress plots
_COLOR_LABEL = {
    "green": "Local improvement",
    "orange": "SA-accepted (non-improving)",
    "black": "Shaking step",
}

# Ordered list of distinct colors cycled across vehicle routes in map plots
_ROUTE_COLORS = [
    "red", "blue", "green", "purple", "orange", "darkred", "darkblue",
    "darkgreen", "cadetblue", "magenta", "black", "teal",
    "brown", "navy", "indigo", "maroon", "darkorange",
]

# Maximum number of breakpoints kept in the connecting line trace;
# beyond this the line is uniformly sub-sampled to keep file sizes small
_MAX_LINE_PTS = 2000


# ---------------------------------------------------------------------------
# Private helpers — progress plot
# ---------------------------------------------------------------------------


def _reason_to_color(sa_reason):
    """Map an sa_reason string to a marker color.

    Parameters
    ----------
    sa_reason : str
        Acceptance reason as recorded in the VNS history.

    Returns
    -------
    str
        A named color string suitable for Plotly markers.
        Defaults to "gray" for unrecognized reasons.
    """
    return SA_REASON_COLOR.get(sa_reason, "gray")


def _build_progress_series(moves, init_cost):
    """Build per-iteration cost series from the raw move list.

    Iterates over all accepted operator moves and shaking events and builds
    three parallel series used by fctn plot_obj_vals:

    - A connecting line (step function) that tracks the current solution cost
      at every accepted event.
    - Colored dot markers at every accepted event.
    - Shaking event metadata for the vertical dashed lines.

    Uses recorded current costs where available, falling back to deltas for
    older histories.

    Parameters
    ----------
    moves : list of dict
        Move records as stored in the VNS history.  Each dict has at minimum
        iter, operator, and obj_delta.  Non-shaking entries also
        have sa_accepted and sa_reason.
    init_cost : float
        Objective value of the initial constructive solution (iteration 0).

    Returns
    -------
    line_iters : list of int
        Iteration indices for the connecting line.
    line_costs : list of float
        Objective values for the connecting line.
    dot_iters : list of int
        Iteration indices for accepted-move markers.
    dot_costs : list of float
        Objective values for accepted-move markers.
    dot_colors : list of str
        Marker colors corresponding to each dot.
    dot_texts : list of str
        Hover texts corresponding to each dot.
    shaking_iters : list of int
        Iteration indices at which shaking occurred (for vertical lines).
    shaking_texts : list of str
        Hover texts for the shaking vertical-line trace.
    used_deltas : bool
        Whether any plotted cost was reconstructed from a delta.
    """
    current_cost = init_cost

    # Connecting-line series: starts at the constructive solution
    line_iters = [0]
    line_costs = [init_cost]

    dot_iters = []
    dot_costs = []
    dot_colors = []
    dot_texts = []

    shaking_iters = []
    shaking_texts = []
    used_deltas = False

    for move in moves:
        it = move["iter"]
        operator = move["operator"]
        delta = move["obj_delta"]
        delta_str = f"{delta:+.4g}" if delta is not None else "n/a"

        if operator == "shaking":
            # 1. Shaking unconditionally changes the current solution
            if move.get("current_cost") is not None:
                current_cost = move["current_cost"]
            elif delta is not None:
                current_cost += delta
                used_deltas = True
            line_iters.append(it)
            line_costs.append(current_cost)

            shaking_iters.append(it)
            shaking_texts.append(f"Shaking | Δ = {delta_str}")

            # Also record a black dot at the post-shaking position
            dot_iters.append(it)
            dot_costs.append(current_cost)
            dot_colors.append("black")
            dot_texts.append(f"Shaking | Δ = {delta_str}")

        else:
            # 2. Regular operator move: only accepted moves update the current solution
            accepted = move.get("sa_accepted", False)
            sa_reason = move.get("sa_reason", "")

            if accepted and (move.get("current_cost") is not None or delta is not None):
                if move.get("current_cost") is not None:
                    current_cost = move["current_cost"]
                else:
                    current_cost += delta
                    used_deltas = True
                line_iters.append(it)
                line_costs.append(current_cost)

                dot_iters.append(it)
                dot_costs.append(current_cost)
                dot_colors.append(_reason_to_color(sa_reason))
                dot_texts.append(f"Iter {it} | {operator} | Δ = {delta_str} | {sa_reason}")
            elif not accepted and move.get("current_cost") is not None and move["current_cost"] != current_cost:
                current_cost = move["current_cost"]
                line_iters.append(it)
                line_costs.append(current_cost)

    return (line_iters, line_costs,
            dot_iters, dot_costs, dot_colors, dot_texts,
            shaking_iters, shaking_texts, used_deltas)


def _decimate_line(line_iters, line_costs):
    """Reduce the connecting-line series to at most _MAX_LINE_PTS breakpoints.

    Applies uniform-stride sub-sampling when the series exceeds the cap,
    always keeping the first and last points to preserve the overall shape.

    Parameters
    ----------
    line_iters : list of int
        Full iteration-index series.
    line_costs : list of float
        Full cost series, parallel to line_iters.

    Returns
    -------
    line_iters : list of int
        Decimated iteration-index series.
    line_costs : list of float
        Decimated cost series.
    """
    n = len(line_iters)
    if n <= _MAX_LINE_PTS:
        return line_iters, line_costs

    stride = n // _MAX_LINE_PTS
    keep = list(range(0, n, stride))
    if keep[-1] != n - 1:
        keep.append(n - 1)

    return [line_iters[i] for i in keep], [line_costs[i] for i in keep]


def _add_shaking_lines(fig, shaking_iters, y_min, y_max):
    """Add a single NaN-segmented trace for all shaking vertical lines.

    Using one trace with NaN separators is far cheaper than one trace per
    shaking event, which matters when hundreds of shaking steps occur.

    Parameters
    ----------
    fig : go.Figure
        Plotly figure to add the trace to.
    shaking_iters : list of int
        Iteration indices at which shaking occurred.
    y_min : float
        Lower y-axis bound for the vertical lines.
    y_max : float
        Upper y-axis bound for the vertical lines.
    """
    shake_x = []
    shake_y = []
    for si in shaking_iters:
        # NaN-terminated segments produce separate vertical lines in one trace
        shake_x += [si, si, None]
        shake_y += [y_min, y_max, None]

    fig.add_trace(go.Scattergl(
        x=shake_x,
        y=shake_y,
        mode="lines",
        line=dict(color="black", width=1, dash="dash"),
        hoverinfo="skip",
        name="Shaking",
        showlegend=True,
    ))


def _add_dot_traces(fig, dot_iters, dot_costs, dot_colors, dot_texts):
    """Add one marker trace per color group for the accepted-move dots.

    Grouping by color keeps the legend clean and avoids redundant entries.

    Parameters
    ----------
    fig : go.Figure
        Plotly figure to add traces to.
    dot_iters : list of int
        Iteration indices, one per accepted move.
    dot_costs : list of float
        Objective values, one per accepted move.
    dot_colors : list of str
        Marker color for each dot.
    dot_texts : list of str
        Hover text for each dot.
    """
    for color, label in _COLOR_LABEL.items():
        idx = [i for i, c in enumerate(dot_colors) if c == color]
        if not idx:
            continue
        fig.add_trace(go.Scattergl(
            x=[dot_iters[i] for i in idx],
            y=[dot_costs[i] for i in idx],
            mode="markers",
            marker=dict(color=color, size=7, opacity=0.85),
            text=[dot_texts[i] for i in idx],
            hoverinfo="text",
            name=label,
            showlegend=True,
        ))


# ---------------------------------------------------------------------------
# Private helpers — map plot
# ---------------------------------------------------------------------------


def _node_coords(loc, facility_df, depot_df):
    """Look up the (latitude, longitude) of a named route node.

    Parameters
    ----------
    loc : str
        Node name, expected to start with "facil_" or "depot_".
    facility_df : pd.DataFrame
        Facility table with columns Name, Latitude, Longitude.
    depot_df : pd.DataFrame
        Depot table with the same column layout.

    Returns
    -------
    tuple of float
        (latitude, longitude) of the requested node.

    Raises
    ------
    ValueError
        If loc does not start with a recognized prefix.
    """
    if loc.startswith("facil_"):
        row = facility_df.loc[facility_df["Name"] == loc]
        return row["Latitude"].unique()[0], row["Longitude"].unique()[0]
    elif loc.startswith("depot_"):
        row = depot_df.loc[depot_df["Name"] == loc]
        return row["Latitude"].unique()[0], row["Longitude"].unique()[0]
    else:
        raise ValueError(f"Unknown location type: {loc}")


def _facility_marker_color(site_type):
    """Return the marker color for a given facility site type.

    Parameters
    ----------
    site_type : str
        Site classification string, e.g. "brownfield" or "greenfield".

    Returns
    -------
    str
        A named color string understood by Folium.
    """
    if site_type == "brownfield":
        return "darkred"
    elif site_type == "greenfield":
        return "green"
    else:
        return "gray"


def _solution_to_named_routes(sol, depot_df):
    """Convert a CoveringRoutePool solution to lists of named node strings.

    Translates integer node indices into "depot_<idx>" / "facil_<idx>"
    strings that can be matched against the CSV data frames.  Facility indices
    are offset by the number of depots so that they index into facility_df
    correctly.

    Parameters
    ----------
    sol : CoveringRoutePool
        A single AVNS solution.
    depot_df : pd.DataFrame
        Depot data frame; its row count provides the index offset for
        facilities.

    Returns
    -------
    sol_routes : list of list of str
        One list of named node strings per route, including the depot at both
        ends.
    used_facils : set of str
        Names of all facilities that appear in at least one route.
    used_depots : set of str
        Names of all depots that appear in at least one route.
    """
    n_depots = depot_df.shape[0]
    sol_routes = []
    used_facils = []
    used_depots = []

    for route in sol.routes.values():
        depot_name = f"depot_{route.tour[0]}"
        used_depots.append(depot_name)

        named_route = [depot_name]
        for facil_idx in route.tour[1:-1]:
            # Facility indices are offset by the number of depots in the node list
            facil_name = f"facil_{facil_idx - n_depots}"
            used_facils.append(facil_name)
            named_route.append(facil_name)
        named_route.append(depot_name)
        sol_routes.append(named_route)

    return sol_routes, set(used_facils), set(used_depots)


def _add_customer_layer(m, customer_df):
    """Add a toggleable customer-location layer to a Folium map.

    Parameters
    ----------
    m : folium.Map
        Map to add the layer to.
    customer_df : pd.DataFrame
        Customer table with columns Name, Latitude, Longitude,
        No. of modeled individuals, Cell ID.
    """
    customer_group = FeatureGroup(name="Customer locations", show=False)
    for idx in customer_df.index:
        name = customer_df.loc[idx, "Name"]
        folium.CircleMarker(
            location=[customer_df.loc[idx, "Latitude"],
                      customer_df.loc[idx, "Longitude"]],
            radius=0.1,
            color="blue",
            fill=True,
            fill_opacity=0.3,
            tooltip=(
                f"Customer {name}, "
                f"no. of modeled individuals: {customer_df.loc[idx, 'No. of modeled individuals']}, "
                f"Cell ID: {customer_df.loc[idx, 'Cell ID']}"
            ),
        ).add_to(customer_group)
    customer_group.add_to(m)


def _add_facility_layer(m, facility_df, used_facils):
    """Add selected facility markers directly to a Folium map.

    Only facilities whose name appears in used_facils are rendered.
    Marker shape is a filled triangle (3-sided regular polygon); color
    encodes the site type via fctn _facility_marker_color.

    Parameters
    ----------
    m : folium.Map
        Map to add the markers to.
    facility_df : pd.DataFrame
        Facility table with columns Name, Latitude, Longitude,
        Type, ClearName.
    used_facils : set of str
        Names of facilities that are part of the current solution.
    """
    for _, row in facility_df.iterrows():
        if row["Name"] not in used_facils:
            continue
        color = _facility_marker_color(row["Type"])
        folium.RegularPolygonMarker(
            location=[row["Latitude"], row["Longitude"]],
            number_of_sides=3,
            radius=6,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.3,
            popup=f"{row['ClearName']} | {row['Name']}",
        ).add_to(m)


def _add_depot_layer(m, depot_df, used_depots):
    """Add used depot markers directly to a Folium map.

    Only depots whose name appears in used_depots are rendered.

    Parameters
    ----------
    m : folium.Map
        Map to add the markers to.
    depot_df : pd.DataFrame
        Depot table with columns Name, Latitude, Longitude,
        ClearName.
    used_depots : set of str
        Names of depots that are the starting point of at least one route.
    """
    for _, row in depot_df.iterrows():
        if row["Name"] not in used_depots:
            continue
        folium.Marker(
            location=[row["Latitude"], row["Longitude"]],
            popup=f"{row['ClearName']} | {row['Name']}",
            icon=folium.Icon(color="black", icon="industry", prefix="fa"),
        ).add_to(m)


def _add_route_layer(m, sol_routes, facility_df, depot_df, route_colors):
    """Add a toggleable vehicle-route layer to a Folium map.

    Each route is drawn as a colored polyline.  Colors are cycled from
    route_colors so that adjacent routes are visually distinct.

    Parameters
    ----------
    m : folium.Map
        Map to add the layer to.
    sol_routes : list of list of str
        Named route node sequences as produced by fctn _solution_to_named_routes.
    facility_df : pd.DataFrame
        Facility coordinate table.
    depot_df : pd.DataFrame
        Depot coordinate table.
    route_colors : list of str
        Color sequence to cycle over.
    """
    route_group = FeatureGroup(name="Vehicle Routes", show=True)
    for route_idx, route in enumerate(sol_routes):
        color = route_colors[route_idx % len(route_colors)]
        points = [_node_coords(loc, facility_df, depot_df) for loc in route]
        folium.PolyLine(
            points, color=color, weight=3, opacity=0.7,
            tooltip=f"Route {route_idx}",
        ).add_to(route_group)
    route_group.add_to(m)


def _add_covering_layer(m, sol, facility_df, customer_df, depot_df):
    """Add a toggleable customer–facility assignment layer to a Folium map.

    Each assignment is rendered as a thin, semi-transparent grey line
    connecting the facility to its assigned customer.

    Parameters
    ----------
    m : folium.Map
        Map to add the layer to.
    sol : CoveringRoutePool
        Solution whose coverings dict drives the line drawing.
    facility_df : pd.DataFrame
        Facility coordinate table.
    customer_df : pd.DataFrame
        Customer coordinate table with a Name column using the
        "cust_<idx>" naming convention.
    depot_df : pd.DataFrame
        Depot data frame; its row count provides the index offset needed to
        derive facility and customer names from raw node indices.
    """
    n_depots = depot_df.shape[0]
    n_facilities = facility_df.shape[0]

    coverings_group = FeatureGroup(name="Customer Coverings", show=False)
    for facil_idx, cust_indices in sol.coverings.items():
        facil_name = f"facil_{facil_idx - n_depots}"
        facil_row = facility_df.loc[facility_df["Name"] == facil_name]
        if facil_row.empty:
            continue  # Skip if facility not found (should not happen)

        facil_lat = facil_row["Latitude"].values[0]
        facil_lon = facil_row["Longitude"].values[0]

        for cust_idx in cust_indices:
            cust_name = f"cust_{cust_idx - n_facilities - n_depots}"
            cust_row = customer_df.loc[customer_df["Name"] == cust_name]
            if cust_row.empty:
                continue  # Skip if customer not found

            cust_lat = cust_row["Latitude"].values[0]
            cust_lon = cust_row["Longitude"].values[0]

            folium.PolyLine(
                [(facil_lat, facil_lon), (cust_lat, cust_lon)],
                color="#555555",  # Dark grey
                weight=1,
                opacity=0.3,
                tooltip=f"{facil_name} → {cust_name}",
            ).add_to(coverings_group)

    coverings_group.add_to(m)


# ---------------------------------------------------------------------------
# Public API — progress plot
# ---------------------------------------------------------------------------


def plot_obj_vals(vns_history, fig):
    """Plot the objective-value trajectory for a single AVNS run.

    Adds the following traces to fig (all using Scattergl for WebGL
    performance):

    - Dashed vertical lines at every shaking event.
    - A blue step-function line connecting all accepted-solution states.
    - Color-coded dots at every accepted move (green = local improvement,
      orange = SA-accepted, black = shaking step).
    - A purple star at the global-best solution.

    The connecting line is decimated to at most _MAX_LINE_PTS breakpoints
    to keep exported HTML files small; marker traces are never decimated so
    that hover information remains complete.

    Parameters
    ----------
    vns_history : dict
        Full VNS history dict as produced by the AVNS.  Expected keys:

        - constructive_sol : dict with cost
        - best_sol         : dict with cost and found_at_iter
        - moves            : list of move dicts

        Each move dict has at minimum iter, operator, and obj_delta, and
        new histories also have current_cost. Non-shaking entries carry
        sa_accepted and sa_reason. Shaking entries use operator == "shaking" and
        have no sa_accepted key.
    fig : go.Figure
        Plotly figure to add traces to.

    Returns
    -------
    go.Figure
        The updated figure (same object as fig).
    """
    moves = vns_history["moves"]
    init_cost = vns_history["constructive_sol"]["cost"]
    best_cost = vns_history["best_sol"]["cost"]
    best_iter = vns_history["best_sol"]["found_at_iter"]

    # 1. Build per-iteration cost series from the raw move list
    (line_iters, line_costs,
     dot_iters, dot_costs, dot_colors, dot_texts,
     shaking_iters, shaking_texts, used_deltas) = _build_progress_series(moves, init_cost)

    # 2. Decimate the connecting line to limit file size and render time
    line_iters, line_costs = _decimate_line(line_iters, line_costs)

    # 3. Add traces to the figure
    # 3.1 Shaking vertical dashed lines
    if shaking_iters:
        _add_shaking_lines(fig, shaking_iters, min(line_costs), max(line_costs))

    # 3.2 Blue connecting step-function line
    fig.add_trace(go.Scattergl(
        x=line_iters,
        y=line_costs,
        mode="lines",
        line=dict(color="#1f77b4", width=1.5),
        hoverinfo="skip",
        name="Current solution",
        showlegend=True,
    ))

    # 3.3 Accepted-move dots grouped by color for a clean legend
    _add_dot_traces(fig, dot_iters, dot_costs, dot_colors, dot_texts)

    # 3.4 Purple star at the global-best solution
    fig.add_trace(go.Scattergl(
        x=[best_iter],
        y=[best_cost],
        mode="markers",
        marker=dict(color="purple", size=12, symbol="star"),
        text=[f"Global best | cost = {best_cost} | first found at iter {best_iter}"],
        hoverinfo="text",
        name=f"Global best ({best_cost})",
        showlegend=True,
    ))

    # 4. Apply layout settings
    fig.update_layout(
        title="Objective Value vs. Iteration",
        xaxis_title="Iteration",
        yaxis_title="Objective Value",
        template="plotly_white",
        yaxis=dict(type="log", autorange=True, showgrid=True),
        legend=dict(
            title="Legend",
            x=0.85,
            y=0.95,
            traceorder="normal",
            font=dict(family="Arial", size=12, color="black"),
            bgcolor="white",
            bordercolor="black",
            borderwidth=1,
        ),
    )

    if used_deltas:
        fig.add_annotation(
            text="Some objective values were reconstructed from deltas and may be inaccurate.",
            xref="paper", yref="paper", x=0, y=1, xanchor="left", yanchor="top",
            showarrow=False, bgcolor="white", bordercolor="black", borderwidth=1,
        )

    return fig


def generate_plot(covering, run_idx, vns_history, output_base_path):
    """Generate and save the objective-value progress plot for a single run.

    Creates the output directory if it does not exist, builds the Plotly
    figure via fctn plot_obj_vals, and writes it as a self-contained HTML
    file that loads Plotly from a CDN to keep the file size small.

    Parameters
    ----------
    covering : str
        Instance or covering identifier; used in the output file name and
        the plot title.
    run_idx : int
        Run index; used in the output file name and the plot title.
    vns_history : dict
        VNS history dict as described in fctn plot_obj_vals.
    output_base_path : str
        Directory where the HTML file will be written.
    """
    fig = go.Figure()
    plot_obj_vals(vns_history, fig)
    fig.update_layout(
        title=f"Objective Value vs. Iteration — {covering} run {run_idx}",
        showlegend=True,
    )

    os.makedirs(output_base_path, exist_ok=True)
    out_path = f"{output_base_path}/Plot-{run_idx}__{covering}.html"
    fig.write_html(out_path, include_plotlyjs="cdn")  # CDN keeps file size small

    print(f"AVNS progress plot saved to {out_path}.")


# ---------------------------------------------------------------------------
# Public API — map plot
# ---------------------------------------------------------------------------


def plot_afg_solutions(all_solutions, customer_path, base_path, covering,
                       thread_id=None):
    """Plot all solutions of a given Afghanistan case-study instance run.

    For each solution in all_solutions, builds a Folium HTML map with
    the following toggleable layers:

    - **Customer locations** (hidden by default): small blue circles.
    - **Selected facilities**: color-coded triangles (brownfield = dark red,
      greenfield = green, other = grey).
    - **Used depots**: black factory icons.
    - **Vehicle routes** (visible by default): colored polylines, one per
      route.
    - **Customer coverings** (hidden by default): thin grey lines connecting
      each facility to its assigned customers.

    An Esri World Imagery satellite tile layer is added as an alternative
    base map.

    Parameters
    ----------
    all_solutions : list of CoveringRoutePool
        Solutions to visualize, typically the best solution per run.
    customer_path : str
        Directory containing the instance CSV files named
        <covering>_facilities.csv, <covering>_depots.csv, and
        <covering>_customers.csv.
    base_path : str
        Root output directory.  Maps are saved under
        <base_path>/Visualizations/.
    covering : str
        Instance identifier used for both CSV file names and output file names.
    thread_id : int or None, optional
        When provided, the thread ID is prepended to the output file name to
        avoid collisions in multi-threaded runs.
    """

    # 1. Load instance data
    facility_df = pd.read_csv(f"{customer_path}/{covering}_facilities.csv",
                               sep=";", decimal=",")
    depot_df = pd.read_csv(f"{customer_path}/{covering}_depots.csv",
                            sep=";", decimal=",")
    customer_df = pd.read_csv(f"{customer_path}/{covering}_customers.csv",
                               sep=";", decimal=",")

    # 1.1 Compute map center from customer coordinates
    center_lat = customer_df["Latitude"].mean()
    center_lon = customer_df["Longitude"].mean()

    # 1.2 Shuffle the route color list so adjacent routes look distinct
    route_colors = _ROUTE_COLORS.copy()
    random.shuffle(route_colors)

    # 2. Build one map per solution
    for i, sol in all_solutions.items():

        # 2.1 Convert integer node indices to named strings and collect
        # the sets of used facilities and depots for marker filtering
        sol_routes, used_facils, used_depots = _solution_to_named_routes(
            sol, depot_df,
        )

        # 2.2 Create the base Folium map
        m = folium.Map(location=[center_lat, center_lon],
                       zoom_start=7, control_scale=True)

        # 2.3 Add Esri satellite imagery as an optional base layer
        folium.TileLayer(
            tiles=(
                "https://server.arcgisonline.com/ArcGIS/rest/services/"
                "World_Imagery/MapServer/tile/{z}/{y}/{x}"
            ),
            attr="Esri",
            name="Esri Satellite",
            overlay=False,
            control=True,
        ).add_to(m)

        # 2.4 Add all data layers
        _add_customer_layer(m, customer_df)
        _add_facility_layer(m, facility_df, used_facils)
        _add_depot_layer(m, depot_df, used_depots)
        _add_route_layer(m, sol_routes, facility_df, depot_df, route_colors)
        _add_covering_layer(m, sol, facility_df, customer_df, depot_df)

        LayerControl().add_to(m)

        # 2.5 Save the map to disk
        os.makedirs(f"{base_path}/Visualizations", exist_ok=True)

        if thread_id is None:
            out_path = f"{base_path}/Visualizations/Plot-{i + 1}__{covering}.html"
        else:
            out_path = (
                f"{base_path}/Visualizations/"
                f"Thread-{thread_id}_Plot-{i + 1}__{covering}.html"
            )

        m.save(out_path)
        print(f"Map plot of solution saved to {out_path}")