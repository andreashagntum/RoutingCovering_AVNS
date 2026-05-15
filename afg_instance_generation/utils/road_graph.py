"""Helper function that snaps all rows of a DataFrame to a road-network graph.
"""
import numpy as np


def batch_snap(df, transformer, kdtree, max_snapping_dist = 10**10):
    """Snap rows from DataFrame df to a road network, described by a scipy.spatial.cKDTree constructed from a road-network
    graph. Each row in df must have entries Name, Latitude, and Longitude.

    Parameters
    ----------
    df : DataFrame
        Dataframe containing node names, and their position (as latitude/longitude)
    transformer : pyproj.Transformer
        Coordinate transformer from WGS84 to the projected CRS used by the road network
    kdtree : scipy.spatial.cKDTree
        KD-tree built from road network node coordinates for nearest-neighbor lookup
    max_snapping_dist: float
        Maximum snapping distance; any nodes snapped further away than this value are instead snapping to the dummy node -1

    Returns
    -------
    snap: dict
        Mapping of node names (from df["Name"]) to the index of their snapped-to road network node (in transformer)
    """

    # Expect columns: Name, Longitude, Latitude
    dfu = df.drop_duplicates(subset="Name")
    lons = dfu["Longitude"].to_numpy()
    lats = dfu["Latitude"].to_numpy()
    names = dfu["Name"].to_numpy()

    xs, ys = transformer.transform(lons, lats)
    pts = np.column_stack([xs, ys])

    dists, idxs = kdtree.query(pts)  # vectorized
    for it in range(len(idxs)):
        dist = dists[it]
        if dist > max_snapping_dist:
            idxs[it] = -1


    # name -> graph vertex id (integer)
    snap = {name: int(idx) for name, idx in zip(names, idxs)}, {name: dist for name, dist in zip(names, dists)}
    return snap
