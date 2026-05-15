"""Utility functions for geographic computations on raster grids.

Provides slope and curvature estimation from elevation data, district polygon rasterization, and vectorized haversine
distance calculation.
"""

import numpy as np
from affine import Affine
from rasterio.features import rasterize
from scipy.ndimage import gaussian_filter


def compute_slope_matrix_from_latlon(elevation_grid, lat_grid, lng_grid):
    """Compute slope in degrees for each cell of an elevation grid.

    Uses central differences for interior cells, with horizontal and vertical spacing derived from the per-cell
    lat/lon grids via the haversine formula. Border cells are padded by replicating the nearest interior gradient value.

    Parameters
    ----------
    elevation_grid : np.ndarray
        2-D array of elevation values in metres, shape (H, W)
    lat_grid : np.ndarray
        1-D array of latitudes in degrees, length H (one value per row)
    lng_grid : np.ndarray
        1-D array of longitudes in degrees, length W (one value per column)

    Returns
    -------
    slope_deg : np.ndarray
        2-D array of slope values in degrees, shape (H, W)
    """
    elev = np.asarray(elevation_grid, dtype=float)
    lat = np.asarray(lat_grid, dtype=float)
    lon = np.asarray(lng_grid, dtype=float)

    H, W = elev.shape
    if lat.shape[0] != H or lon.shape[0] != W:
        raise ValueError(
            f"lat_grid length {lat.shape[0]} does not match elevation rows {H}, "
            f"lng_grid length {lon.shape[0]} does not match elevation cols {W}"
        )

    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)

    # East–west distances: haversine between left and right neighbors for each interior column
    lat_center = lat_rad[:, np.newaxis]   # (H, 1) — broadcast over columns
    lon_left = lon_rad[np.newaxis, :-2]   # (1, W-2)
    lon_right = lon_rad[np.newaxis, 2:]   # (1, W-2)
    dlon = lon_right - lon_left
    a_ew = (np.cos(lat_center) * np.sin(dlon / 2)) ** 2
    dist_ew = 2 * 6_371_008.8 * np.arcsin(np.sqrt(a_ew))  # metres, shape (H, W-2)
    dzdx_interior = (elev[:, 2:] - elev[:, :-2]) / dist_ew

    # North–south distances: haversine between top and bottom neighbors for each interior row
    lat_top = lat_rad[:-2, np.newaxis]    # (H-2, 1)
    lat_bottom = lat_rad[2:, np.newaxis]  # (H-2, 1)
    dlat = lat_bottom - lat_top
    a_ns = np.sin(dlat / 2) ** 2
    dist_ns = 2 * 6_371_008.8 * np.arcsin(np.sqrt(a_ns))  # metres, shape (H-2, 1)
    dzdy_interior = (elev[2:, :] - elev[:-2, :]) / dist_ns

    # Pad back to full grid shape by replicating border gradients
    dzdx = np.pad(dzdx_interior, ((0, 0), (1, 1)), mode="edge")
    dzdy = np.pad(dzdy_interior, ((1, 1), (0, 0)), mode="edge")

    slope_rad = np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2))
    return np.degrees(slope_rad)


def rasterize_districts(districts, elevation_grid, lat_grid, lng_grid):
    """Rasterize district polygons to a boolean mask aligned with an elevation grid.

    Parameters
    ----------
    districts : gpd.GeoDataFrame
        District polygons; reprojected to EPSG:4326 if needed
    elevation_grid : np.ndarray
        2-D array whose shape defines the output mask dimensions
    lat_grid : np.ndarray
        1-D array of latitudes in degrees, length H
    lng_grid : np.ndarray
        1-D array of longitudes in degrees, length W

    Returns
    -------
    mask : np.ndarray
        Boolean 2-D array of shape (H, W); True where a cell falls inside a district
    """
    if districts.crs.to_epsg() != 4326:
        districts = districts.to_crs(epsg=4326)

    # Grid cell size in degrees (assumed uniform)
    res_lat = abs(lat_grid[1] - lat_grid[0])
    res_lon = abs(lng_grid[1] - lng_grid[0])

    # Affine transform anchored in the top-left corner of the top-left cell
    transform = (
        Affine.translation(lng_grid.min() - res_lon / 2, lat_grid.max() + res_lat / 2)
        * Affine.scale(res_lon, -res_lat)
    )

    mask = rasterize(
        [(geom, 1) for geom in districts.geometry],
        out_shape=elevation_grid.shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)

    return mask


def compute_curvature_geo(elevation_grid, latitudes_grid, longitudes_grid, smooth_sigma=1):
    """Compute approximate planform curvature from an elevation grid.

    Uses the standard curvature formula with geographic (metre-based) spacing derived from the mean latitude. A Gaussian
    pre-smoothing step reduces quantization noise before gradient computation.

    A small epsilon (1e-12) is added to the denominator to avoid division by zero on perfectly flat areas. Output is
    clamped to [-0.1, 0.1] to suppress extreme spikes near data artifacts.

    Parameters
    ----------
    elevation_grid : np.ndarray
        2-D array of elevation values in metres
    latitudes_grid : np.ndarray
        1-D array of latitudes in degrees
    longitudes_grid : np.ndarray
        1-D array of longitudes in degrees
    smooth_sigma : float
        Standard deviation of the Gaussian smoothing kernel applied before
        gradient computation; larger values reduce noise at the cost of detail

    Returns
    -------
    curvature : np.ndarray
        2-D array of planform curvature values in 1/m, clamped to [-0.1, 0.1]
    """
    R = 6_371_000.0  # Earth radius in metres
    lat_mean = np.deg2rad(np.mean(latitudes_grid))

    # Convert mean angular grid spacing to metres
    dlat = np.abs(np.gradient(np.deg2rad(latitudes_grid))).mean()
    dlon = np.abs(np.gradient(np.deg2rad(longitudes_grid))).mean()
    dy = R * dlat
    dx = R * np.cos(lat_mean) * dlon

    # Smooth elevation to reduce quantisation noise before differentiation
    z = gaussian_filter(elevation_grid.astype(np.float32), sigma=smooth_sigma)

    # First derivatives
    dz_dy, dz_dx = np.gradient(z, dy, dx)

    # Second derivatives
    d2z_dyy, d2z_dyx = np.gradient(dz_dy, dy, dx)
    d2z_dxy, d2z_dxx = np.gradient(dz_dx, dy, dx)

    # Standard planform curvature formula
    num = (
        d2z_dxx * (1 + dz_dy ** 2)
        - 2 * dz_dx * dz_dy * d2z_dxy
        + d2z_dyy * (1 + dz_dx ** 2)
    )
    den = (1 + dz_dx ** 2 + dz_dy ** 2) ** 1.5 + 1e-12

    curvature = num / den
    curvature = np.nan_to_num(curvature, nan=0.0, posinf=0.0, neginf=0.0)
    curvature = np.clip(curvature, -0.1, 0.1)

    return curvature


def haversine_vectorized(lat1, lon1, lat2, lon2):
    """Compute pairwise haversine distances between two sets of coordinates.

    Parameters
    ----------
    lat1 : np.ndarray
        Latitudes of the first point set in degrees, shape (M,)
    lon1 : np.ndarray
        Longitudes of the first point set in degrees, shape (M,)
    lat2 : np.ndarray
        Latitudes of the second point set in degrees, shape (N,)
    lon2 : np.ndarray
        Longitudes of the second point set in degrees, shape (N,)

    Returns
    -------
    distances : np.ndarray
        Distance matrix in km, shape (M, N)
    """
    R = 6371.0  # Earth radius in km

    # Reshape to column/row vectors for broadcasting over all (M, N) pairs
    lat1 = np.radians(lat1).reshape(-1, 1)
    lon1 = np.radians(lon1).reshape(-1, 1)
    lat2 = np.radians(lat2).reshape(1, -1)
    lon2 = np.radians(lon2).reshape(1, -1)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))