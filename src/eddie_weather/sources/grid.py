# Copyright © 2026 Geospatial Research Institute Toi Hangarau
# LICENSE: https://github.com/GeospatialResearch/EDDIE_Weather/blob/main/LICENSE
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

"""
Selecting from regular latitude/longitude grids: the cells nearest points, the cells overlapping an area, and the box
of whole cells an area touches. Shared by every source on such a grid.
"""
from typing import Mapping, Sequence, Tuple

import numpy as np
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
import xarray as xr

from eddie_weather.errors import RequestError
from eddie_weather.request import WeatherRequest


def step(coordinate: np.ndarray) -> float:
    """
    Return a regular coordinate's step, negative if it descends.

    Parameters
    ----------
    coordinate : np.ndarray
        Cell centres.

    Returns
    -------
    float
        The step between neighbouring centres.

    Raises
    ------
    RequestError
        If there are fewer than two centres.
    """
    if coordinate.size < 2:
        raise RequestError("A grid needs at least two cells along each axis")
    return float(coordinate[1] - coordinate[0])


def overlapping(centres: np.ndarray, low: float, high: float) -> np.ndarray:
    """
    Return the indices of the cells overlapping ``[low, high]``.

    Parameters
    ----------
    centres : np.ndarray
        Cell centres, ascending or descending.
    low : float
        The lower bound.
    high : float
        The upper bound.

    Returns
    -------
    np.ndarray
        Indices, in file order.
    """
    half = abs(step(centres)) / 2
    # A cell that only touches the bound, within rounding, does not overlap it: a snapped box keeps its own cells.
    tolerance = half * 1e-6
    return np.flatnonzero((centres + half > low + tolerance) & (centres - half < high - tolerance))


def covering_edges(centres: np.ndarray, low: float, high: float) -> Tuple[float, float]:
    """
    Return the outer edges of the cells overlapping ``[low, high]``.

    Parameters
    ----------
    centres : np.ndarray
        Cell centres.
    low : float
        The lower bound.
    high : float
        The upper bound.

    Returns
    -------
    Tuple[float, float]
        The low and high edges; ``(low, high)`` itself if no cell overlaps.
    """
    selected = centres[overlapping(centres, low, high)]
    if selected.size == 0:
        return low, high
    half = abs(step(centres)) / 2
    return float(selected.min() - half), float(selected.max() + half)


def snap_to_cells(request: WeatherRequest, geometry: BaseGeometry, lat: np.ndarray,
                  lon: np.ndarray) -> WeatherRequest:
    """
    Widen an area request to the box of whole grid cells it touches. Points are returned unchanged.

    Parameters
    ----------
    request : WeatherRequest
        The request.
    geometry : BaseGeometry
        The request's place, in the grid's longitudes.
    lat : np.ndarray
        The grid's latitude cell centres.
    lon : np.ndarray
        The grid's longitude cell centres.

    Returns
    -------
    WeatherRequest
        The request with its place replaced by the box of cells.
    """
    if request.is_points:
        return request
    lat_edges = covering_edges(lat, *geometry.bounds[1::2])
    lon_edges = covering_edges(lon, *geometry.bounds[0::2])
    snapped = box(lon_edges[0], lat_edges[0], lon_edges[1], lat_edges[1])
    return WeatherRequest(request.variables, snapped, request.start, request.end, request.frequency, request.source)


def select_cells(dataset: xr.Dataset, request: WeatherRequest, geometry: BaseGeometry, names: Mapping[str, str],
                 source_id: str) -> xr.Dataset:
    """
    Select a request's cells from a dataset on a regular grid, and rename its coordinates to ``lat`` and ``lon``.

    Points get the cell nearest each, along a ``point`` dimension, with the asked-for location in ``requested_lon``
    and ``requested_lat``. An area gets every cell that overlaps it.

    Parameters
    ----------
    dataset : xr.Dataset
        The data, with 1-D latitude and longitude coordinates.
    request : WeatherRequest
        The request.
    geometry : BaseGeometry
        The request's place, in the dataset's longitudes.
    names : Mapping[str, str]
        The dataset's names for ``lat`` and ``lon``.
    source_id : str
        The source, for error messages.

    Returns
    -------
    xr.Dataset
        The selected cells.

    Raises
    ------
    RequestError
        If a point is more than one grid cell from any cell centre.
    """
    lat, lon = dataset[names["lat"]].values, dataset[names["lon"]].values
    if request.is_points:
        shifted = [(point.x, point.y) for point in getattr(geometry, "geoms", [geometry])]
        lat_index, lon_index = _nearest(lat, lon, shifted, request.points, source_id)
        selected = dataset.isel({names["lat"]: xr.DataArray(lat_index, dims="point"),
                                 names["lon"]: xr.DataArray(lon_index, dims="point")})
        selected = selected.assign_coords(requested_lon=("point", [x for x, _ in request.points]),
                                          requested_lat=("point", [y for _, y in request.points]))
    else:
        selected = dataset.isel({names["lat"]: overlapping(lat, *geometry.bounds[1::2]),
                                 names["lon"]: overlapping(lon, *geometry.bounds[0::2])})
    return selected.rename({names["lat"]: "lat", names["lon"]: "lon"})


def _nearest(lat: np.ndarray, lon: np.ndarray, shifted: Sequence[Tuple[float, float]],
             asked: Sequence[Tuple[float, float]], source_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return the indices of the cells nearest each point, refusing points off the grid.

    Parameters
    ----------
    lat : np.ndarray
        Latitude cell centres.
    lon : np.ndarray
        Longitude cell centres.
    shifted : Sequence[Tuple[float, float]]
        The points as (lon, lat), in the grid's longitudes.
    asked : Sequence[Tuple[float, float]]
        The points as asked for, for the error message.
    source_id : str
        The source, for the error message.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Latitude and longitude indices, one per point.

    Raises
    ------
    RequestError
        If a point is more than one grid cell from any cell centre.
    """
    lons = np.array([x for x, _ in shifted])
    lats = np.array([y for _, y in shifted])
    lon_index = np.abs(lon[None, :] - lons[:, None]).argmin(axis=1)
    lat_index = np.abs(lat[None, :] - lats[:, None]).argmin(axis=1)
    too_far = (np.abs(lon[lon_index] - lons) > abs(step(lon))) | (np.abs(lat[lat_index] - lats) > abs(step(lat)))
    if too_far.any():
        off_grid = [asked[index] for index in np.flatnonzero(too_far)]
        raise RequestError(f"Point(s) {off_grid} are off the grid of source {source_id!r}")
    return lat_index, lon_index
