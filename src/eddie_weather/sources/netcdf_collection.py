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
A source over a declared set of NetCDF files: model output on local disk, on a network share, or behind OPeNDAP.

The files are opened lazily as one dataset (``xarray.open_mfdataset``), so an extract reads only the chunks it needs.
This version handles regular latitude/longitude grids (1-D ``lat`` and ``lon`` coordinates); projected grids such as
WRF's native Lambert conformal grid come later.
"""
from dataclasses import dataclass
import glob
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
import xarray as xr

from eddie_weather.errors import RequestError
from eddie_weather.request import WeatherRequest
from eddie_weather.sources.base import BaseSource, SourceInfo, to_source_longitudes
from eddie_weather.variables import VARIABLES


@dataclass(frozen=True)
class CollectionVariable:
    """
    How one vocabulary variable is read from the files: ``value = file_value * scale + offset``.

    Attributes
    ----------
    name : str
        The variable's name in the files, e.g. ``pr``.
    scale : float
        Multiplies the file value, e.g. 3600 for an hourly mean flux in kg m-2 s-1 to mm per hour.
    offset : float
        Then added, e.g. -273.15 for kelvin to degrees Celsius.
    """

    name: str
    scale: float = 1.0
    offset: float = 0.0


class NetcdfCollection(BaseSource):  # pylint: disable=too-many-instance-attributes
    """A source over a set of NetCDF files holding one gridded product, on a regular latitude/longitude grid."""

    def __init__(self, id: str, paths: Union[str, Sequence[str]],  # pylint: disable=redefined-builtin
                 variables: Mapping[str, Union[str, Mapping[str, Any], CollectionVariable]], *,
                 title: str, frequency: str, license: str,  # pylint: disable=redefined-builtin
                 attribution: str, version: str = "1", redistribution: bool = True, time_label: str = "start",
                 cache: bool = False, lat: str = "lat", lon: str = "lon", time: str = "time") -> None:
        """
        Declare a collection. Nothing is opened until the collection is first described or fetched from.

        Parameters
        ----------
        id : str
            The registry id.
        paths : Union[str, Sequence[str]]
            A glob pattern, or a list of paths or OPeNDAP URLs.
        variables : Mapping[str, Union[str, Mapping[str, Any], CollectionVariable]]
            For each vocabulary name, the file variable: its name alone, or ``{"name", "scale", "offset"}``.
        title : str
            A human-readable name.
        frequency : str
            The time step of the files, e.g. ``1h``.
        license : str
            The data licence.
        attribution : str
            The attribution text the licence requires.
        version : str
            The dataset version.
        redistribution : bool
            Whether the licence allows serving the data onward.
        time_label : str
            What a time stamp marks for interval values: ``start``, ``middle`` or ``end``.
        cache : bool
            Whether to cache extracts locally; worth it for remote files (e.g. OPeNDAP), not for local ones.
        lat : str
            The latitude coordinate's name in the files.
        lon : str
            The longitude coordinate's name in the files.
        time : str
            The time coordinate's name in the files.

        Raises
        ------
        RequestError
            If a variable is not in the vocabulary.
        """
        unknown = sorted(set(variables) - set(VARIABLES))
        if unknown:
            raise RequestError(f"Collection {id!r} maps unknown variable(s) {unknown}")
        self._id = id
        self._paths = paths
        self._variables = {name: _collection_variable(spec) for name, spec in variables.items()}
        self._meta = {"title": title, "frequency": frequency, "license": license, "attribution": attribution,
                      "version": version, "redistribution": redistribution, "time_label": time_label}
        self._coords = {"lat": lat, "lon": lon, "time": time}
        self.cacheable = cache
        self._dataset: Optional[xr.Dataset] = None
        self._info: Optional[SourceInfo] = None
        self._lock = threading.Lock()

    @property
    def id(self) -> str:
        """
        The registry id.

        Returns
        -------
        str
            The id given when declared.
        """
        return self._id

    def describe(self) -> SourceInfo:
        """
        Return what the collection holds, reading its extent and period from the files on first use.

        Returns
        -------
        SourceInfo
            The description.
        """
        if self._info is None:
            dataset = self._open()
            lat, lon = dataset[self._coords["lat"]].values, dataset[self._coords["lon"]].values
            half_lat, half_lon = abs(_step(lat)) / 2, abs(_step(lon)) / 2
            times = pd.DatetimeIndex(dataset[self._coords["time"]].values)
            self._info = SourceInfo(
                id=self._id, variables=tuple(self._variables),
                bbox=(float(lon.min() - half_lon), float(lat.min() - half_lat),
                      float(lon.max() + half_lon), float(lat.max() + half_lat)),
                time_start=times.min(), time_end=times.max(), **self._meta)
        return self._info

    def snap(self, request: WeatherRequest) -> WeatherRequest:
        """
        Widen an area request to the edges of the grid cells it touches, so near-identical areas share a cache entry.

        Parameters
        ----------
        request : WeatherRequest
            The request.

        Returns
        -------
        WeatherRequest
            A point request unchanged; an area request as the box of whole cells covering it.
        """
        if request.is_points:
            return request
        lat, lon = self._grid()
        geometry = to_source_longitudes(request.where, self.describe().bbox)
        lat_edges = _covering_edges(lat, *geometry.bounds[1::2])
        lon_edges = _covering_edges(lon, *geometry.bounds[0::2])
        snapped = box(lon_edges[0], lat_edges[0], lon_edges[1], lat_edges[1])
        return WeatherRequest(request.variables, snapped, request.start, request.end, request.frequency,
                              request.source)

    def fetch(self, request: WeatherRequest) -> xr.Dataset:
        """
        Return the request's variables, cells and period, in the vocabulary's names and units.

        Points get the cell nearest each, along a ``point`` dimension, with the asked-for location in
        ``requested_lon`` and ``requested_lat``. An area gets every cell that overlaps it.

        Parameters
        ----------
        request : WeatherRequest
            A request this collection covers.

        Returns
        -------
        xr.Dataset
            The data, with ``lat``, ``lon`` and ``time`` coordinates and provenance attributes.

        Raises
        ------
        RequestError
            If a point is more than one grid cell from any cell centre.
        """
        info = self.describe()
        names = self._coords
        dataset = self._open()[[self._variables[name].name for name in request.variables]]
        times = dataset[names["time"]].values
        in_period = (times >= request.start.to_datetime64()) & (times < request.end.to_datetime64())
        dataset = dataset.isel({names["time"]: np.flatnonzero(in_period)})
        geometry = to_source_longitudes(request.where, info.bbox)
        if request.is_points:
            dataset = self._select_points(dataset, geometry, request.points)
        else:
            lat, lon = self._grid()
            dataset = dataset.isel({names["lat"]: _overlapping(lat, *geometry.bounds[1::2]),
                                    names["lon"]: _overlapping(lon, *geometry.bounds[0::2])})
        dataset = dataset.rename({names["lat"]: "lat", names["lon"]: "lon", names["time"]: "time"})
        result = xr.Dataset(attrs=info.global_attrs())
        for name in request.variables:
            spec = self._variables[name]
            values = dataset[spec.name] * spec.scale + spec.offset if (spec.scale, spec.offset) != (1, 0) \
                else dataset[spec.name]
            result[name] = values.assign_attrs(VARIABLES[name].attrs())
        return result

    def _select_points(self, dataset: xr.Dataset, geometry: BaseGeometry,
                       points: List[Tuple[float, float]]) -> xr.Dataset:
        """
        Select the cell nearest each point, refusing points off the grid.

        Parameters
        ----------
        dataset : xr.Dataset
            The collection, already cut to the variables and period.
        geometry : BaseGeometry
            The requested points, in the source's longitudes.
        points : List[Tuple[float, float]]
            The requested points as asked for, for ``requested_lon`` and ``requested_lat``.

        Returns
        -------
        xr.Dataset
            One cell per point along a ``point`` dimension.

        Raises
        ------
        RequestError
            If a point is more than one grid cell from any cell centre.
        """
        names = self._coords
        lat, lon = self._grid()
        shifted = [(point.x, point.y) for point in getattr(geometry, "geoms", [geometry])]
        lons = np.array([x for x, _ in shifted])
        lats = np.array([y for _, y in shifted])
        lon_index = np.abs(lon[None, :] - lons[:, None]).argmin(axis=1)
        lat_index = np.abs(lat[None, :] - lats[:, None]).argmin(axis=1)
        too_far = (np.abs(lon[lon_index] - lons) > abs(_step(lon))) | (np.abs(lat[lat_index] - lats) > abs(_step(lat)))
        if too_far.any():
            off_grid = [points[index] for index in np.flatnonzero(too_far)]
            raise RequestError(f"Point(s) {off_grid} are off the grid of source {self._id!r}")
        selected = dataset.isel({names["lat"]: xr.DataArray(lat_index, dims="point"),
                                 names["lon"]: xr.DataArray(lon_index, dims="point")})
        return selected.assign_coords(requested_lon=("point", [x for x, _ in points]),
                                      requested_lat=("point", [y for _, y in points]))

    def _open(self) -> xr.Dataset:
        """
        Open the files lazily as one dataset, once.

        Returns
        -------
        xr.Dataset
            The whole collection, not loaded.

        Raises
        ------
        RequestError
            If the paths match no files.
        """
        with self._lock:
            if self._dataset is None:
                paths = sorted(glob.glob(self._paths)) if isinstance(self._paths, str) else list(self._paths)
                if not paths:
                    raise RequestError(f"Collection {self._id!r} matches no files: {self._paths!r}")
                self._dataset = xr.open_mfdataset(paths, combine="by_coords", chunks={}, data_vars="minimal",
                                                  coords="minimal", compat="override", join="override")
            return self._dataset

    def _grid(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the grid's cell-centre coordinates.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Latitudes and longitudes, in file order.
        """
        dataset = self._open()
        return dataset[self._coords["lat"]].values, dataset[self._coords["lon"]].values


def _collection_variable(spec: Union[str, Mapping[str, Any], CollectionVariable]) -> CollectionVariable:
    """
    Read one variable mapping.

    Parameters
    ----------
    spec : Union[str, Mapping[str, Any], CollectionVariable]
        A file variable name, a ``{"name", "scale", "offset"}`` mapping, or a ``CollectionVariable``.

    Returns
    -------
    CollectionVariable
        The mapping.
    """
    if isinstance(spec, CollectionVariable):
        return spec
    if isinstance(spec, str):
        return CollectionVariable(spec)
    return CollectionVariable(**dict(spec))


def _step(coordinate: np.ndarray) -> float:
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


def _overlapping(centres: np.ndarray, low: float, high: float) -> np.ndarray:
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
    half = abs(_step(centres)) / 2
    # A cell that only touches the bound, within rounding, does not overlap it: a snapped box keeps its own cells.
    tolerance = half * 1e-6
    return np.flatnonzero((centres + half > low + tolerance) & (centres - half < high - tolerance))


def _covering_edges(centres: np.ndarray, low: float, high: float) -> Tuple[float, float]:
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
    selected = centres[_overlapping(centres, low, high)]
    if selected.size == 0:
        return low, high
    half = abs(_step(centres)) / 2
    return float(selected.min() - half), float(selected.max() + half)


def load_collection(spec: Mapping[str, Any]) -> NetcdfCollection:
    """
    Declare a collection from its configuration entry.

    Parameters
    ----------
    spec : Mapping[str, Any]
        The keyword arguments of ``NetcdfCollection``, as in the sources file.

    Returns
    -------
    NetcdfCollection
        The collection.
    """
    arguments: Dict[str, Any] = {key: value for key, value in spec.items() if key != "type"}
    return NetcdfCollection(**arguments)
