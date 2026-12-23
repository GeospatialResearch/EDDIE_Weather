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
WRF's native Lambert conformal grid are read through envlib (``sources.envlib``) or come later.
"""
import glob
import threading
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr

from eddie_weather.errors import RequestError
from eddie_weather.request import WeatherRequest
from eddie_weather.sources.base import (BaseSource, CollectionVariable, SourceInfo, collection_variable,
                                        to_source_longitudes, to_vocabulary)
from eddie_weather.sources.grid import select_cells, snap_to_cells, step
from eddie_weather.variables import VARIABLES

__all__ = ["CollectionVariable", "NetcdfCollection", "load_collection"]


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
        self._variables = {name: collection_variable(spec) for name, spec in variables.items()}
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
            half_lat, half_lon = abs(step(lat)) / 2, abs(step(lon)) / 2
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
        return snap_to_cells(request, to_source_longitudes(request.where, self.describe().bbox), lat, lon)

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
        dataset = select_cells(dataset, request, to_source_longitudes(request.where, info.bbox), names, self._id)
        dataset = dataset.rename({names["time"]: "time"})
        return to_vocabulary(dataset, request.variables, self._variables, info)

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
