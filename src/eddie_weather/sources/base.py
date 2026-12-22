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

"""The interface every weather data source implements, and a base class giving the parts most sources share."""
import abc
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Tuple, runtime_checkable

import pandas as pd
from pandas.tseries.frequencies import to_offset
from shapely import affinity
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
import xarray as xr

from eddie_weather.request import WeatherRequest


@dataclass(frozen=True)
class SourceInfo:  # pylint: disable=too-many-instance-attributes  # a plain record of a source's terms
    """
    What a source holds, and on what terms.

    Attributes
    ----------
    id : str
        The source's registry id, e.g. ``era5`` or ``envlib:wrf-3km-nz``.
    title : str
        A human-readable name.
    variables : Tuple[str, ...]
        The vocabulary names it can return.
    frequency : str
        Its native time step, as a pandas frequency string, e.g. ``1h``.
    bbox : Tuple[float, float, float, float]
        Its extent as (min_lon, min_lat, max_lon, max_lat), WGS84. Longitudes may run past 180 for a domain that
        crosses the antimeridian.
    time_start : pd.Timestamp
        Its first time step, UTC.
    time_end : pd.Timestamp
        Its last time step, UTC. The data covers up to ``time_end`` plus one ``frequency``.
    license : str
        The data licence, e.g. ``CC-BY-4.0``.
    attribution : str
        The attribution text the licence requires on anything made from the data.
    version : str
        The dataset version, part of every cache key, so a new version is never mixed with an old one.
    redistribution : bool
        Whether the licence allows serving the data onward to callers outside this instance.
    time_label : str
        What a time stamp marks for an interval value: ``start``, ``middle`` or ``end`` of its time step.
    """

    id: str
    title: str
    variables: Tuple[str, ...]
    frequency: str
    bbox: Tuple[float, float, float, float]
    time_start: pd.Timestamp
    time_end: pd.Timestamp
    license: str
    attribution: str
    version: str = "1"
    redistribution: bool = True
    time_label: str = "start"

    @property
    def time_step(self) -> pd.DateOffset:
        """
        The native time step.

        Returns
        -------
        pd.DateOffset
            ``frequency`` as a pandas offset.
        """
        return to_offset(self.frequency)

    @property
    def coverage_end(self) -> pd.Timestamp:
        """
        The first time after the data: ``time_end`` plus one time step.

        Returns
        -------
        pd.Timestamp
            The (exclusive) end of the data.
        """
        return self.time_end + self.time_step

    def to_dict(self) -> Dict[str, Any]:
        """
        Return the description as JSON-safe values, for the service and for cache manifests.

        Returns
        -------
        Dict[str, Any]
            Every attribute, with times in ISO 8601.
        """
        return {"id": self.id, "title": self.title, "variables": list(self.variables), "frequency": self.frequency,
                "bbox": list(self.bbox), "time_start": self.time_start.isoformat(),
                "time_end": self.time_end.isoformat(), "license": self.license, "attribution": self.attribution,
                "version": self.version, "redistribution": self.redistribution, "time_label": self.time_label}

    def global_attrs(self) -> Dict[str, str]:
        """
        Return the provenance attributes every dataset from this source carries.

        Returns
        -------
        Dict[str, str]
            ``source``, ``source_title``, ``dataset_version``, ``license``, ``attribution`` and ``time_label``.
        """
        return {"source": self.id, "source_title": self.title, "dataset_version": self.version,
                "license": self.license, "attribution": self.attribution, "time_label": self.time_label}


@runtime_checkable
class WeatherSource(Protocol):
    """The interface every source implements."""

    #: Whether extracts from this source are worth caching locally. False for data already on local disk.
    cacheable: bool

    @property
    def id(self) -> str:
        """
        The source's registry id.

        Returns
        -------
        str
            The id.
        """

    def describe(self) -> SourceInfo:
        """
        Return what the source holds, and on what terms.

        Returns
        -------
        SourceInfo
            The description.
        """

    def covers(self, request: WeatherRequest) -> bool:
        """
        Return whether the source can answer the whole request.

        Parameters
        ----------
        request : WeatherRequest
            The request.

        Returns
        -------
        bool
            True if every variable, the whole place and the whole period are held.
        """

    def snap(self, request: WeatherRequest) -> WeatherRequest:
        """
        Return the request with its place widened to whole grid cells, so near-identical requests share a cache.

        Parameters
        ----------
        request : WeatherRequest
            The request.

        Returns
        -------
        WeatherRequest
            The widened request.
        """

    def fetch(self, request: WeatherRequest) -> xr.Dataset:
        """
        Return the data, in the vocabulary's names and units, with provenance attributes.

        Parameters
        ----------
        request : WeatherRequest
            A request the source covers.

        Returns
        -------
        xr.Dataset
            The data.
        """


class BaseSource(abc.ABC):
    """
    Shared parts of a source: ``id``, ``covers`` and a ``snap`` that changes nothing.

    Subclasses implement ``describe`` and ``fetch``.
    """

    cacheable = False

    @property
    def id(self) -> str:
        """
        The source's registry id.

        Returns
        -------
        str
            ``describe().id``.
        """
        return self.describe().id

    @abc.abstractmethod
    def describe(self) -> SourceInfo:
        """
        Return what the source holds, and on what terms.

        Returns
        -------
        SourceInfo
            The description.
        """

    @abc.abstractmethod
    def fetch(self, request: WeatherRequest) -> xr.Dataset:
        """
        Return the data for a request this source covers.

        Parameters
        ----------
        request : WeatherRequest
            The request.

        Returns
        -------
        xr.Dataset
            The data, in the vocabulary's names and units, with ``SourceInfo.global_attrs``.
        """

    def covers(self, request: WeatherRequest) -> bool:
        """
        Return whether the source holds every variable asked for, over the whole place and period.

        Parameters
        ----------
        request : WeatherRequest
            The request.

        Returns
        -------
        bool
            True if this source can answer the whole request.
        """
        info = self.describe()
        if not set(request.variables) <= set(info.variables):
            return False
        if request.start < info.time_start or request.end > info.coverage_end:
            return False
        return box(*info.bbox).covers(to_source_longitudes(request.where, info.bbox))

    def snap(self, request: WeatherRequest) -> WeatherRequest:
        """
        Return the request unchanged. Gridded sources override this to widen an area to whole grid cells.

        Parameters
        ----------
        request : WeatherRequest
            The request.

        Returns
        -------
        WeatherRequest
            The same request.
        """
        return request


def to_source_longitudes(geometry: BaseGeometry, bbox: Tuple[float, float, float, float],
                         source_min_lon: Optional[float] = None) -> BaseGeometry:
    """
    Shift a geometry by 360° of longitude when that puts it in a source's longitude range.

    A source whose longitudes run past 180 (e.g. 88 to 207 to cross the antimeridian, or 0 to 360) holds a place
    asked for at, say, -176.5 at 183.5.

    Parameters
    ----------
    geometry : BaseGeometry
        The requested place, longitudes -180 to 360.
    bbox : Tuple[float, float, float, float]
        The source's extent, (min_lon, min_lat, max_lon, max_lat).
    source_min_lon : Optional[float]
        The source's smallest longitude, if not ``bbox[0]``.

    Returns
    -------
    BaseGeometry
        The geometry, shifted by +360° if it starts west of the source and the source runs past 180°;
        otherwise unchanged.
    """
    min_lon = bbox[0] if source_min_lon is None else source_min_lon
    if bbox[2] > 180 and geometry.bounds[0] < min_lon:
        return affinity.translate(geometry, xoff=360)
    return geometry
