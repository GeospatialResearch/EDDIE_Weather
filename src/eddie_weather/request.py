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
The request model shared by every source: which variables, where, and when.

``where`` is a shapely geometry in WGS84 longitude/latitude: a Point or MultiPoint asks for the grid cells nearest each
point, a Polygon or MultiPolygon for every grid cell covering it. The period is half-open, ``[start, end)``, in UTC.
"""
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Type, Union

import pandas as pd
from pandas.tseries.frequencies import to_offset
from shapely import wkt
from shapely.errors import ShapelyError
from shapely.geometry import MultiPoint, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from eddie_weather.errors import RequestError
from eddie_weather.variables import VARIABLES

#: What may be given as ``where``: a geometry, a WKT string, a (lon, lat) pair, a list of pairs, or a
#: (min_lon, min_lat, max_lon, max_lat) bounding box.
WhereLike = Union[BaseGeometry, str, Sequence[float], Sequence[Sequence[float]]]
#: What may be given as a time: anything ``pandas.Timestamp`` reads.
TimeLike = Union[str, pd.Timestamp, Any]

_GEOMETRY_TYPES = (Point, MultiPoint, Polygon, MultiPolygon)


@dataclass(frozen=True)
class WeatherRequest:
    """
    A request for weather data. Build one with ``WeatherRequest.create``, which checks and normalises every part.

    Attributes
    ----------
    variables : Tuple[str, ...]
        Names from ``eddie_weather.variables.VARIABLES``.
    where : BaseGeometry
        A Point, MultiPoint, Polygon or MultiPolygon in WGS84 longitude/latitude.
    start : pd.Timestamp
        The first time included, UTC, timezone-naive.
    end : pd.Timestamp
        The first time excluded, UTC, timezone-naive.
    frequency : Optional[str]
        The time step wanted, e.g. ``1h`` or ``1D``. None keeps the source's own time step.
    source : Optional[str]
        A source id to answer from. None lets the registry choose.
    """

    variables: Tuple[str, ...]
    where: BaseGeometry
    start: pd.Timestamp
    end: pd.Timestamp
    frequency: Optional[str] = None
    source: Optional[str] = None

    @classmethod
    def create(cls: Type["WeatherRequest"], variables: Union[str, Iterable[str]], where: WhereLike,
               start: TimeLike, end: TimeLike, frequency: Optional[str] = None,
               source: Optional[str] = None) -> "WeatherRequest":
        """
        Build a request, checking and normalising every part.

        Parameters
        ----------
        variables : Union[str, Iterable[str]]
            One name, a comma-separated string of names, or several names.
        where : WhereLike
            A geometry or WKT string; a (lon, lat) pair; a list of (lon, lat) pairs; or a
            (min_lon, min_lat, max_lon, max_lat) bounding box. WGS84 throughout.
        start : TimeLike
            The first time included. A timezone-aware time is converted to UTC; a naive one is taken as UTC.
        end : TimeLike
            The first time excluded.
        frequency : Optional[str]
            The time step wanted, as a pandas frequency string such as ``1h`` or ``1D``.
        source : Optional[str]
            A source id to answer from.

        Returns
        -------
        WeatherRequest
            The checked request.

        Raises
        ------
        RequestError
            If any part is missing or malformed.
        """
        names = _parse_variables(variables)
        start_time, end_time = _parse_time(start, "start"), _parse_time(end, "end")
        if start_time >= end_time:
            raise RequestError(f"start ({start_time}) must be before end ({end_time}); the period is [start, end)")
        if frequency is not None:
            try:
                to_offset(frequency)
            except ValueError as error:
                raise RequestError(f"frequency {frequency!r} is not a pandas frequency such as '1h' or '1D'") from error
        return cls(names, _parse_where(where), start_time, end_time, frequency or None, source or None)

    @classmethod
    def from_params(cls: Type["WeatherRequest"], params: Mapping[str, Any]) -> "WeatherRequest":
        """
        Build a request from query-string parameters or a JSON body, as the service receives them.

        Exactly one of these gives the place:
        ``lon`` and ``lat``; ``points`` (``lon,lat;lon,lat``); ``bbox`` (``min_lon,min_lat,max_lon,max_lat``);
        or ``where`` (WKT).

        Parameters
        ----------
        params : Mapping[str, Any]
            ``variables``, the place, ``start``, ``end``, and optionally ``frequency`` and ``source``.

        Returns
        -------
        WeatherRequest
            The checked request.

        Raises
        ------
        RequestError
            If a parameter is missing or malformed, or the place is given more than once or not at all.
        """
        places = [key for key in ("where", "bbox", "points", "lon") if params.get(key) not in (None, "")]
        if len(places) != 1:
            raise RequestError("Give the place exactly once: 'lon' and 'lat', 'points', 'bbox' or 'where' (WKT)")
        place = places[0]
        try:
            if place == "lon":
                where: WhereLike = (float(params["lon"]), float(params["lat"]))
            elif place == "points":
                where = [tuple(float(value) for value in pair.split(","))
                         for pair in str(params["points"]).split(";") if pair.strip()]
            elif place == "bbox":
                where = [float(value) for value in str(params["bbox"]).split(",")]
            else:
                where = str(params["where"])
        except (KeyError, ValueError) as error:
            raise RequestError(f"Malformed place '{place}': {error}") from error
        missing = [key for key in ("variables", "start", "end") if params.get(key) in (None, "")]
        if missing:
            raise RequestError(f"Missing parameter(s): {', '.join(missing)}")
        return cls.create(params["variables"], where, params["start"], params["end"],
                          params.get("frequency"), params.get("source"))

    @classmethod
    def from_dict(cls: Type["WeatherRequest"], data: Mapping[str, Any]) -> "WeatherRequest":
        """
        Rebuild a request from ``to_dict``.

        Parameters
        ----------
        data : Mapping[str, Any]
            As ``to_dict`` returns.

        Returns
        -------
        WeatherRequest
            The request.
        """
        return cls.create(data["variables"], data["where"], data["start"], data["end"],
                          data.get("frequency"), data.get("source"))

    def to_dict(self) -> Dict[str, Any]:
        """
        Return the request as JSON-safe values, for Celery messages, cache manifests and logs.

        Returns
        -------
        Dict[str, Any]
            ``variables``, ``where`` (WKT), ``start``, ``end`` (ISO 8601), ``frequency`` and ``source``.
        """
        return {"variables": list(self.variables), "where": self.where.wkt,
                "start": self.start.isoformat(), "end": self.end.isoformat(),
                "frequency": self.frequency, "source": self.source}

    @property
    def is_points(self) -> bool:
        """
        Whether the request asks for points (nearest cells) rather than an area (covering cells).

        Returns
        -------
        bool
            True for a Point or MultiPoint.
        """
        return isinstance(self.where, (Point, MultiPoint))

    @property
    def points(self) -> List[Tuple[float, float]]:
        """
        The requested (lon, lat) points, in order. Empty for an area request.

        Returns
        -------
        List[Tuple[float, float]]
            One pair per point.
        """
        if isinstance(self.where, Point):
            return [(self.where.x, self.where.y)]
        if isinstance(self.where, MultiPoint):
            return [(point.x, point.y) for point in self.where.geoms]
        return []

    def with_period(self, start: pd.Timestamp, end: pd.Timestamp) -> "WeatherRequest":
        """
        Return the same request for another period.

        Parameters
        ----------
        start : pd.Timestamp
            The first time included.
        end : pd.Timestamp
            The first time excluded.

        Returns
        -------
        WeatherRequest
            The request for ``[start, end)``.
        """
        return replace(self, start=start, end=end)


def _parse_variables(variables: Union[str, Iterable[str]]) -> Tuple[str, ...]:
    """
    Split, check and de-duplicate variable names, keeping their order.

    Parameters
    ----------
    variables : Union[str, Iterable[str]]
        One name, a comma-separated string, or several names.

    Returns
    -------
    Tuple[str, ...]
        The names.

    Raises
    ------
    RequestError
        If there are none, or any is not in the vocabulary.
    """
    if isinstance(variables, str):
        variables = variables.split(",")
    names = tuple(dict.fromkeys(name.strip() for name in variables if name and name.strip()))
    if not names:
        raise RequestError("Ask for at least one variable")
    unknown = [name for name in names if name not in VARIABLES]
    if unknown:
        raise RequestError(f"Unknown variable(s) {unknown}; known: {sorted(VARIABLES)}")
    return names


def _parse_time(value: TimeLike, label: str) -> pd.Timestamp:
    """
    Read a time as a UTC, timezone-naive ``pandas.Timestamp``.

    Parameters
    ----------
    value : TimeLike
        Anything ``pandas.Timestamp`` reads.
    label : str
        The parameter's name, for the error message.

    Returns
    -------
    pd.Timestamp
        The time in UTC, without a timezone.

    Raises
    ------
    RequestError
        If the value is missing or not a time.
    """
    try:
        time = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise RequestError(f"{label} {value!r} is not a time") from error
    if pd.isna(time):
        raise RequestError(f"{label} is missing")
    return time.tz_convert("UTC").tz_localize(None) if time.tzinfo else time


def _parse_where(where: WhereLike) -> BaseGeometry:
    """
    Read the place as a WGS84 Point, MultiPoint, Polygon or MultiPolygon.

    Parameters
    ----------
    where : WhereLike
        See ``WeatherRequest.create``.

    Returns
    -------
    BaseGeometry
        The geometry.

    Raises
    ------
    RequestError
        If the place cannot be read, is of another geometry type, is empty or invalid, or lies outside
        longitude -180 to 360, latitude -90 to 90.
    """
    try:
        if isinstance(where, BaseGeometry):
            geometry = where
        elif isinstance(where, str):
            geometry = wkt.loads(where)
        elif len(where) == 2 and all(isinstance(value, (int, float)) for value in where):
            geometry = Point(*where)
        elif len(where) == 4 and all(isinstance(value, (int, float)) for value in where):
            min_lon, min_lat, max_lon, max_lat = where
            if min_lon >= max_lon or min_lat >= max_lat:
                raise RequestError(f"bbox {list(where)} must be (min_lon, min_lat, max_lon, max_lat)")
            geometry = box(min_lon, min_lat, max_lon, max_lat)
        else:
            geometry = MultiPoint([tuple(point) for point in where])
    except RequestError:
        raise
    except (ShapelyError, TypeError, ValueError) as error:
        raise RequestError(f"Cannot read the place {where!r}: {error}") from error
    if not isinstance(geometry, _GEOMETRY_TYPES):
        raise RequestError(f"The place must be a Point, MultiPoint, Polygon or MultiPolygon, not {geometry.geom_type}")
    if geometry.is_empty or not geometry.is_valid:
        raise RequestError("The place is empty or not a valid geometry")
    min_lon, min_lat, max_lon, max_lat = geometry.bounds
    if min_lon < -180 or max_lon > 360 or min_lat < -90 or max_lat > 90:
        raise RequestError(f"The place {geometry.bounds} is outside longitude -180 to 360, latitude -90 to 90 (WGS84)")
    return geometry
