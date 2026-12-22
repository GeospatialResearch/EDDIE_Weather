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
The Python interface: what twins in the same instance call, and what the service and tasks are built on.

    >>> import eddie_weather as ew
    >>> forcing = ew.get(["precipitation", "temperature"], where=(170.0, -45.0, 172.0, -43.0),
    ...                  start="2021-07-01", end="2021-08-01", frequency="1D")
"""
import pathlib
from typing import Iterable, Optional, Sequence, Union

import pandas as pd
from pandas.tseries.frequencies import to_offset
import xarray as xr

from eddie_weather import sources
from eddie_weather.cache import MonthlyCache
from eddie_weather.errors import RequestError
from eddie_weather.request import TimeLike, WeatherRequest, WhereLike
from eddie_weather.sources import SourceRegistry, WeatherSource
from eddie_weather.variables import VARIABLES


def get(variables: Union[str, Iterable[str]], where: WhereLike, start: TimeLike, end: TimeLike, *,
        frequency: Optional[str] = None, source: Optional[str] = None, preference: Optional[Sequence[str]] = None,
        registry: Optional[SourceRegistry] = None, cache_dir: Optional[pathlib.Path] = None) -> xr.Dataset:
    """
    Return weather data for a place and period.

    Parameters
    ----------
    variables : Union[str, Iterable[str]]
        Names from ``eddie_weather.variables.VARIABLES``.
    where : WhereLike
        A (lon, lat) point, a list of points, a (min_lon, min_lat, max_lon, max_lat) box, a shapely geometry or WKT.
        WGS84. Points get the nearest grid cell each; an area gets every cell overlapping it.
    start : TimeLike
        The first time included, UTC.
    end : TimeLike
        The first time excluded, UTC.
    frequency : Optional[str]
        A coarser time step to aggregate to, e.g. ``1D``. None keeps the source's own.
    source : Optional[str]
        A source id to answer from. None takes the first source, in order of preference, that covers the request.
    preference : Optional[Sequence[str]]
        Source ids to try first, replacing the registry's own order of preference.
    registry : Optional[SourceRegistry]
        The sources to choose from. None uses this instance's, from ``WEATHER_SOURCES_FILE``.
    cache_dir : Optional[pathlib.Path]
        Where cacheable sources' extracts are kept. None uses ``WEATHER_DATA_DIR/cache``.

    Returns
    -------
    xr.Dataset
        The data, with the source's provenance, licence and attribution in its attributes.
    """
    request = WeatherRequest.create(variables, where, start, end, frequency=frequency, source=source)
    return fetch(request, preference=preference, registry=registry, cache_dir=cache_dir)


def fetch(request: WeatherRequest, *, preference: Optional[Sequence[str]] = None,
          registry: Optional[SourceRegistry] = None, cache_dir: Optional[pathlib.Path] = None) -> xr.Dataset:
    """
    Answer a request: choose its source, read through the cache, and aggregate to the frequency asked for.

    Parameters
    ----------
    request : WeatherRequest
        The request.
    preference : Optional[Sequence[str]]
        Source ids to try first.
    registry : Optional[SourceRegistry]
        The sources to choose from. None uses this instance's.
    cache_dir : Optional[pathlib.Path]
        Where cacheable sources' extracts are kept. None uses ``WEATHER_DATA_DIR/cache``.

    Returns
    -------
    xr.Dataset
        The data.
    """
    source = choose_source(request, preference=preference, registry=registry)
    if source.cacheable:
        data = MonthlyCache(cache_dir or _default_cache_dir()).fetch(source, request)
    else:
        data = source.fetch(request)
    if request.frequency:
        data = aggregate(data, request.frequency, source.describe().frequency)
    return data


def choose_source(request: WeatherRequest, *, preference: Optional[Sequence[str]] = None,
                  registry: Optional[SourceRegistry] = None) -> WeatherSource:
    """
    Return the source that will answer a request, without fetching anything.

    Parameters
    ----------
    request : WeatherRequest
        The request.
    preference : Optional[Sequence[str]]
        Source ids to try first.
    registry : Optional[SourceRegistry]
        The sources to choose from. None uses this instance's.

    Returns
    -------
    WeatherSource
        The source.
    """
    return (registry or sources.default_registry()).choose(request, preference)


def aggregate(data: xr.Dataset, frequency: str, native_frequency: str) -> xr.Dataset:
    """
    Aggregate to a coarser time step: amounts are summed, states averaged.

    Each new step is labelled by its start and covers ``[label, label + frequency)``. A step with no values is NaN.

    Parameters
    ----------
    data : xr.Dataset
        Data at the source's time step, with vocabulary variable names.
    frequency : str
        The time step wanted.
    native_frequency : str
        The source's time step.

    Returns
    -------
    xr.Dataset
        The data at ``frequency``, or unchanged if that is the source's own.

    Raises
    ------
    RequestError
        If ``frequency`` is finer than the source's, or a variable cannot be aggregated (e.g. a direction).
    """
    target, native = to_offset(frequency), to_offset(native_frequency)
    if target == native:
        return data
    if _as_timedelta(target) is not None and _as_timedelta(target) < _as_timedelta(native):
        raise RequestError(f"Cannot make {native_frequency} data finer: {frequency} was asked for")
    resampled = data.resample(time=frequency, label="left", closed="left")
    result = xr.Dataset(attrs=data.attrs)
    for name in data.data_vars:
        method = VARIABLES[name].aggregation
        if method is None:
            raise RequestError(f"{name} cannot be aggregated to {frequency}; ask for it at {native_frequency}")
        values = resampled.sum(min_count=1)[name] if method == "sum" else getattr(resampled, method)()[name]
        result[name] = values.assign_attrs(data[name].attrs)
    result.attrs["time_label"] = "start"
    result.attrs["aggregation"] = f"{native_frequency} to {frequency}"
    return result


def _as_timedelta(offset: pd.DateOffset) -> Optional[pd.Timedelta]:
    """
    Return a fixed-length offset as a duration.

    Parameters
    ----------
    offset : pd.DateOffset
        The offset.

    Returns
    -------
    Optional[pd.Timedelta]
        Its duration, or None for a calendar offset such as a month, which has no fixed length.
    """
    try:
        return pd.Timedelta(offset)
    except ValueError:
        return None


def _default_cache_dir() -> pathlib.Path:
    """
    Return this instance's cache directory.

    Returns
    -------
    pathlib.Path
        ``WEATHER_DATA_DIR/cache``.
    """
    from eddie_weather.config import EnvVariable  # pylint: disable=import-outside-toplevel  # reads env on import
    return EnvVariable.WEATHER_DATA_DIR / "cache"
