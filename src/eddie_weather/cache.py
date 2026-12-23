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
A local cache of source extracts, in whole calendar months.

Each extract is stored as one NetCDF file per month at
``<root>/<source>/<dataset version>/<key>/<YYYY-MM>.nc``, where the key hashes the variables and the place (snapped to
the source's grid). A request reads the months it needs and fetches only the missing ones, so overlapping requests
share files and a long series is built once. Paths are computed, not searched, so a lookup is a file check.

Only complete months are stored: a month the source does not yet fully cover is fetched every time, until it does.
A complete month of preliminary data (after the source's ``final_until``, e.g. ERA5T) is stored as
``<YYYY-MM>.provisional.nc`` and used until the month becomes final; then it is fetched again and replaced.
"""
import hashlib
import json
import logging
import os
import pathlib
import re
from typing import List

import pandas as pd
import xarray as xr

from eddie_weather.request import WeatherRequest
from eddie_weather.sources.base import SourceInfo, WeatherSource

log = logging.getLogger(__name__)

#: Rounding of coordinates in cache keys, in degrees: about 1 cm.
KEY_DECIMALS = 7


class MonthlyCache:
    """A cache of source extracts in whole calendar months, under one root directory."""

    def __init__(self, root: pathlib.Path) -> None:
        """
        Create a cache.

        Parameters
        ----------
        root : pathlib.Path
            The directory holding the cache. Created when first written to.
        """
        self.root = pathlib.Path(root)

    def fetch(self, source: WeatherSource, request: WeatherRequest) -> xr.Dataset:
        """
        Return the request's data from the cache, fetching and storing any month not yet held.

        Parameters
        ----------
        source : WeatherSource
            The source chosen for the request.
        request : WeatherRequest
            The request, which the source covers.

        Returns
        -------
        xr.Dataset
            The data for ``[request.start, request.end)``, loaded into memory.
        """
        info = source.describe()
        snapped = source.snap(request)
        directory = self.directory(info, snapped)
        pieces = [self._month(source, info, snapped, directory, month) for month in months(request.start, request.end)]
        combined = xr.concat(pieces, dim="time", combine_attrs="override") if len(pieces) > 1 else pieces[0]
        times = combined["time"].values
        return combined.isel(time=(times >= request.start.to_datetime64()) & (times < request.end.to_datetime64()))

    def directory(self, info: SourceInfo, request: WeatherRequest) -> pathlib.Path:
        """
        Return the directory holding a request's months.

        Parameters
        ----------
        info : SourceInfo
            The source's description.
        request : WeatherRequest
            The request, already snapped to the source's grid.

        Returns
        -------
        pathlib.Path
            ``<root>/<source>/<version>/<key>``.
        """
        return self.root / _safe(info.id) / _safe(info.version) / request_key(request)

    def _month(self, source: WeatherSource, info: SourceInfo, request: WeatherRequest, directory: pathlib.Path,
               month: pd.Timestamp) -> xr.Dataset:
        """
        Return one whole month of the request: from the cache, or fetched and, if complete, stored.

        Parameters
        ----------
        source : WeatherSource
            The source.
        info : SourceInfo
            The source's description.
        request : WeatherRequest
            The snapped request.
        directory : pathlib.Path
            The request's cache directory.
        month : pd.Timestamp
            The first moment of the month.

        Returns
        -------
        xr.Dataset
            The month, as far as the source covers it, loaded into memory.
        """
        path = directory / f"{month:%Y-%m}.nc"
        provisional = directory / f"{month:%Y-%m}.provisional.nc"
        if path.exists():
            return xr.load_dataset(path)
        month_end = month + pd.offsets.MonthBegin(1)
        final = info.final_until is None or month_end <= info.final_until
        if not final and provisional.exists():
            return xr.load_dataset(provisional)
        start, end = max(month, info.time_start), min(month_end, info.coverage_end)
        data = source.fetch(request.with_period(start, end)).load()
        if start == month and end == month_end:
            _write_atomically(data, path if final else provisional)
            if final and provisional.exists():
                provisional.unlink()
            manifest = directory / "manifest.json"
            if not manifest.exists():
                manifest.write_text(json.dumps({"request": {**request.to_dict(), "start": None, "end": None},
                                                "source": info.to_dict()}, indent=2), encoding="utf-8")
            log.info("Cached %s month %s%s in %s", info.id, f"{month:%Y-%m}", "" if final else " (provisional)",
                     directory)
        return data


def months(start: pd.Timestamp, end: pd.Timestamp) -> List[pd.Timestamp]:
    """
    Return the first moment of every calendar month that ``[start, end)`` touches.

    Parameters
    ----------
    start : pd.Timestamp
        The first time included.
    end : pd.Timestamp
        The first time excluded.

    Returns
    -------
    List[pd.Timestamp]
        Month starts, in order.
    """
    first = start.normalize().replace(day=1)
    return list(pd.date_range(first, end - pd.Timedelta(1, "ns"), freq="MS")) or [first]


def request_key(request: WeatherRequest) -> str:
    """
    Return the cache key of a request's variables and place: the same for any period.

    Parameters
    ----------
    request : WeatherRequest
        The request, already snapped to the source's grid.

    Returns
    -------
    str
        A 16-character hex digest.
    """
    rounded = re.sub(r"-?\d+\.\d+", lambda match: f"{float(match.group()):.{KEY_DECIMALS}f}", request.where.wkt)
    text = json.dumps({"variables": sorted(request.variables), "where": rounded})
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _safe(name: str) -> str:
    """
    Make a source id or version safe as a directory name.

    Parameters
    ----------
    name : str
        The id or version, e.g. ``envlib:wrf-3km-nz``.

    Returns
    -------
    str
        The name with anything but letters, digits, ``.``, ``_`` and ``-`` replaced by ``_``.
    """
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def _write_atomically(dataset: xr.Dataset, path: pathlib.Path) -> None:
    """
    Write a dataset so a reader never sees a half-written file: to a temporary name, then renamed.

    Parameters
    ----------
    dataset : xr.Dataset
        The data.
    path : pathlib.Path
        Where it goes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    dataset.to_netcdf(temporary)
    os.replace(temporary, path)
