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

"""What the service hands out: files and tables of data, and the checks on serving data onward."""
import os
import pathlib
import unicodedata
from typing import Dict

import xarray as xr

from eddie_weather.errors import WeatherDataError
from eddie_weather.request import WeatherRequest
from eddie_weather.sources import SourceRegistry, WeatherSource


class RedistributionError(WeatherDataError):
    """The data's licence does not allow serving it onward, outside this instance."""


def check_redistribution(source: WeatherSource) -> None:
    """
    Refuse to serve a source onward whose licence does not allow it. In-process callers are not checked.

    Parameters
    ----------
    source : WeatherSource
        The source chosen for the request.

    Raises
    ------
    RedistributionError
        If the source's licence does not allow serving its data onward.
    """
    info = source.describe()
    if not info.redistribution:
        raise RedistributionError(f"The licence of source {info.id!r} ({info.license}) does not allow serving its "
                                  "data outside this instance")


def choose_for_service(request: WeatherRequest, registry: SourceRegistry) -> WeatherSource:
    """
    Choose a request's source for a caller outside this instance, refusing sources it may not have.

    Parameters
    ----------
    request : WeatherRequest
        The request.
    registry : SourceRegistry
        The sources.

    Returns
    -------
    WeatherSource
        The source.
    """
    source = registry.choose(request)
    check_redistribution(source)
    return source


def write_netcdf(data: xr.Dataset, path: pathlib.Path) -> pathlib.Path:
    """
    Write data as a NetCDF file, atomically.

    Parameters
    ----------
    data : xr.Dataset
        The data.
    path : pathlib.Path
        Where it goes.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data.to_netcdf(temporary)
    os.replace(temporary, path)
    return path


def to_csv(data: xr.Dataset) -> str:
    """
    Return point data as CSV: one row per time and point.

    Parameters
    ----------
    data : xr.Dataset
        Point data, with ``time`` and ``point`` dimensions.

    Returns
    -------
    str
        Columns ``time``, ``point``, ``lat``, ``lon``, ``requested_lat``, ``requested_lon``, then the variables, with
        their units in the column names, e.g. ``precipitation [mm]``.
    """
    table = data.to_dataframe().reset_index()
    columns = ["time", "point"] + [name for name in ("lat", "lon", "requested_lat", "requested_lon")
                                   if name in table.columns]
    table = table[columns + list(data.data_vars)]
    return table.rename(columns={name: f"{name} [{data[name].attrs.get('units', '')}]"
                                 for name in data.data_vars}).to_csv(index=False, date_format="%Y-%m-%dT%H:%M:%SZ")


def provenance_headers(data: xr.Dataset) -> Dict[str, str]:
    """
    Return HTTP headers naming the data's source, licence and attribution.

    Headers carry only ASCII, so accents are dropped; NetCDF output carries the exact text in its attributes.

    Parameters
    ----------
    data : xr.Dataset
        The data, with provenance attributes.

    Returns
    -------
    Dict[str, str]
        ``X-Weather-Source``, ``X-Weather-License`` and ``X-Weather-Attribution``.
    """
    return {f"X-Weather-{header}": _ascii(data.attrs.get(attribute, ""))
            for header, attribute in (("Source", "source"), ("License", "license"), ("Attribution", "attribution"))}


def _ascii(text: str) -> str:
    """
    Return text as one line of ASCII, for an HTTP header.

    Parameters
    ----------
    text : str
        The text.

    Returns
    -------
    str
        The text with accents dropped and line breaks replaced by spaces.
    """
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().replace("\n", " ")


def size(data: xr.Dataset) -> int:
    """
    Return the number of values in a dataset's variables.

    Parameters
    ----------
    data : xr.Dataset
        The data, possibly not yet loaded.

    Returns
    -------
    int
        The sum over variables of their sizes.
    """
    return sum(int(data[name].size) for name in data.data_vars)
