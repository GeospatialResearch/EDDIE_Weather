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
ERA5 hourly data on single levels, from the Copernicus Climate Data Store (CDS).

Requests go through ``cdsapi``, which reads its credentials from ``CDSAPI_URL`` and ``CDSAPI_KEY`` (``api_keys.env``)
or ``~/.cdsapirc``. A CDS request can wait in Copernicus's queue for minutes to hours, so this source is cached: each
calendar month is fetched once, in one request.

Time stamps: instantaneous fields (temperature, wind, pressure) are values at their time stamp. Accumulated fields
(precipitation, radiation, evaporation) are labelled by CDS at the END of the hour they accumulate over; this source
relabels them to the START of that hour, as every source here does. So ``precipitation`` at 00:00 is the rain from
00:00 to 01:00, which CDS labels 01:00.

The latest few months are ERA5T, a preliminary version that ECMWF replaces with final ERA5 about two to three months
behind real time; the cache keeps those months as provisional and fetches them again once they are final.
"""
from dataclasses import dataclass
import logging
import pathlib
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Set, Tuple
import zipfile

import numpy as np
import pandas as pd
import requests
import xarray as xr

from eddie_weather.errors import RequestError, SourceUnavailableError
from eddie_weather.request import WeatherRequest
from eddie_weather.sources.base import BaseSource, CollectionVariable, SourceInfo, to_vocabulary
from eddie_weather.sources.grid import overlapping, select_cells, snap_to_cells

log = logging.getLogger(__name__)

CDS_DATASET = "reanalysis-era5-single-levels"
#: The 0.25-degree grid CDS serves single-level ERA5 on: cell centres.
GRID_LAT = np.arange(90, -90.125, -0.25)
GRID_LON = np.arange(-180, 180, 0.25)
#: A margin of whole cells around what a request needs, so even one cell comes with neighbours to measure the grid.
MARGIN_CELLS = 1

ATTRIBUTION = (
    "Contains modified Copernicus Climate Change Service information. Hersbach, H. et al. (2023): ERA5 hourly data on "
    "single levels from 1940 to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS), "
    "https://doi.org/10.24381/cds.adbb2d47. Neither the European Commission nor ECMWF is responsible for any use that "
    "may be made of the Copernicus information or data it contains."
)


@dataclass(frozen=True)
class Era5Variable:
    """
    How one vocabulary variable is read from ERA5.

    Attributes
    ----------
    cds_name : str
        The variable's name in CDS requests, e.g. ``total_precipitation``.
    short_name : str
        Its name in the NetCDF CDS returns, e.g. ``tp``.
    scale : float
        Multiplies the ERA5 value.
    offset : float
        Then added.
    accumulated : bool
        Whether it accumulates over the hour before its time stamp, so is relabelled to the hour's start.
    """

    cds_name: str
    short_name: str
    scale: float = 1.0
    offset: float = 0.0
    accumulated: bool = False


#: Every vocabulary variable ERA5 single levels can give, and how.
ERA5_VARIABLES: Dict[str, Era5Variable] = {
    "precipitation": Era5Variable("total_precipitation", "tp", scale=1000.0, accumulated=True),  # m -> mm
    "temperature": Era5Variable("2m_temperature", "t2m", offset=-273.15),
    "eastward_wind": Era5Variable("10m_u_component_of_wind", "u10"),
    "northward_wind": Era5Variable("10m_v_component_of_wind", "v10"),
    "surface_pressure": Era5Variable("surface_pressure", "sp", scale=0.01),  # Pa -> hPa
    "sea_level_pressure": Era5Variable("mean_sea_level_pressure", "msl", scale=0.01),
    # J m-2 accumulated over the hour -> mean W m-2 over the hour
    "shortwave_radiation": Era5Variable("surface_solar_radiation_downwards", "ssrd", scale=1 / 3600, accumulated=True),
    "longwave_radiation": Era5Variable("surface_thermal_radiation_downwards", "strd", scale=1 / 3600,
                                       accumulated=True),
    # m of water, negative upward (ECMWF's convention) -> kg m-2, positive upward
    "evapotranspiration": Era5Variable("evaporation", "e", scale=-1000.0, accumulated=True),
    "potential_evapotranspiration": Era5Variable("potential_evaporation", "pev", scale=-1000.0, accumulated=True),
    "sea_surface_temperature": Era5Variable("sea_surface_temperature", "sst", offset=-273.15),
    "land_area_fraction": Era5Variable("land_sea_mask", "lsm"),
}


class CdsClient(Protocol):  # pylint: disable=too-few-public-methods
    """What this source needs of a CDS client: ``cdsapi.Client`` has it."""

    def retrieve(self, name: str, request: Dict[str, Any], target: str) -> object:
        """
        Run a request and download its result.

        Parameters
        ----------
        name : str
            The CDS dataset.
        request : Dict[str, Any]
            The request body.
        target : str
            Where to save the result.

        Returns
        -------
        object
            Whatever the client returns.
        """


#: Builds a CDS client. Tests pass their own; by default ``cdsapi.Client()``.
ClientFactory = Callable[[], CdsClient]


class Era5Source(BaseSource):  # pylint: disable=too-many-instance-attributes
    """ERA5 hourly single-level data from the Copernicus Climate Data Store, cached by calendar month."""

    cacheable = True

    def __init__(self, id: str = "era5", *,  # pylint: disable=redefined-builtin
                 variables: Optional[Sequence[str]] = None, latency_days: float = 6, final_lag_days: float = 92,
                 retries: int = 5, client_factory: Optional[ClientFactory] = None,
                 now: Optional[Callable[[], pd.Timestamp]] = None) -> None:
        """
        Declare the source. Nothing is requested until data is fetched.

        Parameters
        ----------
        id : str
            The registry id.
        variables : Optional[Sequence[str]]
            The vocabulary variables to offer. None offers every one ERA5 single levels can give.
        latency_days : float
            How far behind real time ERA5T is published. ECMWF publishes about five days behind; one day is added.
        final_lag_days : float
            How far behind real time ERA5T is replaced by final ERA5 (about two to three months).
        retries : int
            How often ``cdsapi`` retries a failed connection, a minute apart, before the source reports itself
            unavailable. ``cdsapi``'s own default, 500 tries two minutes apart, would hold a worker for most of a day.
        client_factory : Optional[ClientFactory]
            Builds a CDS client with a ``retrieve(dataset, request, target)`` method. None uses ``cdsapi.Client``.
        now : Optional[Callable[[], pd.Timestamp]]
            The current UTC time, naive; for tests.

        Raises
        ------
        RequestError
            If a variable is not one ERA5 can give.
        """
        offered = list(variables) if variables is not None else list(ERA5_VARIABLES)
        unknown = sorted(set(offered) - set(ERA5_VARIABLES))
        if unknown:
            raise RequestError(f"ERA5 source {id!r} cannot give {unknown}; it can give {sorted(ERA5_VARIABLES)}")
        self._id = id
        self._variables = {name: ERA5_VARIABLES[name] for name in offered}
        self._latency = pd.Timedelta(days=latency_days)
        self._final_lag = pd.Timedelta(days=final_lag_days)
        self._client_factory = client_factory or (lambda: _cdsapi_client(retries))
        self._now = now or (lambda: pd.Timestamp.now(tz="UTC").tz_localize(None))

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
        Return what the source holds: from 1940 to about six days ago, worldwide, at 0.25 degrees.

        Returns
        -------
        SourceInfo
            The description, with the period computed from the current time.
        """
        now = self._now()
        available = (now - self._latency).floor("D")
        return SourceInfo(
            id=self._id, title="ERA5 hourly data on single levels (Copernicus Climate Change Service)",
            variables=tuple(self._variables), frequency="1h", bbox=(-180.0, -90.0, 180.0, 90.0),
            time_start=pd.Timestamp("1940-01-01"), time_end=available - pd.Timedelta(hours=1),
            license="CC-BY-4.0", attribution=ATTRIBUTION, version="1", redistribution=True, time_label="start",
            final_until=(now - self._final_lag).normalize().replace(day=1))

    def snap(self, request: WeatherRequest) -> WeatherRequest:
        """
        Widen an area request to the box of whole 0.25-degree cells it touches.

        Parameters
        ----------
        request : WeatherRequest
            The request.

        Returns
        -------
        WeatherRequest
            Points unchanged; an area as the box of cells covering it.
        """
        return snap_to_cells(request, request.where, GRID_LAT, GRID_LON)

    def fetch(self, request: WeatherRequest) -> xr.Dataset:
        """
        Request the data from CDS and return it in the vocabulary's names, units and time labels.

        Parameters
        ----------
        request : WeatherRequest
            A request this source covers.

        Returns
        -------
        xr.Dataset
            The data, with ``lat``, ``lon`` and ``time`` coordinates and provenance attributes.
        """
        info = self.describe()
        specs = {name: self._variables[name] for name in request.variables}
        area = cds_area(request)
        pieces = self._download(cds_requests(specs, request.start, request.end, area))
        data = combine(pieces, specs, request.start, request.end)
        data = select_cells(data, request, request.where, {"lat": "lat", "lon": "lon"}, self._id)
        mapping = {name: CollectionVariable(spec.short_name, spec.scale, spec.offset) for name, spec in specs.items()}
        return to_vocabulary(data, request.variables, mapping, info)

    def _download(self, bodies: Sequence[Dict[str, Any]]) -> List[xr.Dataset]:
        """
        Run CDS requests and open what they return.

        Parameters
        ----------
        bodies : Sequence[Dict[str, Any]]
            CDS request bodies for ``reanalysis-era5-single-levels``.

        Returns
        -------
        List[xr.Dataset]
            Every NetCDF returned, loaded, with ``time``, ``lat`` and ``lon`` coordinates.

        Raises
        ------
        SourceUnavailableError
            If CDS cannot be reached, or its download host cannot, once the client has given up retrying.
        """
        client = self._client_factory()
        pieces = []
        with tempfile.TemporaryDirectory(prefix="era5-") as folder:
            for number, body in enumerate(bodies):
                target = pathlib.Path(folder) / f"request-{number}.nc"
                log.info("Requesting ERA5 %s-%s days %s..%s, %d variable(s)", body["year"][0], body["month"][0],
                         body["day"][0], body["day"][-1], len(body["variable"]))
                try:
                    client.retrieve(CDS_DATASET, body, str(target))
                except (requests.ConnectionError, requests.Timeout) as error:
                    raise SourceUnavailableError(f"ERA5 source {self._id!r} cannot reach CDS: {error}") from error
                for path in _netcdf_files(target):
                    with xr.open_dataset(path) as dataset:
                        pieces.append(normalise(dataset).load())
        return pieces


def _cdsapi_client(retries: int) -> CdsClient:
    """
    Build a CDS client from the environment (``CDSAPI_URL``, ``CDSAPI_KEY``) or ``~/.cdsapirc``.

    Parameters
    ----------
    retries : int
        How often to retry a failed connection, a minute apart. The same minute caps the wait between polls of a
        queued request.

    Returns
    -------
    CdsClient
        A ``cdsapi.Client``.
    """
    import cdsapi  # pylint: disable=import-outside-toplevel  # optional until ERA5 is used
    return cdsapi.Client(quiet=True, progress=False, retry_max=retries, sleep_max=60)


def cds_area(request: WeatherRequest) -> List[float]:
    """
    Return the CDS ``area`` (north, west, south, east) holding a request's cells, with a margin of one cell.

    Parameters
    ----------
    request : WeatherRequest
        The request.

    Returns
    -------
    List[float]
        Cell-centre bounds on the 0.25-degree grid.
    """
    west, south, east, north = request.where.bounds
    lat_index = overlapping(GRID_LAT, south, north)
    lon_index = overlapping(GRID_LON, west, east)
    if request.is_points or lat_index.size == 0 or lon_index.size == 0:
        lat_index = np.array([np.abs(GRID_LAT - south).argmin(), np.abs(GRID_LAT - north).argmin()])
        lon_index = np.array([np.abs(GRID_LON - west).argmin(), np.abs(GRID_LON - east).argmin()])
    lat_low = max(int(lat_index.min()) - MARGIN_CELLS, 0)
    lat_high = min(int(lat_index.max()) + MARGIN_CELLS, GRID_LAT.size - 1)
    lon_low = max(int(lon_index.min()) - MARGIN_CELLS, 0)
    lon_high = min(int(lon_index.max()) + MARGIN_CELLS, GRID_LON.size - 1)
    return [float(GRID_LAT[lat_low]), float(GRID_LON[lon_low]), float(GRID_LAT[lat_high]), float(GRID_LON[lon_high])]


def cds_requests(specs: Mapping[str, Era5Variable], start: pd.Timestamp, end: pd.Timestamp,
                 area: Sequence[float]) -> List[Dict[str, Any]]:
    """
    Return the CDS requests for ``[start, end)``: one per calendar month, plus one hour more of accumulated fields.

    Accumulated fields labelled ``t`` by CDS cover the hour before ``t``, so ``[start, end)`` needs their CDS stamps in
    ``(start, end]``. That last stamp, ``end``, falls in the next day when ``end`` is midnight, and is asked for alone.

    Parameters
    ----------
    specs : Mapping[str, Era5Variable]
        The variables wanted.
    start : pd.Timestamp
        The first time included.
    end : pd.Timestamp
        The first time excluded.
    area : Sequence[float]
        The CDS area.

    Returns
    -------
    List[Dict[str, Any]]
        CDS request bodies.
    """
    days = pd.date_range(start.floor("D"), end - pd.Timedelta(1, "ns"), freq="D")
    hours = [f"{hour:02d}:00" for hour in range(24)]
    by_month: Dict[Tuple[int, int], List[int]] = {}
    for day in days:
        by_month.setdefault((day.year, day.month), []).append(day.day)
    bodies = [_request_body([spec.cds_name for spec in specs.values()], year, month, month_days, hours, area)
              for (year, month), month_days in by_month.items()]
    accumulated = [spec.cds_name for spec in specs.values() if spec.accumulated]
    covered: Set[pd.Timestamp] = {day + pd.Timedelta(hours=hour) for day in days for hour in range(24)}
    if accumulated and end not in covered:
        bodies.append(_request_body(accumulated, end.year, end.month, [end.day], [f"{end.hour:02d}:00"], area))
    return bodies


def _request_body(variables: Sequence[str], year: int, month: int, days: Sequence[int], hours: Sequence[str],
                  area: Sequence[float]) -> Dict[str, Any]:
    """
    Return one CDS request body.

    Parameters
    ----------
    variables : Sequence[str]
        CDS variable names.
    year : int
        The year.
    month : int
        The month.
    days : Sequence[int]
        The days of the month.
    hours : Sequence[str]
        The hours, as ``HH:00``.
    area : Sequence[float]
        North, west, south, east.

    Returns
    -------
    Dict[str, Any]
        The body.
    """
    return {"product_type": ["reanalysis"], "variable": list(variables), "year": [str(year)],
            "month": [f"{month:02d}"], "day": [f"{day:02d}" for day in days], "time": list(hours),
            "area": list(area), "data_format": "netcdf", "download_format": "unarchived"}


def _netcdf_files(path: pathlib.Path) -> List[pathlib.Path]:
    """
    Return the NetCDF files a CDS download holds: itself, or what its ZIP holds.

    CDS returns a ZIP, whatever was asked for, when instantaneous and accumulated fields come in separate files.

    Parameters
    ----------
    path : pathlib.Path
        The download.

    Returns
    -------
    List[pathlib.Path]
        The NetCDF files.
    """
    if not zipfile.is_zipfile(path):
        return [path]
    folder = path.with_suffix("")
    with zipfile.ZipFile(path) as archive:
        archive.extractall(folder)
    return sorted(folder.glob("*.nc"))


def normalise(dataset: xr.Dataset) -> xr.Dataset:
    """
    Give a CDS NetCDF plain ``time``, ``lat`` and ``lon`` coordinates, longitudes in -180..180 and latitudes
    ascending, without the ``expver`` and ``number`` bookkeeping.

    Parameters
    ----------
    dataset : xr.Dataset
        As CDS returns it.

    Returns
    -------
    xr.Dataset
        The normalised dataset.
    """
    renames = {"valid_time": "time", "latitude": "lat", "longitude": "lon"}
    dataset = dataset.rename({old: new for old, new in renames.items() if old in dataset.variables})
    dataset = dataset.drop_vars([name for name in ("expver", "number") if name in dataset.variables])
    if float(dataset["lon"].max()) > 180:
        dataset = dataset.assign_coords(lon=((dataset["lon"] + 180) % 360) - 180)
    return dataset.sortby("lat").sortby("lon")


def combine(pieces: Sequence[xr.Dataset], specs: Mapping[str, Era5Variable], start: pd.Timestamp,
            end: pd.Timestamp) -> xr.Dataset:
    """
    Join downloaded pieces into one dataset over ``[start, end)``, accumulated fields relabelled to the hour's start.

    Parameters
    ----------
    pieces : Sequence[xr.Dataset]
        Normalised downloads.
    specs : Mapping[str, Era5Variable]
        The variables wanted.
    start : pd.Timestamp
        The first time included.
    end : pd.Timestamp
        The first time excluded.

    Returns
    -------
    xr.Dataset
        Every variable on one time axis, under its ERA5 short name.

    Raises
    ------
    RequestError
        If CDS returned no data for a variable asked for.
    """
    parts = []
    for spec in specs.values():
        held = [piece[[spec.short_name]] for piece in pieces if spec.short_name in piece.data_vars]
        if not held:
            raise RequestError(f"CDS returned no {spec.cds_name} ({spec.short_name})")
        series = xr.concat(held, dim="time") if len(held) > 1 else held[0]
        series = series.sortby("time").drop_duplicates("time")
        if spec.accumulated:
            series = series.assign_coords(time=series["time"] - np.timedelta64(1, "h"))
        parts.append(series)
    data = xr.merge(parts, join="outer", combine_attrs="drop")
    times = data["time"].values
    return data.isel(time=(times >= start.to_datetime64()) & (times < end.to_datetime64()))


def load_era5(spec: Mapping[str, Any]) -> Era5Source:
    """
    Declare an ERA5 source from its configuration entry.

    Parameters
    ----------
    spec : Mapping[str, Any]
        The keyword arguments of ``Era5Source`` (``id``, ``variables``, ``latency_days``, ``final_lag_days``), as in
        the sources file.

    Returns
    -------
    Era5Source
        The source.
    """
    arguments: Dict[str, Any] = {key: value for key, value in spec.items() if key != "type"}
    return Era5Source(**arguments)


__all__: Tuple[str, ...] = ("ERA5_VARIABLES", "Era5Source", "Era5Variable", "load_era5")
