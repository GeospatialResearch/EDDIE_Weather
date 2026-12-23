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
A gridded envlib product (e.g. the 3 km WRF hindcast of New Zealand), read through envlib's OGC API-EDR service.

envlib keeps one dataset ("collection") per variable. This source finds a product's collections by their envlib
``product_code``, and asks the API for:

* points: a ``position`` query per point and variable, the series of the grid cell nearest the point;
* areas: ``cube`` queries over the cells overlapping the area, split in time to stay within the API's limits.

The grid may be projected (WRF's is Lambert conformal, in metres); areas come back on it, as ``(time, y, x)`` with 2-D
``lat`` and ``lon`` coordinates and the grid's CRS in the ``crs_wkt`` attribute.

The service is used, rather than the ``envlib`` Python package, because that package needs numpy 2, and the EDDIE
core's pins hold numpy below 2.
"""
from dataclasses import dataclass
import io
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union
import urllib.parse

import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely import affinity
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
import xarray as xr

from eddie_weather.errors import RequestError, SourceUnavailableError, WeatherDataError
from eddie_weather.request import WeatherRequest
from eddie_weather.sources.base import BaseSource, CollectionVariable, SourceInfo, collection_variable, to_vocabulary
from eddie_weather.sources.grid import overlapping
from eddie_weather.variables import VARIABLES

log = logging.getLogger(__name__)

API_URL = "https://api.envlib.xyz"
#: Values asked for in one cube query, under the API's own limit (2,000,000 when checked) to keep within its deadline.
DEFAULT_MAX_VALUES = 1_000_000
#: Time steps asked for in one position query.
POSITION_MAX_STEPS = 24 * 366

#: How the WRF 3 km New Zealand hindcast's variables map to the vocabulary.
WRF_3KM_NZ: Dict[str, Union[str, Dict[str, Any]]] = {
    "precipitation": "precipitation",  # mm over the hour from its time stamp
    "temperature": {"name": "temperature", "offset": -273.15},  # K
    "specific_humidity": "specific_humidity",  # kg kg-1
    "wind_speed": "wind_speed",  # m s-1
    "wind_direction": "wind_direction",  # degrees
    "surface_pressure": {"name": "barometric_pressure", "scale": 0.01},  # Pa
    "shortwave_radiation": "radiation_incoming_shortwave",  # W m-2, instantaneous
    "longwave_radiation": "radiation_incoming_longwave",  # W m-2, instantaneous
    # kg m-2 s-1, an instantaneous rate: times 3600 s approximates the amount over the hour
    "evapotranspiration": {"name": "evapotranspiration", "scale": 3600.0},
}
#: Known products' variable mappings, used when a sources-file entry gives none.
PRODUCTS: Dict[str, Dict[str, Union[str, Dict[str, Any]]]] = {"wrf-3km-nz": WRF_3KM_NZ}


class HttpResponse(Protocol):  # pylint: disable=too-few-public-methods
    """What this source needs of an HTTP response: ``requests.Response`` has it."""

    status_code: int
    headers: Mapping[str, str]
    text: str

    def json(self) -> Dict[str, Any]:
        """
        Return the body as JSON.

        Returns
        -------
        Dict[str, Any]
            The parsed body.
        """


class HttpSession(Protocol):  # pylint: disable=too-few-public-methods
    """What this source needs of an HTTP session: ``requests.Session`` has it."""

    def get(self, url: str, params: str, timeout: float) -> HttpResponse:
        """
        Send a GET request.

        Parameters
        ----------
        url : str
            The URL.
        params : str
            The encoded query string.
        timeout : float
            Seconds to wait.

        Returns
        -------
        HttpResponse
            The response.
        """


class _TooLarge(WeatherDataError):
    """The API found a query over its limits (HTTP 413)."""


@dataclass
class _Window:
    """An area being filled from cube queries: its grid, cell centres, time steps, and the values so far."""

    grid: "EnvlibGrid"
    x: np.ndarray
    y: np.ndarray
    inside: np.ndarray
    times: pd.DatetimeIndex
    values: np.ndarray


Range = Tuple[int, int]


def _halves(x_range: Range, y_range: Range, t_range: Range) -> Optional[List[Tuple[Range, Range, Range]]]:
    """
    Split a query in two: along its longer side while it has more than one cell, then along time.

    Parameters
    ----------
    x_range : Range
        x indices, end excluded.
    y_range : Range
        y indices, end excluded.
    t_range : Range
        Time indices, end excluded.

    Returns
    -------
    Optional[List[Tuple[Range, Range, Range]]]
        The two halves, or None if the query is one cell and one time step.
    """
    sizes = [x_range[1] - x_range[0], y_range[1] - y_range[0], t_range[1] - t_range[0]]
    if max(sizes[0], sizes[1]) > 1:
        axis = 0 if sizes[0] >= sizes[1] else 1
    elif sizes[2] > 1:
        axis = 2
    else:
        return None
    ranges = [x_range, y_range, t_range]
    low, high = ranges[axis]
    middle = low + (high - low) // 2
    first, second = list(ranges), list(ranges)
    first[axis], second[axis] = (low, middle), (middle, high)
    return [(first[0], first[1], first[2]), (second[0], second[1], second[2])]


def _bbox(lon: np.ndarray, lat: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Return the CRS84 box of cell centres; across the antimeridian, west is greater than east, as EDR allows.

    Parameters
    ----------
    lon : np.ndarray
        Longitudes, -180 to 180.
    lat : np.ndarray
        Latitudes.

    Returns
    -------
    Tuple[float, float, float, float]
        West, south, east, north.
    """
    if lon.max() - lon.min() > 180:
        wrapped = np.mod(lon, 360)
        return float(wrapped.min()), float(lat.min()), float(wrapped.max() - 360), float(lat.max())
    return float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())


class EnvlibGrid:
    """A product's grid: cell-centre axes in its CRS, and the transforms to and from longitude/latitude."""

    def __init__(self, x: np.ndarray, y: np.ndarray, crs_wkt: str) -> None:
        """
        Describe a grid.

        Parameters
        ----------
        x : np.ndarray
            Cell centres along x, ascending.
        y : np.ndarray
            Cell centres along y, ascending.
        crs_wkt : str
            The grid's CRS.
        """
        self.x, self.y, self.crs_wkt = np.asarray(x, dtype=float), np.asarray(y, dtype=float), crs_wkt
        crs = pyproj.CRS.from_wkt(crs_wkt)
        self._forward = pyproj.Transformer.from_crs("OGC:CRS84", crs, always_xy=True)
        self._inverse = pyproj.Transformer.from_crs(crs, "OGC:CRS84", always_xy=True)

    def to_grid(self, geometry: BaseGeometry) -> BaseGeometry:
        """
        Transform a longitude/latitude geometry to the grid's CRS.

        Parameters
        ----------
        geometry : BaseGeometry
            The geometry, CRS84.

        Returns
        -------
        BaseGeometry
            The geometry in the grid's CRS.
        """
        return shapely.transform(geometry, lambda xy: np.column_stack(self._forward.transform(xy[:, 0], xy[:, 1])))

    def to_lonlat(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform grid coordinates to longitude and latitude.

        Parameters
        ----------
        x : np.ndarray
            Grid x.
        y : np.ndarray
            Grid y.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Longitudes (-180 to 180) and latitudes.
        """
        lon, lat = self._inverse.transform(x, y)
        return np.asarray(lon), np.asarray(lat)

    def cells_overlapping(self, geometry: BaseGeometry) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the smallest window of the grid holding every cell that overlaps a geometry, and which cells do.

        On a grid turned against longitude/latitude, the window also holds cells outside the geometry.

        Parameters
        ----------
        geometry : BaseGeometry
            The geometry, in the grid's CRS.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray]
            The window's x and y cell centres, and a ``(y, x)`` mask of the cells overlapping the geometry.
        """
        west, south, east, north = geometry.bounds
        x_index, y_index = overlapping(self.x, west, east), overlapping(self.y, south, north)
        if x_index.size == 0 or y_index.size == 0:
            return self.x[:0], self.y[:0], np.zeros((0, 0), dtype=bool)
        x, y = self.x[x_index[0]:x_index[-1] + 1], self.y[y_index[0]:y_index[-1] + 1]
        half_x, half_y = abs(self.x[1] - self.x[0]) / 2, abs(self.y[1] - self.y[0]) / 2
        centre_x, centre_y = np.meshgrid(x, y)
        cells = shapely.box(centre_x - half_x, centre_y - half_y, centre_x + half_x, centre_y + half_y)
        hit = shapely.intersects(cells, geometry) & ~shapely.touches(cells, geometry)
        if not hit.any():
            return x[:0], y[:0], np.zeros((0, 0), dtype=bool)
        rows, columns = np.nonzero(hit)
        rows_kept, columns_kept = slice(rows.min(), rows.max() + 1), slice(columns.min(), columns.max() + 1)
        return x[columns_kept], y[rows_kept], hit[rows_kept, columns_kept]

    def footprint(self) -> BaseGeometry:
        """
        Return the outer edges of the grid, in its CRS.

        Returns
        -------
        BaseGeometry
            The box of every cell.
        """
        half_x, half_y = abs(self.x[1] - self.x[0]) / 2, abs(self.y[1] - self.y[0]) / 2
        return box(self.x.min() - half_x, self.y.min() - half_y, self.x.max() + half_x, self.y.max() + half_y)


class EnvlibSource(BaseSource):  # pylint: disable=too-many-instance-attributes
    """A gridded envlib product, such as the 3 km WRF hindcast of New Zealand, read through envlib's EDR API."""

    cacheable = True

    def __init__(self, id: str = "envlib:wrf-3km-nz", product_code: str = "wrf-3km-nz", *,  # pylint: disable=W0622
                 variables: Optional[Mapping[str, Union[str, Mapping[str, Any], CollectionVariable]]] = None,
                 title: Optional[str] = None, api_url: str = API_URL, max_values: int = DEFAULT_MAX_VALUES,
                 timeout: float = 120.0, retries: int = 3, max_wait: float = 60.0,
                 session_factory: Optional[Callable[[], HttpSession]] = None) -> None:
        """
        Declare the source. Nothing is requested until it is first described or fetched from.

        Parameters
        ----------
        id : str
            The registry id.
        product_code : str
            The envlib product, e.g. ``wrf-3km-nz``.
        variables : Optional[Mapping[str, Union[str, Mapping[str, Any], CollectionVariable]]]
            For each vocabulary name, the envlib variable: its name alone, or ``{"name", "scale", "offset"}``. None
            uses the mapping known for the product.
        title : Optional[str]
            A human-readable name. None makes one from the product code.
        api_url : str
            The EDR API's root.
        max_values : int
            The most values to ask for in one query.
        timeout : float
            Seconds to wait for one response.
        retries : int
            How often to retry a query the API asks to be retried (it is busy, or the client is over its quota).
        max_wait : float
            The longest wait, in seconds, to retry after; a longer one fails the request at once, saying when to retry.
        session_factory : Optional[Callable[[], HttpSession]]
            Builds the HTTP session; for tests. None uses ``requests.Session``.

        Raises
        ------
        RequestError
            If no mapping is given for an unknown product, or a variable is not in the vocabulary.
        """
        mapping = variables if variables is not None else PRODUCTS.get(product_code)
        if mapping is None:
            raise RequestError(f"envlib source {id!r}: no variables given, and product {product_code!r} has no "
                               f"known mapping (known: {sorted(PRODUCTS)})")
        unknown = sorted(set(mapping) - set(VARIABLES))
        if unknown:
            raise RequestError(f"envlib source {id!r} maps unknown variable(s) {unknown}")
        self._id, self._product = id, product_code
        self._variables = {name: collection_variable(spec) for name, spec in mapping.items()}
        self._title = title or f"envlib {product_code}"
        self._api_url = api_url.rstrip("/")
        self._max_values, self._timeout, self._retries, self._max_wait = max_values, timeout, retries, max_wait
        self._session_factory = session_factory or _requests_session
        self._session: Optional[HttpSession] = None
        self._collections: Optional[Dict[str, Dict[str, Any]]] = None
        self._info: Optional[SourceInfo] = None
        self._grid: Optional[EnvlibGrid] = None
        self._lock = threading.RLock()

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
        Return what the product holds, from its collections' metadata.

        The period is the one every offered variable covers; licence and attribution are the collections' own.

        Returns
        -------
        SourceInfo
            The description.

        Raises
        ------
        WeatherDataError
            If the product's collections do not share one time step or licence.
        """
        with self._lock:
            if self._info is None:
                collections = self._product_collections()
                metas = [collections[spec.name] for spec in self._variables.values()]
                starts = [pd.Timestamp(meta["extent"]["temporal"]["interval"][0][0]) for meta in metas]
                ends = [pd.Timestamp(meta["extent"]["temporal"]["interval"][0][1]) for meta in metas]
                frequencies = {meta["envlib"].get("frequency_interval") for meta in metas}
                licences = {meta["envlib"].get("license") for meta in metas}
                if len(frequencies) != 1 or len(licences) != 1:
                    raise WeatherDataError(f"envlib product {self._product!r} mixes time steps {frequencies} or "
                                           f"licences {licences}; declare one source per kind")
                attributions = list(dict.fromkeys(meta["envlib"].get("attribution", "") for meta in metas))
                west, south, east, north = metas[0]["extent"]["spatial"]["bbox"][0]
                licence = licences.pop()
                self._info = SourceInfo(
                    id=self._id, title=self._title, variables=tuple(self._variables), frequency=frequencies.pop(),
                    bbox=(west, south, east + 360 if east < west else east, north),
                    time_start=max(starts).tz_convert(None), time_end=min(ends).tz_convert(None),
                    license=licence, attribution=" ".join(attributions),
                    version="+".join(sorted({str(meta["envlib"].get("version")) for meta in metas})),
                    redistribution=licence.upper().startswith(("CC-BY", "CC0")), time_label="start")
            return self._info

    def covers(self, request: WeatherRequest) -> bool:
        """
        Return whether the product holds every variable asked for, over the whole period and place.

        The place is checked against the grid's own outline, in its CRS, not just its longitude/latitude box.

        Parameters
        ----------
        request : WeatherRequest
            The request.

        Returns
        -------
        bool
            True if this source can answer the whole request.
        """
        if not super().covers(request):
            return False
        return self._grid_of().footprint().covers(self._grid_of().to_grid(_lonlat(request.where)))

    def fetch(self, request: WeatherRequest) -> xr.Dataset:
        """
        Ask the API for the request's data, and return it in the vocabulary's names and units.

        Parameters
        ----------
        request : WeatherRequest
            A request this source covers.

        Returns
        -------
        xr.Dataset
            Points as ``(time, point)``; an area as ``(time, y, x)`` with 2-D ``lat`` and ``lon``.
        """
        info = self.describe()
        if request.is_points:
            data = self._fetch_points(request, info)
        else:
            data = self._fetch_area(request, info)
        result = to_vocabulary(data, request.variables, self._variables, info)
        if "crs_wkt" in data.attrs:
            result.attrs["crs_wkt"] = data.attrs["crs_wkt"]
        return result

    def _fetch_points(self, request: WeatherRequest, info: SourceInfo) -> xr.Dataset:
        """
        Return the series of the cell nearest each point, one position query per point, variable and year.

        Parameters
        ----------
        request : WeatherRequest
            A point request.
        info : SourceInfo
            The source's description.

        Returns
        -------
        xr.Dataset
            The envlib variables on ``(time, point)``.
        """
        times = _time_steps(request.start, request.end, info.frequency)
        names = list(dict.fromkeys(spec.name for spec in self._variables_of(request)))
        columns: Dict[str, List[np.ndarray]] = {name: [] for name in names}
        cells: List[Tuple[float, float]] = []
        for lon, lat in request.points:
            cell = (np.nan, np.nan)
            for name in names:
                frame = self._position(name, lon, lat, times)
                columns[name].append(frame.set_index("time")[name].reindex(times).to_numpy(dtype="float64"))
                if len(frame):
                    cell = (float(frame["lon"].iloc[0]), float(frame["lat"].iloc[0]))
            cells.append(cell)
        data = xr.Dataset({name: (("time", "point"), np.stack(values, axis=1)) for name, values in columns.items()},
                          coords={"time": times.values})
        return data.assign_coords(lon=("point", [lon for lon, _ in cells]), lat=("point", [lat for _, lat in cells]),
                                  requested_lon=("point", [x for x, _ in request.points]),
                                  requested_lat=("point", [y for _, y in request.points]))

    def _fetch_area(self, request: WeatherRequest, info: SourceInfo) -> xr.Dataset:
        """
        Return every cell overlapping an area, by cube queries split in time.

        Parameters
        ----------
        request : WeatherRequest
            An area request.
        info : SourceInfo
            The source's description.

        Returns
        -------
        xr.Dataset
            The envlib variables on ``(time, y, x)``, with 2-D ``lat`` and ``lon``.

        Raises
        ------
        RequestError
            If the area overlaps no cell centre's cell, or its cells straddle the antimeridian.
        """
        grid = self._grid_of()
        x, y, inside = grid.cells_overlapping(grid.to_grid(_lonlat(request.where)))
        if not inside.any():
            raise RequestError(f"{request.where.wkt[:80]} overlaps no cell of source {self._id!r}")
        lon, lat = grid.to_lonlat(*np.meshgrid(x, y))
        times = _time_steps(request.start, request.end, info.frequency)
        steps_per_query = max(1, self._max_values // int(inside.sum()))
        data = xr.Dataset(coords={"time": times.values, "y": y, "x": x})
        for name in dict.fromkeys(spec.name for spec in self._variables_of(request)):
            values = np.full((times.size, y.size, x.size), np.nan, dtype="float64")
            window = _Window(grid, x, y, inside, times, values)
            for first in range(0, times.size, steps_per_query):
                self._fill(name, window, (0, x.size), (0, y.size), (first, min(first + steps_per_query, times.size)))
            values[:, ~inside] = np.nan
            data[name] = (("time", "y", "x"), values)
        return data.assign_coords(lon=(("y", "x"), lon), lat=(("y", "x"), lat)).assign_attrs(crs_wkt=grid.crs_wkt)

    def _fill(self, name: str, window: "_Window", x_range: Tuple[int, int], y_range: Tuple[int, int],
              t_range: Tuple[int, int]) -> None:
        """
        Fill part of an area's values with one cube query, splitting it when the API finds it too large.

        The API limits the bytes it decodes per query, and it decodes whole storage chunks, so a query is split in
        space first (halving its longer side), and in time only once it is down to one cell.

        Parameters
        ----------
        name : str
            The envlib variable.
        window : _Window
            The area being filled.
        x_range : Tuple[int, int]
            The part's x indices in the window, end excluded.
        y_range : Tuple[int, int]
            Its y indices.
        t_range : Tuple[int, int]
            Its time indices.

        Raises
        ------
        WeatherDataError
            If one cell and time step is still too large.
        """
        x, y = window.x[x_range[0]:x_range[1]], window.y[y_range[0]:y_range[1]]
        inside = window.inside[y_range[0]:y_range[1], x_range[0]:x_range[1]]
        if not inside.any():
            return
        times = window.times[t_range[0]:t_range[1]]
        lon, lat = window.grid.to_lonlat(*np.meshgrid(x, y))
        try:
            cube = self._cube(name, _bbox(lon[inside], lat[inside]), times[0], times[-1])
        except _TooLarge:
            parts = _halves(x_range, y_range, t_range)
            if parts is None:
                raise WeatherDataError(f"envlib refuses even one cell and time step of {name!r}") from None
            for part in parts:
                self._fill(name, window, *part)
            return
        if cube is not None:
            cube = cube.reindex(time=times.values).reindex(y=y, x=x, method="nearest", tolerance=1e-3)
            window.values[t_range[0]:t_range[1], y_range[0]:y_range[1], x_range[0]:x_range[1]] = \
                cube.transpose("time", "y", "x").values

    def _variables_of(self, request: WeatherRequest) -> List[CollectionVariable]:
        """
        Return the envlib variables a request needs.

        Parameters
        ----------
        request : WeatherRequest
            The request.

        Returns
        -------
        List[CollectionVariable]
            One per vocabulary variable asked for.
        """
        return [self._variables[name] for name in request.variables]

    def _position(self, name: str, lon: float, lat: float, times: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Return the series of the cell nearest a point, in pieces of at most a year.

        Parameters
        ----------
        name : str
            The envlib variable.
        lon : float
            The point's longitude.
        lat : float
            The point's latitude.
        times : pd.DatetimeIndex
            The time steps wanted.

        Returns
        -------
        pd.DataFrame
            Columns ``time``, ``lon``, ``lat`` and ``name``.
        """
        frames = []
        for first in range(0, times.size, POSITION_MAX_STEPS):
            chunk = times[first:first + POSITION_MAX_STEPS]
            response = self._get(f"collections/{self._collection_id(name)}/position", {
                "coords": f"POINT({lon} {lat})", "datetime": _interval(chunk[0], chunk[-1]), "f": "CSV",
                "parameter-name": name})
            if response is not None:
                frames.append(pd.read_csv(io.StringIO(response.text), parse_dates=["time"]))
        if not frames:
            return pd.DataFrame({"time": pd.to_datetime([]), "lon": [], "lat": [], name: []})
        frame = pd.concat(frames, ignore_index=True)
        frame["time"] = frame["time"].dt.tz_convert(None)
        return frame

    def _cube(self, name: str, bbox: Sequence[float], first: pd.Timestamp,
              last: pd.Timestamp) -> Optional[xr.DataArray]:
        """
        Return one cube query's values.

        Parameters
        ----------
        name : str
            The envlib variable.
        bbox : Sequence[float]
            West, south, east, north, CRS84: every cell whose centre is inside comes back.
        first : pd.Timestamp
            The first time step.
        last : pd.Timestamp
            The last time step, included.

        Returns
        -------
        Optional[xr.DataArray]
            The values on ``(time, y, x)``, or None if the query selects nothing.
        """
        margin = 1e-7
        padded = (bbox[0] - margin, bbox[1] - margin, bbox[2] + margin, bbox[3] + margin)
        padded = tuple(((value + 180) % 360) - 180 if index in (0, 2) else value for index, value in enumerate(padded))
        response = self._get(f"collections/{self._collection_id(name)}/cube", {
            "bbox": ",".join(f"{value:.9f}" for value in padded), "datetime": _interval(first, last),
            "parameter-name": name})
        if response is None:
            return None
        return coverage_to_dataarray(response.json(), name)

    def _grid_of(self) -> EnvlibGrid:
        """
        Return the product's grid, read once from a cube of a time-invariant collection over the whole product.

        A time-invariant field (e.g. the model's terrain height) is one time step, so the whole grid of it is small.
        A field with a time axis is stored in chunks of many steps, and the API would decode far too much of it.

        Returns
        -------
        EnvlibGrid
            The grid.

        Raises
        ------
        WeatherDataError
            If the product has no time-invariant collection, or the API returns no grid.
        """
        with self._lock:
            if self._grid is None:
                static = [collection for collection in self._product_collections().values()
                          if len(set(collection["extent"]["temporal"]["interval"][0])) == 1]
                if not static:
                    raise WeatherDataError(f"envlib product {self._product!r} has no time-invariant collection to "
                                           "read its grid from")
                collection = static[0]
                west, south, east, north = collection["extent"]["spatial"]["bbox"][0]
                instant = pd.Timestamp(collection["extent"]["temporal"]["interval"][0][0])
                response = self._get(f"collections/{collection['id']}/cube", {
                    "bbox": f"{west},{south},{east},{north}", "datetime": _interval(instant, instant)})
                if response is None:
                    raise WeatherDataError(f"envlib returned no grid for {self._product!r}")
                coverage = response.json()
                axes = coverage["domain"]["axes"]
                wkt = coverage["domain"]["referencing"][0]["system"].get("envlib:wkt") or "OGC:CRS84"
                self._grid = EnvlibGrid(np.sort(axes["x"]["values"]), np.sort(axes["y"]["values"]), wkt)
            return self._grid

    def _product_collections(self) -> Dict[str, Dict[str, Any]]:
        """
        Return the product's collections, by envlib variable name: the latest version of each.

        Returns
        -------
        Dict[str, Dict[str, Any]]
            Each collection's metadata, as the API describes it.

        Raises
        ------
        WeatherDataError
            If a variable this source maps has no collection.
        """
        with self._lock:
            if self._collections is None:
                response = self._get("collections", {})
                found: Dict[str, Dict[str, Any]] = {}
                for collection in (response.json() if response is not None else {}).get("collections", []):
                    meta = collection.get("envlib", {})
                    if meta.get("product_code") != self._product:
                        continue
                    held = found.get(meta.get("variable"))
                    if held is None or str(meta.get("version")) > str(held["envlib"].get("version")):
                        found[meta.get("variable")] = collection
                missing = sorted({spec.name for spec in self._variables.values()} - set(found))
                if missing:
                    raise WeatherDataError(f"envlib has no {self._product!r} collection for {missing}")
                self._collections = found
            return self._collections

    def _collection_id(self, name: str) -> str:
        """
        Return the collection id of an envlib variable.

        Parameters
        ----------
        name : str
            The envlib variable.

        Returns
        -------
        str
            Its collection (envlib dataset) id.
        """
        return str(self._product_collections()[name]["id"])

    def _get(self, path: str, params: Mapping[str, str]) -> Optional[HttpResponse]:
        """
        Send one GET to the API, retrying when it asks to be retried.

        Parameters
        ----------
        path : str
            The path under the API root.
        params : Mapping[str, str]
            The query parameters.

        Returns
        -------
        Optional[HttpResponse]
            The response, or None for 204 (the query selects nothing).

        Raises
        ------
        SourceUnavailableError
            If the API refuses the query, asks for a longer wait than ``max_wait``, or is still busy after the retries.
        _TooLarge
            If the API finds the query over its limits.
        """
        with self._lock:
            if self._session is None:
                self._session = self._session_factory()
            session = self._session
        url = f"{self._api_url}/{path}"
        query = urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
        for attempt in range(self._retries + 1):
            began = time.monotonic()
            response = session.get(url, params=query, timeout=self._timeout)
            log.debug("envlib %s?%s: HTTP %d in %.1f s", path, query, response.status_code, time.monotonic() - began)
            if response.status_code == 200:
                return response
            if response.status_code == 204:
                return None
            if response.status_code == 413:
                raise _TooLarge(f"envlib API found {url}?{query} too large: {response.text[:300]}")
            if response.status_code in (429, 503):
                wait = float(response.headers.get("Retry-After", 60))
                if wait > self._max_wait or attempt == self._retries:
                    kind = "over its quota" if response.status_code == 429 else "busy"
                    raise SourceUnavailableError(f"envlib is {kind}; retry after {wait:.0f} s", retry_after=wait)
                log.warning("envlib asked to retry %s in %.0f s (HTTP %d)", path, wait, response.status_code)
                time.sleep(wait)
                continue
            raise SourceUnavailableError(f"envlib API refused {url}?{query}: HTTP {response.status_code} "
                                         f"{response.text[:300]}")
        raise SourceUnavailableError(f"envlib API still busy after {self._retries} retries: {url}")  # pragma: no cover


def coverage_to_dataarray(coverage: Mapping[str, Any], name: str) -> xr.DataArray:
    """
    Read one parameter of a CoverageJSON grid coverage.

    Parameters
    ----------
    coverage : Mapping[str, Any]
        The coverage.
    name : str
        The parameter.

    Returns
    -------
    xr.DataArray
        Its values on the coverage's axes (``t`` named ``time``), nulls as NaN.
    """
    axes = coverage["domain"]["axes"]
    block = coverage["ranges"][name]
    names = ["time" if axis == "t" else axis for axis in block["axisNames"]]
    values = pd.to_numeric(pd.Series(block["values"], dtype="object"), errors="coerce").to_numpy(dtype="float64")
    coords: Dict[str, Any] = {}
    for axis, dim in zip(block["axisNames"], names):
        axis_values = axes[axis]["values"]
        coords[dim] = (pd.to_datetime(axis_values).tz_convert(None).values if axis == "t"
                       else np.asarray(axis_values, dtype="float64"))
    return xr.DataArray(values.reshape(block["shape"]), dims=names, coords=coords)


def _time_steps(start: pd.Timestamp, end: pd.Timestamp, frequency: str) -> pd.DatetimeIndex:
    """
    Return the time steps in ``[start, end)``.

    Parameters
    ----------
    start : pd.Timestamp
        The first time included.
    end : pd.Timestamp
        The first time excluded.
    frequency : str
        The time step.

    Returns
    -------
    pd.DatetimeIndex
        The steps.
    """
    steps = pd.date_range(start, end, freq=frequency, inclusive="left")
    return steps if steps.size else pd.DatetimeIndex([start])


def _interval(first: pd.Timestamp, last: pd.Timestamp) -> str:
    """
    Format an EDR ``datetime`` interval; both ends are included.

    Parameters
    ----------
    first : pd.Timestamp
        The first time.
    last : pd.Timestamp
        The last time.

    Returns
    -------
    str
        ``first/last`` in RFC 3339, UTC.
    """
    return f"{first:%Y-%m-%dT%H:%M:%S}Z/{last:%Y-%m-%dT%H:%M:%S}Z"


def _lonlat(geometry: BaseGeometry) -> BaseGeometry:
    """
    Return a geometry with longitudes in -180 to 180, as projections expect.

    Parameters
    ----------
    geometry : BaseGeometry
        The geometry, longitudes -180 to 360.

    Returns
    -------
    BaseGeometry
        The geometry, shifted by -360 degrees if it lies wholly east of 180.
    """
    return affinity.translate(geometry, xoff=-360) if geometry.bounds[0] >= 180 else geometry


def _requests_session() -> HttpSession:
    """
    Build an HTTP session.

    Returns
    -------
    HttpSession
        A ``requests.Session``.
    """
    import requests  # pylint: disable=import-outside-toplevel  # keeps import of the package light
    session = requests.Session()
    session.headers["User-Agent"] = "eddie_weather (https://github.com/GeospatialResearch/EDDIE_Weather)"
    return session


def load_envlib(spec: Mapping[str, Any]) -> EnvlibSource:
    """
    Declare an envlib source from its configuration entry.

    Parameters
    ----------
    spec : Mapping[str, Any]
        The keyword arguments of ``EnvlibSource`` (``id``, ``product_code``, ``variables``, ``title``, ``api_url``,
        ``max_values``), as in the sources file.

    Returns
    -------
    EnvlibSource
        The source.
    """
    arguments: Dict[str, Any] = {key: value for key, value in spec.items() if key != "type"}
    return EnvlibSource(**arguments)
