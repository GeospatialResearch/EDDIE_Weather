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

"""Tests for the envlib source, against a fake EDR API serving a small projected grid."""
import json
import pathlib
from typing import Any, Dict, List, Mapping, Optional
import urllib.parse

import numpy as np
import pandas as pd
import pyproj
import pytest

from eddie_weather.errors import SourceUnavailableError
from eddie_weather.request import WeatherRequest
from eddie_weather.sources import EnvlibSource, load_sources_file

#: New Zealand Transverse Mercator: a projected grid, like WRF's own.
CRS = pyproj.CRS.from_epsg(2193)
X = 1540000.0 + 3000.0 * np.arange(20)
Y = 5150000.0 + 3000.0 * np.arange(20)
TIMES = pd.date_range("2021-07-01", "2021-07-31 23:00", freq="1h")
TO_LONLAT = pyproj.Transformer.from_crs(CRS, "OGC:CRS84", always_xy=True)
TO_GRID = pyproj.Transformer.from_crs("OGC:CRS84", CRS, always_xy=True)
CENTRE_LON, CENTRE_LAT = TO_LONLAT.transform(*np.meshgrid(X, Y))
COLLECTIONS = {"precipitation": "p001", "temperature": "t001", "altitude": "a001"}


def value(name: str, step: np.ndarray, row: np.ndarray, column: np.ndarray) -> np.ndarray:
    """
    Return the fake value of a variable at time steps and cells.

    Parameters
    ----------
    name : str
        The envlib variable.
    step : np.ndarray
        Hours from the first time.
    row : np.ndarray
        y indices.
    column : np.ndarray
        x indices.

    Returns
    -------
    np.ndarray
        The values, rounded as JSON carries them.
    """
    base = {"precipitation": 0.0, "temperature": 280.0, "altitude": 100.0}[name]
    return np.round(base + 0.001 * step + 0.1 * column + 0.01 * row, 6)


class FakeResponse:  # pylint: disable=too-few-public-methods
    """An HTTP response."""

    def __init__(self, status_code: int, body: Any = "", headers: Optional[Dict[str, str]] = None) -> None:  # noqa
        """
        Create the response.

        Parameters
        ----------
        status_code : int
            The status.
        body : Any
            JSON-able data, or text.
        headers : Optional[Dict[str, str]]
            Headers.
        """
        self.status_code = status_code
        self.headers = headers or {}
        self._body = body
        self.text = body if isinstance(body, str) else json.dumps(body)

    def json(self) -> Dict[str, Any]:
        """
        Return the body.

        Returns
        -------
        Dict[str, Any]
            The JSON body.
        """
        return self._body


def collection(name: str) -> Dict[str, Any]:
    """
    Describe one fake collection as the API does.

    Parameters
    ----------
    name : str
        The envlib variable.

    Returns
    -------
    Dict[str, Any]
        The collection.
    """
    static = name == "altitude"
    interval = (["2021-07-01T00:00:00Z", "2021-07-01T00:00:00Z"] if static
                else ["2021-07-01T00:00:00Z", "2021-07-31T23:00:00Z"])
    return {"id": COLLECTIONS[name],
            "extent": {"spatial": {"bbox": [[float(CENTRE_LON.min()), float(CENTRE_LAT.min()),
                                             float(CENTRE_LON.max()), float(CENTRE_LAT.max())]]},
                       "temporal": {"interval": [interval]}},
            "envlib": {"product_code": "fake-grid", "variable": name, "version": "1", "license": "CC-BY-4.0",
                       "attribution": "Fake grid.", "frequency_interval": None if static else "1h"}}


class FakeEdr:  # pylint: disable=too-few-public-methods
    """A fake envlib EDR API: collections, position (CSV) and cube (CoverageJSON) queries."""

    def __init__(self, max_cells: int = 10_000, refuse: Optional[FakeResponse] = None) -> None:
        """
        Create the API.

        Parameters
        ----------
        max_cells : int
            Cube queries over more cells than this are refused as too large (HTTP 413).
        refuse : Optional[FakeResponse]
            Answer every data query with this instead.
        """
        self.max_cells, self.refuse = max_cells, refuse
        self.queries: List[str] = []

    def get(self, url: str, params: str, timeout: float) -> FakeResponse:
        """
        Answer a GET.

        Parameters
        ----------
        url : str
            The URL.
        params : str
            The encoded query.
        timeout : float
            Unused.

        Returns
        -------
        FakeResponse
            The answer.
        """
        assert timeout > 0
        path = url.split("api.envlib.xyz/")[1]
        query = dict(urllib.parse.parse_qsl(params))
        self.queries.append(path)
        if path == "collections":
            return FakeResponse(200, {"collections": [collection(name) for name in COLLECTIONS]})
        if self.refuse is not None:
            return self.refuse
        name = next(name for name, ident in COLLECTIONS.items() if f"/{ident}/" in path)
        first, last = (pd.Timestamp(part).tz_convert(None) for part in query["datetime"].split("/"))
        steps = np.flatnonzero((TIMES >= first) & (TIMES <= last)) if name != "altitude" else np.array([0])
        if path.endswith("/position"):
            return self._position(name, query["coords"], steps)
        return self._cube(name, [float(part) for part in query["bbox"].split(",")], steps)

    @staticmethod
    def _position(name: str, coords: str, steps: np.ndarray) -> FakeResponse:
        """
        Answer a position query with the nearest cell's series, as CSV.

        Parameters
        ----------
        name : str
            The variable.
        coords : str
            ``POINT(lon lat)``.
        steps : np.ndarray
            The time steps selected.

        Returns
        -------
        FakeResponse
            The CSV.
        """
        lon, lat = (float(part) for part in coords[6:-1].split())
        x, y = TO_GRID.transform(lon, lat)
        column, row = int(np.abs(X - x).argmin()), int(np.abs(Y - y).argmin())
        lines = [f"time,x,y,lon,lat,{name}"]
        for step in steps:
            lines.append(f"{TIMES[step]:%Y-%m-%dT%H:%M:%S}Z,{X[column]},{Y[row]},{CENTRE_LON[row, column]},"
                         f"{CENTRE_LAT[row, column]},{value(name, step, row, column)}")
        return FakeResponse(200, "\n".join(lines))

    def _cube(self, name: str, bbox: List[float], steps: np.ndarray) -> FakeResponse:
        """
        Answer a cube query: the smallest grid rectangle holding the cells whose centres are in the box.

        Parameters
        ----------
        name : str
            The variable.
        bbox : List[float]
            West, south, east, north.
        steps : np.ndarray
            The time steps selected.

        Returns
        -------
        FakeResponse
            The CoverageJSON, or 413 if the rectangle has too many cells.
        """
        inside = (CENTRE_LON >= bbox[0]) & (CENTRE_LON <= bbox[2])
        inside &= (CENTRE_LAT >= bbox[1]) & (CENTRE_LAT <= bbox[3])
        rows, columns = np.nonzero(inside)
        if rows.size == 0 or steps.size == 0:
            return FakeResponse(204)
        rows = np.arange(rows.min(), rows.max() + 1)
        columns = np.arange(columns.min(), columns.max() + 1)
        if name != "altitude" and rows.size * columns.size > self.max_cells:
            return FakeResponse(413, {"code": "RequestTooLarge"})
        values = value(name, steps[:, None, None], rows[None, :, None], columns[None, None, :])
        return FakeResponse(200, {
            "type": "Coverage",
            "domain": {"axes": {"x": {"values": list(X[columns])}, "y": {"values": list(Y[rows])},
                                "t": {"values": [f"{TIMES[step]:%Y-%m-%dT%H:%M:%S}Z" for step in steps]}},
                       "referencing": [{"coordinates": ["x", "y"],
                                        "system": {"type": "ProjectedCRS", "envlib:wkt": CRS.to_wkt()}}]},
            "ranges": {name: {"axisNames": ["t", "y", "x"], "shape": list(values.shape),
                              "values": values.ravel().tolist()}}})


def envlib(api: FakeEdr, **kwargs: Any) -> EnvlibSource:  # noqa: ANN401
    """
    Declare an envlib source over the fake API.

    Parameters
    ----------
    api : FakeEdr
        The fake API.
    **kwargs : Any
        Other arguments of ``EnvlibSource``.

    Returns
    -------
    EnvlibSource
        The source.
    """
    arguments: Dict[str, Any] = {"variables": {"precipitation": "precipitation",
                                               "temperature": {"name": "temperature", "offset": -273.15}}}
    arguments.update(kwargs)
    return EnvlibSource("envlib:fake", "fake-grid", session_factory=lambda: api, **arguments)


def lonlat(column: float, row: float) -> tuple:
    """
    Return the longitude and latitude of a position on the fake grid, in cell indices.

    Parameters
    ----------
    column : float
        x index.
    row : float
        y index.

    Returns
    -------
    tuple
        (lon, lat).
    """
    return TO_LONLAT.transform(X[0] + 3000.0 * column, Y[0] + 3000.0 * row)


def test_described_from_the_collections() -> None:
    """Period, licence and attribution come from the collections the source maps."""
    info = envlib(FakeEdr()).describe()

    assert (info.time_start, info.time_end) == (pd.Timestamp("2021-07-01"), pd.Timestamp("2021-07-31 23:00"))
    assert info.frequency == "1h" and info.license == "CC-BY-4.0" and info.redistribution
    assert info.attribution == "Fake grid." and info.variables == ("precipitation", "temperature")


def test_a_point_gets_its_nearest_cell(tmp_path: pathlib.Path) -> None:
    """Values of the cell nearest the point, in the vocabulary's units, with where they came from."""
    del tmp_path
    lon, lat = lonlat(4.3, 7.8)
    request = WeatherRequest.create(["precipitation", "temperature"], [(lon, lat)], "2021-07-02", "2021-07-02 03:00")

    data = envlib(FakeEdr()).fetch(request)

    steps = np.arange(24, 27)
    np.testing.assert_allclose(data["precipitation"].values[:, 0], value("precipitation", steps, 8, 4))
    np.testing.assert_allclose(data["temperature"].values[:, 0], value("temperature", steps, 8, 4) - 273.15)
    assert float(data["requested_lon"][0]) == lon and abs(float(data["lon"][0]) - CENTRE_LON[8, 4]) < 1e-9
    assert data["temperature"].attrs["units"] == "degC" and data.attrs["source"] == "envlib:fake"


def test_an_area_gets_its_overlapping_cells_on_the_grid() -> None:
    """An area comes back on the grid's own axes, cells outside it masked, every cell inside it filled."""
    corners = [lonlat(2.6, 3.6), lonlat(6.4, 3.6), lonlat(6.4, 6.4), lonlat(2.6, 6.4), lonlat(2.6, 3.6)]
    polygon = "POLYGON((" + ", ".join(f"{x} {y}" for x, y in corners) + "))"
    request = WeatherRequest.create("precipitation", polygon, "2021-07-02", "2021-07-02 02:00")

    data = envlib(FakeEdr()).fetch(request)

    # Cell 3 spans 2.5 to 3.5 and overlaps 2.6; cell 2 spans 1.5 to 2.5 and does not.
    assert list(data["x"].values) == list(X[3:7]) and list(data["y"].values) == list(Y[4:7])
    assert data["lon"].dims == ("y", "x") and "crs_wkt" in data.attrs
    expected = value("precipitation", np.arange(24, 26)[:, None, None], np.arange(4, 7)[None, :, None],
                     np.arange(3, 7)[None, None, :])
    np.testing.assert_allclose(data["precipitation"].values, expected)


def test_queries_too_large_are_split_until_they_fit() -> None:
    """The API refuses more than six cells a query here: the area still comes back whole."""
    api = FakeEdr(max_cells=6)
    request = WeatherRequest.create("precipitation", (*lonlat(2.6, 3.6), *lonlat(6.4, 6.4)), "2021-07-02",
                                    "2021-07-02 02:00")

    data = envlib(api).fetch(request)

    assert int(data["precipitation"].isnull().sum()) < data["precipitation"].size
    assert sum(path.endswith("/cube") for path in api.queries) > 3
    inside = ~np.isnan(data["precipitation"].values[0])
    assert inside.sum() >= 12


def test_the_grid_outline_decides_coverage() -> None:
    """Inside the projected grid is covered; outside it, or another variable, is not."""
    source = envlib(FakeEdr())

    assert source.covers(WeatherRequest.create("precipitation", lonlat(10, 10), "2021-07-02", "2021-07-03"))
    assert not source.covers(WeatherRequest.create("precipitation", lonlat(25, 10), "2021-07-02", "2021-07-03"))
    assert not source.covers(WeatherRequest.create("wind_speed", lonlat(10, 10), "2021-07-02", "2021-07-03"))
    assert not source.covers(WeatherRequest.create("precipitation", lonlat(10, 10), "2021-08-02", "2021-08-03"))


def test_a_long_wait_fails_at_once_saying_when_to_retry() -> None:
    """Over quota, with an hour to wait: the request fails now, with the wait, rather than blocking."""
    api = FakeEdr(refuse=FakeResponse(429, {"code": "QuotaExceeded"}, {"Retry-After": "3600"}))
    request = WeatherRequest.create("precipitation", [lonlat(4, 4)], "2021-07-02", "2021-07-03")

    with pytest.raises(SourceUnavailableError) as raised:
        envlib(api).fetch(request)

    assert raised.value.retry_after == 3600 and "quota" in str(raised.value)


def test_declared_in_a_sources_file_with_the_known_mapping(tmp_path: pathlib.Path) -> None:
    """``{"type": "envlib"}`` with a known product needs no variable mapping."""
    path = tmp_path / "sources.json"
    path.write_text(json.dumps({"sources": [{"type": "envlib", "id": "envlib:wrf-3km-nz",
                                             "product_code": "wrf-3km-nz"}]}), encoding="utf-8")

    source = load_sources_file(path).get("envlib:wrf-3km-nz")

    assert isinstance(source, EnvlibSource)
    mapping: Mapping[str, Any] = source._variables  # pylint: disable=protected-access
    assert mapping["surface_pressure"].scale == 0.01 and mapping["temperature"].offset == -273.15
