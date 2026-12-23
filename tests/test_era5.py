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

"""Tests for the ERA5 source, against a fake CDS that writes files the way the real one does."""
import json
import pathlib
from typing import Any, Dict, List
import zipfile

import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

import eddie_weather as ew
from eddie_weather.errors import RequestError, SourceUnavailableError
from eddie_weather.request import WeatherRequest
from eddie_weather.sources import Era5Source, SourceRegistry, load_sources_file
from eddie_weather.sources.era5 import CDS_DATASET, ERA5_VARIABLES, GRID_LAT, GRID_LON, cds_area, cds_requests

BY_CDS_NAME = {spec.cds_name: spec for spec in ERA5_VARIABLES.values()}
BASE = {"t2m": 280.0, "tp": 0.001, "msl": 101000.0, "sst": 275.0, "lsm": 0.5, "u10": 5.0, "v10": -3.0}
NOW = pd.Timestamp("2026-12-23 12:00")


def era5_value(short_name: str, times: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """
    Return the fake ERA5 value of a variable at CDS time stamps and cell centres.

    Every time and cell has its own value, and longitude enters through its sine, so -180 and 180 agree.

    Parameters
    ----------
    short_name : str
        The ERA5 short name.
    times : np.ndarray
        CDS time stamps.
    lat : np.ndarray
        Latitudes.
    lon : np.ndarray
        Longitudes.

    Returns
    -------
    np.ndarray
        Values on ``(time, lat, lon)``, float32.
    """
    hours = (pd.DatetimeIndex(times) - pd.Timestamp("2000-01-01")) / pd.Timedelta(hours=1)
    scale = 1e-6 if short_name == "tp" else 1.0
    varying = np.asarray(hours)[:, None, None] * 1e-2 + 0.1 * lat[None, :, None]
    varying = varying + np.sin(np.radians(lon))[None, None, :]
    return (BASE.get(short_name, 1.0) + scale * varying).astype("float32")


class FakeCds:  # pylint: disable=too-few-public-methods
    """A CDS client that answers ``reanalysis-era5-single-levels`` requests with ``era5_value``."""

    def __init__(self) -> None:
        """Start with no requests."""
        self.requests: List[Dict[str, Any]] = []

    def retrieve(self, name: str, request: Dict[str, Any], target: str) -> None:
        """
        Write the requested data as CDS does: one NetCDF, or a ZIP of instantaneous and accumulated files.

        Parameters
        ----------
        name : str
            The dataset.
        request : Dict[str, Any]
            The request body.
        target : str
            Where to write.
        """
        assert name == CDS_DATASET and request["data_format"] == "netcdf"
        self.requests.append(request)
        north, west, south, east = request["area"]
        lat = GRID_LAT[(GRID_LAT <= north + 1e-9) & (GRID_LAT >= south - 1e-9)]
        lon = GRID_LON[(GRID_LON >= west - 1e-9) & (GRID_LON <= east + 1e-9)]
        times = pd.DatetimeIndex([pd.Timestamp(f"{request['year'][0]}-{request['month'][0]}-{day} {hour}")
                                  for day in request["day"] for hour in request["time"]])
        kinds: Dict[str, xr.Dataset] = {}
        for cds_name in request["variable"]:
            spec = BY_CDS_NAME[cds_name]
            kind = "accum" if spec.accumulated else "instant"
            dataset = kinds.setdefault(kind, xr.Dataset(coords={"valid_time": times.values, "latitude": lat,
                                                                "longitude": lon, "number": 0, "expver": "0001"}))
            dataset[spec.short_name] = (("valid_time", "latitude", "longitude"),
                                        era5_value(spec.short_name, times.values, lat, lon))
        if len(kinds) == 1:
            next(iter(kinds.values())).to_netcdf(target)
            return
        folder = pathlib.Path(target).parent
        with zipfile.ZipFile(target, "w") as archive:
            for kind, dataset in kinds.items():
                inner = folder / f"data_stream-oper_stepType-{kind}.nc"
                dataset.to_netcdf(inner)
                archive.write(inner, inner.name)
                inner.unlink()


@pytest.fixture(name="cds")
def fixture_cds() -> FakeCds:
    """
    Return a fake CDS.

    Returns
    -------
    FakeCds
        The client.
    """
    return FakeCds()


def era5(cds: FakeCds, now: pd.Timestamp = NOW, **kwargs: Any) -> Era5Source:  # noqa: ANN401
    """
    Declare an ERA5 source over the fake CDS.

    Parameters
    ----------
    cds : FakeCds
        The fake client.
    now : pd.Timestamp
        The current time the source sees.
    **kwargs : Any
        Other arguments of ``Era5Source``.

    Returns
    -------
    Era5Source
        The source.
    """
    return Era5Source(client_factory=lambda: cds, now=lambda: now, **kwargs)


def test_one_request_per_month_and_one_more_hour_of_accumulations() -> None:
    """[30 Jan, 1 Feb) needs January's days, then precipitation stamped 1 Feb 00:00, which covers 23:00-24:00."""
    specs = {name: ERA5_VARIABLES[name] for name in ("temperature", "precipitation")}
    area = [-43.0, 172.0, -44.0, 173.0]

    bodies = cds_requests(specs, pd.Timestamp("2021-01-30"), pd.Timestamp("2021-02-01"), area)

    assert [(body["month"], body["day"], len(body["time"]), body["variable"]) for body in bodies] == [
        (["01"], ["30", "31"], 24, ["2m_temperature", "total_precipitation"]),
        (["02"], ["01"], 1, ["total_precipitation"])]
    assert bodies[1]["time"] == ["00:00"] and bodies[0]["area"] == area


def test_no_extra_hour_without_accumulations_or_inside_a_day() -> None:
    """Instantaneous fields need nothing more; nor does a period ending inside a day already asked for."""
    temperature = {"temperature": ERA5_VARIABLES["temperature"]}
    precipitation = {"precipitation": ERA5_VARIABLES["precipitation"]}

    assert len(cds_requests(temperature, pd.Timestamp("2021-01-30"), pd.Timestamp("2021-03-01"), [0, 0, 0, 0])) == 2
    assert len(cds_requests(precipitation, pd.Timestamp("2021-01-30"), pd.Timestamp("2021-01-30 06:00"),
                            [0, 0, 0, 0])) == 1


def test_the_area_asked_for_has_a_margin_of_one_cell() -> None:
    """A point gets its nearest cell and its neighbours; an area its overlapping cells and a ring around them."""
    point = WeatherRequest.create("temperature", (172.6, -43.5), "2021-01-01", "2021-01-02")
    area = WeatherRequest.create("temperature", (172.6, -43.6, 173.0, -43.2), "2021-01-01", "2021-01-02")

    assert cds_area(point) == [-43.25, 172.25, -43.75, 172.75]
    assert cds_area(area) == [-43.0, 172.25, -43.75, 173.25]


def test_points_in_vocabulary_units_with_accumulations_relabelled(cds: FakeCds) -> None:
    """Temperature in degrees Celsius at its stamp; precipitation at 00:00 is CDS's 01:00 value, in mm."""
    source = era5(cds)
    request = WeatherRequest.create(["temperature", "precipitation"], [(172.6, -43.5)], "2021-03-05",
                                    "2021-03-05 03:00")

    data = source.fetch(request)

    times = pd.date_range("2021-03-05", periods=3, freq="1h")
    lat, lon = np.array([-43.5]), np.array([172.5])
    expected_t = era5_value("t2m", times.values, lat, lon)[:, 0, 0] - 273.15
    expected_p = 1000 * era5_value("tp", (times + pd.Timedelta(hours=1)).values, lat, lon)[:, 0, 0]
    np.testing.assert_allclose(data["temperature"].values[:, 0], expected_t, rtol=1e-6)
    np.testing.assert_allclose(data["precipitation"].values[:, 0], expected_p, rtol=1e-5)
    assert float(data["lon"][0]) == 172.5 and float(data["requested_lon"][0]) == 172.6
    assert data["precipitation"].attrs["units"] == "mm" and data.attrs["license"] == "CC-BY-4.0"
    assert data.attrs["source"] == "era5" and "Copernicus" in data.attrs["attribution"]


def test_an_area_gets_its_overlapping_cells(cds: FakeCds) -> None:
    """The margin CDS was asked for is cut away again."""
    request = WeatherRequest.create("sea_level_pressure", (172.6, -43.6, 173.0, -43.2), "2021-03-05",
                                    "2021-03-05 02:00")

    data = era5(cds).fetch(request)

    assert list(data["lat"].values) == [-43.5, -43.25] and list(data["lon"].values) == [172.5, 172.75, 173.0]
    expected = era5_value("msl", pd.date_range("2021-03-05", periods=2, freq="1h").values, data["lat"].values,
                          data["lon"].values) / 100
    np.testing.assert_allclose(data["sea_level_pressure"].values, expected, rtol=1e-6)


def test_described_period_follows_the_clock() -> None:
    """Data to six days ago, in whole days; final ERA5 to the start of the month three months ago."""
    info = Era5Source(now=lambda: NOW).describe()

    assert info.time_end == pd.Timestamp("2026-12-16 23:00") and info.coverage_end == pd.Timestamp("2026-12-17")
    assert info.final_until == pd.Timestamp("2026-09-01") and info.time_start == pd.Timestamp("1940-01-01")


def test_provisional_months_are_cached_then_replaced_once_final(cds: FakeCds, tmp_path: pathlib.Path) -> None:
    """March 2021 seen in April is ERA5T: kept as provisional, reused, then fetched again once final."""
    early = SourceRegistry([era5(cds, now=pd.Timestamp("2021-04-20"), variables=["temperature"])])
    late = SourceRegistry([era5(cds, now=pd.Timestamp("2021-08-01"), variables=["temperature"])])
    arguments = {"where": (172.6, -43.5), "start": "2021-03-05", "end": "2021-03-06", "cache_dir": tmp_path}

    ew.get("temperature", registry=early, **arguments)
    ew.get("temperature", registry=early, **arguments)
    assert len(cds.requests) == 1 and [path.name for path in tmp_path.rglob("*.nc")] == ["2021-03.provisional.nc"]

    ew.get("temperature", registry=late, **arguments)
    assert len(cds.requests) == 2 and [path.name for path in tmp_path.rglob("*.nc")] == ["2021-03.nc"]


def test_an_unreachable_cds_makes_the_source_unavailable() -> None:
    """A connection the client has given up on becomes ``SourceUnavailableError`` (503 from the service)."""
    class Unreachable:  # pylint: disable=too-few-public-methods
        """A client whose download host cannot be resolved."""

        def retrieve(self, name: str, request: Dict[str, Any], target: str) -> None:
            """
            Fail as ``cdsapi`` does once its retries run out.

            Parameters
            ----------
            name : str
                The dataset.
            request : Dict[str, Any]
                The request body.
            target : str
                Where to write.

            Raises
            ------
            requests.ConnectionError
                Always.
            """
            raise requests.ConnectionError(f"Failed to resolve the download host for {name}")

    source = Era5Source(client_factory=Unreachable, now=lambda: NOW)
    request = WeatherRequest.create("temperature", (172.6, -43.5), "2021-03-05", "2021-03-06")

    with pytest.raises(SourceUnavailableError, match="cannot reach CDS"):
        source.fetch(request)


def test_only_known_variables_can_be_offered() -> None:
    """A variable ERA5 single levels does not hold is refused when the source is declared."""
    with pytest.raises(RequestError, match="relative_humidity"):
        Era5Source(variables=["temperature", "relative_humidity"])


def test_declared_in_a_sources_file(tmp_path: pathlib.Path) -> None:
    """``{"type": "era5"}`` declares the source, with its options."""
    path = tmp_path / "sources.json"
    path.write_text(json.dumps({"sources": [{"type": "era5", "id": "era5", "variables": ["temperature"],
                                             "latency_days": 7}]}), encoding="utf-8")

    source = load_sources_file(path).get("era5")

    assert isinstance(source, Era5Source) and source.describe().variables == ("temperature",)
