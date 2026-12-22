# -*- coding: utf-8 -*-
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
"""Tests for the NetCDF collection source, over the synthetic product in conftest.py."""
import pathlib

import numpy as np
import pandas as pd
import pytest

from eddie_weather.errors import RequestError
from eddie_weather.request import WeatherRequest
from eddie_weather.sources import NetcdfCollection
from tests.conftest import ATTRIBUTION, LATS, collection_over, expected_temperature, write_product

BOTH = ["precipitation", "temperature"]


def test_describe_reads_extent_and_period_from_the_files(collection: NetcdfCollection) -> None:
    """The extent runs to the outer cell edges, and the period across both monthly files."""
    info = collection.describe()

    assert info.bbox == (169.75, -46.25, 175.25, -40.75)
    assert (info.time_start, info.time_end) == (pd.Timestamp("2021-06-15"), pd.Timestamp("2021-08-10 23:00"))
    assert info.coverage_end == pd.Timestamp("2021-08-11")
    assert info.variables == ("precipitation", "temperature")


@pytest.mark.parametrize("where, start, end, covered", [
    ((172.5, -43.5), "2021-06-15", "2021-08-11", True),
    ((172.5, -43.5), "2021-06-14", "2021-07-01", False),
    ((172.5, -43.5), "2021-08-10", "2021-08-11 01:00", False),
    ((175.2, -40.8), "2021-07-01", "2021-07-02", True),
    ((176.0, -43.5), "2021-07-01", "2021-07-02", False),
    ((172.0, -44.0, 176.0, -43.0), "2021-07-01", "2021-07-02", False),
])
def test_covers_needs_the_whole_place_and_period(collection: NetcdfCollection, where: tuple, start: str, end: str,
                                                 covered: bool) -> None:
    """Partly inside, in space or time, is not covered."""
    assert collection.covers(WeatherRequest.create("precipitation", where, start, end)) == covered


def test_covers_needs_every_variable(collection: NetcdfCollection) -> None:
    """A variable the collection does not map is not covered."""
    assert not collection.covers(WeatherRequest.create("wind_speed", (172.5, -43.5), "2021-07-01", "2021-07-02"))


def test_points_get_their_nearest_cell_in_vocabulary_units(collection: NetcdfCollection) -> None:
    """Each point gets its own nearest cell, converted to mm and degrees Celsius, with provenance."""
    request = WeatherRequest.create(BOTH, [(171.1, -44.9), (174.4, -41.3)], "2021-07-01", "2021-07-01 03:00")

    data = collection.fetch(request).load()

    assert data.sizes == {"time": 3, "point": 2}
    assert list(data["lon"].values) == [171.0, 174.5] and list(data["lat"].values) == [-45.0, -41.5]
    assert list(data["requested_lon"].values) == [171.1, 174.4]
    np.testing.assert_allclose(data["precipitation"], 1.0, rtol=1e-6)
    np.testing.assert_allclose(data["temperature"].isel(time=0), [expected_temperature(171.0, -45.0),
                                                                  expected_temperature(174.5, -41.5)])
    assert data["precipitation"].attrs["units"] == "mm"
    assert data["temperature"].attrs["standard_name"] == "air_temperature"
    assert data.attrs["attribution"] == ATTRIBUTION and data.attrs["license"] == "CC-BY-4.0"


def test_the_period_is_half_open_across_files(collection: NetcdfCollection) -> None:
    """``[start, end)``: the end hour is left out, and a period crossing two monthly files is read whole."""
    request = WeatherRequest.create("precipitation", (172.5, -43.5), "2021-06-30 22:00", "2021-07-01 02:00")

    times = collection.fetch(request)["time"].values

    assert list(times) == list(pd.date_range("2021-06-30 22:00", periods=4, freq="1h").values)


def test_an_area_gets_every_cell_overlapping_it(collection: NetcdfCollection) -> None:
    """A box from 171.1 to 172.2 E overlaps the cells centred on 171, 171.5 and 172 (edges at 170.75 to 172.25)."""
    request = WeatherRequest.create("temperature", (171.1, -44.9, 172.2, -44.1), "2021-07-01", "2021-07-01 01:00")

    data = collection.fetch(request)

    assert list(data["lon"].values) == [171.0, 171.5, 172.0]
    assert list(data["lat"].values) == [-45.0, -44.5, -44.0]


def test_snap_widens_an_area_to_its_cells_and_selects_the_same_cells(collection: NetcdfCollection) -> None:
    """Two slightly different areas snap to the same box of whole cells, which selects exactly those cells."""
    first = WeatherRequest.create("temperature", (171.1, -44.9, 172.2, -44.1), "2021-07-01", "2021-07-01 01:00")
    second = WeatherRequest.create("temperature", (171.2, -44.8, 172.1, -44.2), "2021-07-01", "2021-07-01 01:00")

    snapped = collection.snap(first)

    assert snapped.where.bounds == (170.75, -45.25, 172.25, -43.75)
    assert snapped.where.equals(collection.snap(second).where)
    assert collection.fetch(snapped).sizes == collection.fetch(first).sizes


def test_a_point_off_the_grid_is_refused(collection: NetcdfCollection) -> None:
    """Fetch is only called for covered requests, but still refuses to answer with a far-away cell."""
    request = WeatherRequest.create("temperature", (178.0, -43.5), "2021-07-01", "2021-07-01 01:00")

    with pytest.raises(RequestError, match="off the grid"):
        collection.fetch(request)


def test_descending_latitudes(tmp_path: pathlib.Path) -> None:
    """Files with latitudes north to south, as many models write them, select the same cells."""
    collection = collection_over(write_product(tmp_path / "north_first", lats=LATS[::-1]))
    request = WeatherRequest.create("temperature", (171.1, -44.9, 172.2, -44.1), "2021-07-01", "2021-07-01 01:00")

    data = collection.fetch(request)

    assert sorted(data["lat"].values) == [-45.0, -44.5, -44.0]
    assert collection.describe().bbox == (169.75, -46.25, 175.25, -40.75)


def test_a_domain_across_the_antimeridian(tmp_path: pathlib.Path) -> None:
    """A source with longitudes past 180 answers a request at -179.5 with the cell at 180.5."""
    collection = collection_over(write_product(tmp_path / "east", lons=np.arange(178.0, 183.01, 0.5)))
    request = WeatherRequest.create("temperature", (-179.5, -43.5), "2021-07-01", "2021-07-01 01:00")

    assert collection.covers(request)
    data = collection.fetch(request)
    assert float(data["lon"][0]) == 180.5 and float(data["requested_lon"][0]) == -179.5


def test_files_that_do_not_exist(tmp_path: pathlib.Path) -> None:
    """A collection matching no files says so when first used."""
    with pytest.raises(RequestError, match="matches no files"):
        collection_over(tmp_path / "nothing").describe()


def test_unknown_vocabulary_names_are_refused(product_dir: pathlib.Path) -> None:
    """A collection cannot map a variable the vocabulary does not have."""
    with pytest.raises(RequestError, match="unknown variable"):
        NetcdfCollection("bad", str(product_dir / "*.nc"), {"rainfall": "pr"}, title="t", frequency="1h",
                         license="CC-BY-4.0", attribution="a")
