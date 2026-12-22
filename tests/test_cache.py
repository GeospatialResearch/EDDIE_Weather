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
"""Tests for the monthly cache of source extracts."""
import json
import pathlib
from typing import List

import pandas as pd
import pytest
import xarray as xr

from eddie_weather.cache import MonthlyCache, months
from eddie_weather.request import WeatherRequest
from eddie_weather.sources import NetcdfCollection


class CountingSource(NetcdfCollection):  # pylint: disable=too-many-ancestors
    """A collection that records the periods it is asked to fetch."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """
        Declare the collection.

        Parameters
        ----------
        *args : object
            As for ``NetcdfCollection``.
        **kwargs : object
            As for ``NetcdfCollection``.
        """
        super().__init__(*args, **kwargs)
        self.fetched: List[tuple] = []

    def fetch(self, request: WeatherRequest) -> xr.Dataset:
        """
        Record the period, then fetch.

        Parameters
        ----------
        request : WeatherRequest
            The request.

        Returns
        -------
        xr.Dataset
            The data.
        """
        self.fetched.append((request.start, request.end))
        return super().fetch(request)


@pytest.fixture(name="source")
def fixture_source(product_dir: pathlib.Path) -> CountingSource:
    """
    Return a counting collection over the synthetic product.

    Parameters
    ----------
    product_dir : pathlib.Path
        The product's files.

    Returns
    -------
    CountingSource
        The collection.
    """
    return CountingSource("synthetic", str(product_dir / "*.nc"), {"temperature": {"name": "tas"}},
                          title="Synthetic", frequency="1h", license="CC-BY-4.0", attribution="a", cache=True)


def request_for(start: str, end: str, where: tuple = (171.1, -44.9, 172.2, -44.1)) -> WeatherRequest:
    """
    Build a temperature request for an area.

    Parameters
    ----------
    start : str
        The first time included.
    end : str
        The first time excluded.
    where : tuple
        The area.

    Returns
    -------
    WeatherRequest
        The request.
    """
    return WeatherRequest.create("temperature", where, start, end)


def test_months_touched_by_a_period() -> None:
    """Half-open: a period ending at midnight on the 1st does not touch that month."""
    assert months(pd.Timestamp("2021-06-20"), pd.Timestamp("2021-08-01")) == [
        pd.Timestamp("2021-06-01"), pd.Timestamp("2021-07-01")]
    assert months(pd.Timestamp("2021-07-03"), pd.Timestamp("2021-07-04")) == [pd.Timestamp("2021-07-01")]


def test_a_complete_month_is_fetched_once_and_then_read(source: CountingSource, tmp_path: pathlib.Path) -> None:
    """The second request for July, for other days, reads the stored month instead of the source."""
    cache = MonthlyCache(tmp_path)

    first = cache.fetch(source, request_for("2021-07-03", "2021-07-04"))
    second = cache.fetch(source, request_for("2021-07-20", "2021-07-20 06:00"))

    assert source.fetched == [(pd.Timestamp("2021-07-01"), pd.Timestamp("2021-08-01"))]
    assert first.sizes["time"] == 24 and second.sizes["time"] == 6
    assert len(list(tmp_path.rglob("2021-07.nc"))) == 1


def test_a_nearby_area_shares_the_cache(source: CountingSource, tmp_path: pathlib.Path) -> None:
    """An area that snaps to the same cells is read from the same stored month."""
    cache = MonthlyCache(tmp_path)

    cache.fetch(source, request_for("2021-07-03", "2021-07-04"))
    cache.fetch(source, request_for("2021-07-03", "2021-07-04", where=(171.2, -44.8, 172.1, -44.2)))

    assert len(source.fetched) == 1


def test_partial_months_are_not_stored(source: CountingSource, tmp_path: pathlib.Path) -> None:
    """The source starts 15 June and ends 10 August: those months are fetched each time, July is stored."""
    cache = MonthlyCache(tmp_path)
    request = request_for("2021-06-20", "2021-08-05")

    data = cache.fetch(source, request)
    cache.fetch(source, request)

    assert data["time"].values[0] == pd.Timestamp("2021-06-20") and data.sizes["time"] == (11 + 31 + 4) * 24
    assert [path.name for path in tmp_path.rglob("*.nc")] == ["2021-07.nc"]
    assert source.fetched.count((pd.Timestamp("2021-06-15"), pd.Timestamp("2021-07-01"))) == 2
    assert source.fetched.count((pd.Timestamp("2021-07-01"), pd.Timestamp("2021-08-01"))) == 1


def test_the_cache_keeps_a_manifest_and_provenance(source: CountingSource, tmp_path: pathlib.Path) -> None:
    """Each cached request's directory says what it holds, and cached data keeps its attribution."""
    cache = MonthlyCache(tmp_path)
    request = request_for("2021-07-03", "2021-07-04")

    cache.fetch(source, request)
    again = cache.fetch(source, request)

    manifest = json.loads((cache.directory(source.describe(), source.snap(request)) / "manifest.json").read_text())
    assert manifest["source"]["id"] == "synthetic" and manifest["request"]["variables"] == ["temperature"]
    assert again.attrs["attribution"] == "a" and again["temperature"].attrs["units"] == "degC"


def test_points_are_cached_too(source: CountingSource, tmp_path: pathlib.Path) -> None:
    """Point requests keep their asked-for locations through the cache."""
    cache = MonthlyCache(tmp_path)
    request = WeatherRequest.create("temperature", [(171.1, -44.9)], "2021-07-03", "2021-07-04")

    cache.fetch(source, request)
    data = cache.fetch(source, request)

    assert float(data["requested_lon"][0]) == 171.1 and len(source.fetched) == 1
