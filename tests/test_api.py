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
"""Tests for the Python interface twins call."""
import pathlib
from typing import Callable

import numpy as np
import pandas as pd
import pytest

import eddie_weather as ew
from eddie_weather.errors import RequestError
from eddie_weather.sources import NetcdfCollection, SourceRegistry
from tests.conftest import expected_temperature


@pytest.fixture(name="registry")
def fixture_registry(collection: NetcdfCollection) -> SourceRegistry:
    """
    Return a registry holding the synthetic collection.

    Parameters
    ----------
    collection : NetcdfCollection
        The collection.

    Returns
    -------
    SourceRegistry
        The registry.
    """
    return SourceRegistry([collection])


def test_get_points(registry: SourceRegistry) -> None:
    """The documented call returns the nearest cell's values."""
    data = ew.get(["precipitation", "temperature"], (171.1, -44.9), "2021-07-01", "2021-07-02", registry=registry)

    assert data.sizes == {"time": 24, "point": 1}
    np.testing.assert_allclose(data["temperature"], expected_temperature(171.0, -45.0))


def test_daily_aggregation_sums_amounts_and_averages_states(registry: SourceRegistry) -> None:
    """Precipitation of 1 mm an hour is 24 mm a day; temperature stays the hourly mean."""
    data = ew.get(["precipitation", "temperature"], (171.1, -44.9, 172.2, -44.1), "2021-07-01", "2021-07-03",
                  frequency="1D", registry=registry)

    assert list(data["time"].values) == list(pd.date_range("2021-07-01", periods=2, freq="1D").values)
    np.testing.assert_allclose(data["precipitation"], 24.0, rtol=1e-5)
    np.testing.assert_allclose(data["temperature"].sel(lon=171.0, lat=-45.0), expected_temperature(171.0, -45.0))
    assert data.attrs["aggregation"] == "1h to 1D" and data.attrs["attribution"]


def test_finer_than_the_source_is_refused(registry: SourceRegistry) -> None:
    """Hourly data cannot be made into 10-minute data."""
    with pytest.raises(RequestError, match="finer"):
        ew.get("precipitation", (171.1, -44.9), "2021-07-01", "2021-07-02", frequency="10min", registry=registry)


def test_a_direction_cannot_be_averaged(make_collection: Callable[..., NetcdfCollection]) -> None:
    """Wind direction has no meaningful arithmetic mean, so it is only served at the source's time step."""
    registry = SourceRegistry([make_collection(variables={"wind_direction": "tas"})])

    with pytest.raises(RequestError, match="wind_direction cannot be aggregated"):
        ew.get("wind_direction", (171.1, -44.9), "2021-07-01", "2021-07-02", frequency="1D", registry=registry)


def test_cacheable_sources_read_through_the_cache(make_collection: Callable[..., NetcdfCollection],
                                                  tmp_path: pathlib.Path) -> None:
    """A cacheable source's months land in the cache directory given."""
    registry = SourceRegistry([make_collection(cache=True)])

    ew.get("temperature", (171.1, -44.9), "2021-07-01", "2021-07-02", registry=registry, cache_dir=tmp_path)

    assert [path.name for path in tmp_path.rglob("*.nc")] == ["2021-07.nc"]
