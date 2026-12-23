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
The eddie_antarctica replica (``examples/antarctica_era5.py``) against what eddie_antarctica computes itself.

The reference is built as eddie_antarctica builds it: CDS's raw files (time stamps as CDS gives them, ERA5 units),
latitude ascending and longitude wrapped to 0..360, reduced by the same ``era5_to_1deg``. Both read the fake CDS of
``test_era5``, so any difference comes from the path through eddie_weather.
"""
import datetime
import importlib.util
import pathlib
import types
from typing import Iterator, Optional, Sequence

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eddie_weather.sources import SourceRegistry
from eddie_weather.sources.era5 import ERA5_VARIABLES, GRID_LAT, GRID_LON
from tests.test_era5 import FakeCds, era5, era5_value

EXAMPLE = pathlib.Path(__file__).parents[1] / "examples" / "antarctica_era5.py"


@pytest.fixture(name="example")
def fixture_example() -> Iterator[types.ModuleType]:
    """
    Load the example as a module.

    Yields
    ------
    types.ModuleType
        ``examples/antarctica_era5.py``.
    """
    spec = importlib.util.spec_from_file_location("antarctica_era5", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module


@pytest.fixture(name="small")
def fixture_small(example: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """
    Shrink the example's area to 9 x 9 cells across the 0 meridian, and the model grid to match.

    Parameters
    ----------
    example : types.ModuleType
        The example.
    monkeypatch : pytest.MonkeyPatch
        Restores the example afterwards.

    Returns
    -------
    types.ModuleType
        The example, on a 2 x 2 model grid.
    """
    monkeypatch.setattr(example, "AREA", (-1.0, -90.0, 1.0, -88.0))
    monkeypatch.setattr(example, "MODEL_LAT", np.array([-90.0, -89.0]))
    monkeypatch.setattr(example, "MODEL_LON", np.array([0.0, 1.0]))
    return example


def eddie_antarctica_daily(example: types.ModuleType, first: datetime.date, last: datetime.date,
                           accumulation_shift: pd.Timedelta = pd.Timedelta(0),
                           names: Optional[Sequence[str]] = None) -> xr.Dataset:
    """
    Return what eddie_antarctica computes from CDS's own files for the days ``[first, last]``.

    Parameters
    ----------
    example : types.ModuleType
        The example, for its area, grid and ``era5_to_1deg``.
    first : datetime.date
        The first day.
    last : datetime.date
        The last day, included.
    accumulation_shift : pd.Timedelta
        Added to CDS's stamps of accumulated fields: one hour gives true 00:00 to 24:00 days.
    names : Optional[Sequence[str]]
        eddie_antarctica's variable names; None for all of them.

    Returns
    -------
    xr.Dataset
        Daily fields on the model grid.
    """
    min_lon, min_lat, max_lon, max_lat = example.AREA
    lat = GRID_LAT[(GRID_LAT >= min_lat) & (GRID_LAT <= max_lat)]
    lon = GRID_LON[(GRID_LON >= min_lon) & (GRID_LON <= max_lon)]
    stamps = pd.date_range(pd.Timestamp(first), pd.Timestamp(last) + pd.Timedelta(hours=23), freq="1h")
    raw = xr.Dataset(coords={"time": stamps.values, "lat": lat, "lon": lon})
    for name in names or example.ANTARCTICA_VARIABLES:
        short_name = ERA5_VARIABLES[example.ANTARCTICA_VARIABLES[name][0]].short_name
        shift = accumulation_shift if name in example.ERA5_SUM_VARS else pd.Timedelta(0)
        raw[name] = (("time", "lat", "lon"), era5_value(short_name, (stamps + shift).values, lat, lon))
    raw = raw.sortby("lat").assign_coords(lon=np.mod(raw["lon"], 360)).sortby("lon")
    return example.era5_to_1deg(raw)


def assert_same(actual: xr.Dataset, expected: xr.Dataset) -> None:
    """
    Check two daily datasets agree on times, grid and every variable.

    Parameters
    ----------
    actual : xr.Dataset
        From eddie_weather.
    expected : xr.Dataset
        As eddie_antarctica computes it.
    """
    assert sorted(actual.data_vars) == sorted(expected.data_vars)
    for coordinate in ("time", "lat", "lon"):
        np.testing.assert_array_equal(actual[coordinate].values, expected[coordinate].values)
    for name in expected.data_vars:
        np.testing.assert_allclose(actual[name].transpose("time", "lat", "lon").values, expected[name].values,
                                   rtol=1e-5, err_msg=name)


def test_matches_eddie_antarctica_across_a_month_end(small: types.ModuleType, tmp_path: pathlib.Path) -> None:
    """31 Jan to 1 Feb takes all of January, as eddie_antarctica does, and every variable agrees."""
    cds = FakeCds()
    registry = SourceRegistry([era5(cds)])

    daily = small.daily_era5(datetime.date(2021, 1, 31), datetime.date(2021, 2, 1), registry=registry,
                             cache_dir=tmp_path)

    assert_same(daily, eddie_antarctica_daily(small, datetime.date(2021, 1, 1), datetime.date(2021, 2, 1)))
    assert daily.sizes == {"time": 32, "lat": 2, "lon": 2}


def test_true_utc_days_sum_the_next_hour(small: types.ModuleType, tmp_path: pathlib.Path) -> None:
    """Without the legacy labels a day's precipitation runs 00:00 to 24:00: CDS's stamps 01:00 to 24:00."""
    registry = SourceRegistry([era5(FakeCds())])

    daily = small.daily_era5(datetime.date(2026, 12, 2), datetime.date(2026, 12, 3), legacy_accumulation=False,
                             registry=registry, cache_dir=tmp_path)

    expected = eddie_antarctica_daily(small, datetime.date(2026, 12, 2), datetime.date(2026, 12, 3),
                                      accumulation_shift=pd.Timedelta(hours=1))
    assert_same(daily, expected)
    legacy = eddie_antarctica_daily(small, datetime.date(2026, 12, 2), datetime.date(2026, 12, 3))
    assert not np.allclose(daily["total_precipitation"].values, legacy["total_precipitation"].values, rtol=1e-6)


def test_full_grid_of_the_sea_ice_model(example: types.ModuleType) -> None:
    """South of 40 S at 0.25 degrees becomes the model's 50 x 360 grid, wrapped across the antimeridian."""
    source = era5(FakeCds(), variables=["temperature"])
    source.cacheable = False  # a whole month of the full area is too much for a test
    day = datetime.date(2026, 12, 2)

    daily = example.era5_to_1deg(example.hourly("2m_temperature", day, day, registry=SourceRegistry([source])))

    expected = eddie_antarctica_daily(example, day, day, names=["2m_temperature"])
    assert daily.sizes == {"time": 1, "lat": 50, "lon": 360}
    assert_same(daily, expected)
