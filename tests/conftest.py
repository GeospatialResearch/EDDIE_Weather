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
"""
Shared fixtures: a small synthetic gridded product, written as NetCDF files, and a collection over it.

The grid is 0.5° cells centred on 170° to 175° E and 46° to 41° S, hourly from 2021-06-15 to 2021-08-10, split into
one file per month as model output usually is. Values are chosen so every cell and hour can be checked:

* ``pr`` is 1 mm per hour everywhere, as a flux in kg m-2 s-1;
* ``tas`` is ``10 * (lon - 170) + (lat + 46)`` degrees Celsius, in kelvin, so each cell has its own value.
"""
import pathlib
from typing import Callable

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eddie_weather.sources import NetcdfCollection

LONS = np.arange(170.0, 175.01, 0.5)
LATS = np.arange(-46.0, -40.99, 0.5)
TIMES = pd.date_range("2021-06-15", "2021-08-10 23:00", freq="1h")
ATTRIBUTION = "Synthetic test data."


def expected_temperature(lon: float, lat: float) -> float:
    """
    Return the synthetic temperature of the cell centred at (lon, lat), in degrees Celsius.

    Parameters
    ----------
    lon : float
        The cell centre's longitude.
    lat : float
        The cell centre's latitude.

    Returns
    -------
    float
        The temperature.
    """
    return 10 * (lon - 170) + (lat + 46)


def write_product(directory: pathlib.Path, lons: np.ndarray = LONS, lats: np.ndarray = LATS) -> pathlib.Path:
    """
    Write the synthetic product as monthly NetCDF files.

    Parameters
    ----------
    directory : pathlib.Path
        Where the files go.
    lons : np.ndarray
        Longitudes of the cell centres.
    lats : np.ndarray
        Latitudes of the cell centres, in the order to write them.

    Returns
    -------
    pathlib.Path
        The directory.
    """
    directory.mkdir(parents=True, exist_ok=True)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    temperature = expected_temperature(lon_grid, lat_grid) + 273.15
    product = xr.Dataset(
        {"pr": (("time", "lat", "lon"), np.full((TIMES.size, lats.size, lons.size), 1 / 3600, dtype="float32")),
         "tas": (("time", "lat", "lon"), np.broadcast_to(temperature, (TIMES.size, *temperature.shape)))},
        coords={"time": TIMES, "lat": lats, "lon": lons})
    for month, monthly in product.groupby("time.month"):
        monthly.to_netcdf(directory / f"product_2021-{month:02d}.nc")
    return directory


def collection_over(directory: pathlib.Path, source_id: str = "synthetic", **kwargs: object) -> NetcdfCollection:
    """
    Declare a collection over the synthetic product's files.

    Parameters
    ----------
    directory : pathlib.Path
        Where ``write_product`` wrote them.
    source_id : str
        The collection's id.
    **kwargs : object
        Overrides of the collection's other arguments.

    Returns
    -------
    NetcdfCollection
        The collection.
    """
    arguments = {"title": "Synthetic product", "frequency": "1h", "license": "CC-BY-4.0", "attribution": ATTRIBUTION,
                 "variables": {"precipitation": {"name": "pr", "scale": 3600},
                               "temperature": {"name": "tas", "offset": -273.15}}}
    arguments.update(kwargs)
    return NetcdfCollection(source_id, str(directory / "*.nc"), **arguments)


@pytest.fixture(name="product_dir", scope="session")
def fixture_product_dir(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """
    Write the synthetic product once per test session.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Makes the directory.

    Returns
    -------
    pathlib.Path
        The directory of monthly files.
    """
    return write_product(tmp_path_factory.mktemp("product"))


@pytest.fixture(name="collection")
def fixture_collection(product_dir: pathlib.Path) -> NetcdfCollection:
    """
    Return a collection over the synthetic product.

    Parameters
    ----------
    product_dir : pathlib.Path
        The product's files.

    Returns
    -------
    NetcdfCollection
        The collection, not cached.
    """
    return collection_over(product_dir)


@pytest.fixture(name="make_collection")
def fixture_make_collection(product_dir: pathlib.Path) -> Callable[..., NetcdfCollection]:
    """
    Return a function declaring collections over the synthetic product, with overrides.

    Parameters
    ----------
    product_dir : pathlib.Path
        The product's files.

    Returns
    -------
    Callable[..., NetcdfCollection]
        ``collection_over`` bound to the product.
    """
    return lambda source_id="synthetic", **kwargs: collection_over(product_dir, source_id, **kwargs)
