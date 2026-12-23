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
A replica of eddie_antarctica's ERA5 input step, with the data coming from eddie_weather.

eddie_antarctica's ``era5.sic_data_from_era5.daily_era5(start, end, raw_dir)`` downloads hourly 0.25-degree ERA5 south
of 40 S from the Copernicus CDS, one request per month, and reduces it to daily fields on the sea ice model's 1-degree
grid. This module gives the same result from ``eddie_weather.get(..., source="era5")``, so the two can be compared
before eddie_antarctica switches. eddie_antarctica itself is not changed.

The download moves to eddie_weather; the reduction to the model's grid (``era5_to_1deg``) belongs to the model and
stays in the plugin. It is copied here unchanged from eddie_antarctica (``src/eddie_antarctica/era5/
sic_data_from_era5.py``) so the comparison runs without that plugin installed.

One difference needs a decision by the eddie_antarctica team. eddie_antarctica sums precipitation over each UTC day
by CDS's time stamps, which mark the END of each hour, so its "day" runs from 23:00 the day before to 23:00.
eddie_weather labels each hour by its start. ``legacy_accumulation=True`` (the default here) reproduces
eddie_antarctica exactly; ``False`` gives true 00:00 to 24:00 UTC days.

Usage, with CDS credentials in ``CDSAPI_URL`` / ``CDSAPI_KEY`` and an ERA5 source registered::

    python examples/antarctica_era5.py 2026-11-01 2026-12-10 era5_daily.nc
"""
import calendar
import datetime
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr

import eddie_weather as ew
from eddie_weather.sources import SourceRegistry

#: The sea ice model's 1-degree grid (eddie_antarctica.era5.MODEL_LAT and MODEL_LON).
MODEL_LAT = np.arange(-90, -40, dtype="float64")
MODEL_LON = np.arange(0, 360, dtype="float64")
#: eddie_antarctica's names -> (eddie_weather's name, scale and offset back to ERA5's own units).
ANTARCTICA_VARIABLES: Dict[str, Tuple[str, float, float]] = {
    "10m_u_component_of_wind": ("eastward_wind", 1.0, 0.0),
    "10m_v_component_of_wind": ("northward_wind", 1.0, 0.0),
    "2m_temperature": ("temperature", 1.0, 273.15),  # degC -> K
    "mean_sea_level_pressure": ("sea_level_pressure", 100.0, 0.0),  # hPa -> Pa
    "total_precipitation": ("precipitation", 0.001, 0.0),  # mm -> m
    "sea_surface_temperature": ("sea_surface_temperature", 1.0, 273.15),  # degC -> K
    "land_sea_mask": ("land_area_fraction", 1.0, 0.0),
}
ERA5_SUM_VARS = ["total_precipitation"]
COARSEN_FACTOR = 4
#: eddie_antarctica's CDS area, [-40, -180, -90, 180], as (min_lon, min_lat, max_lon, max_lat).
AREA = (-180.0, -90.0, 180.0, -40.0)


def era5_to_1deg(ds: xr.Dataset) -> xr.Dataset:
    """
    Reduce hourly 0.25-degree ERA5 to daily fields on the model's 1-degree grid. Copied from eddie_antarctica.

    Parameters
    ----------
    ds : xr.Dataset
        Hourly fields, latitude ascending, longitude 0..360, ERA5 units.

    Returns
    -------
    xr.Dataset
        Daily fields on ``(time, lat, lon)``, times at midnight.
    """
    ds = ds.sel(lat=slice(-90, -40.25))
    sum_vars = [v for v in ERA5_SUM_VARS if v in ds.data_vars]
    mean_vars = [v for v in ds.data_vars if v not in sum_vars]
    parts = []
    if mean_vars:
        parts.append(ds[mean_vars].resample(time="1D").mean())
    if sum_vars:
        parts.append(ds[sum_vars].resample(time="1D").sum())
    ds = xr.merge(parts).coarsen(lat=COARSEN_FACTOR, lon=COARSEN_FACTOR, boundary="trim").mean()
    ds = ds.isel(lat=slice(0, MODEL_LAT.size), lon=slice(0, MODEL_LON.size))
    return ds.assign_coords(lat=MODEL_LAT, lon=MODEL_LON, time=ds["time"].dt.floor("1D"))


def hourly(name: str, first: datetime.date, last: datetime.date, *, legacy_accumulation: bool = True,
           registry: Optional[SourceRegistry] = None, cache_dir: Optional[str] = None) -> xr.Dataset:
    """
    Return one variable's hourly ERA5 for the days ``[first, last]``, as eddie_antarctica's ``load_era5_raw`` does.

    Parameters
    ----------
    name : str
        eddie_antarctica's name for the variable, e.g. ``2m_temperature``.
    first : datetime.date
        The first day.
    last : datetime.date
        The last day, included.
    legacy_accumulation : bool
        Label accumulated fields by the end of their hour, as CDS and eddie_antarctica do.
    registry : Optional[SourceRegistry]
        The sources; None uses the instance's.
    cache_dir : Optional[str]
        eddie_weather's cache; None uses the instance's.

    Returns
    -------
    xr.Dataset
        The variable in ERA5's units, latitude ascending, longitude 0..360.
    """
    vocabulary_name, scale, offset = ANTARCTICA_VARIABLES[name]
    start, end = pd.Timestamp(first), pd.Timestamp(last) + pd.Timedelta(days=1)
    shift = pd.Timedelta(hours=1 if legacy_accumulation and name in ERA5_SUM_VARS else 0)
    data = ew.get(vocabulary_name, where=AREA, start=start - shift, end=end - shift, source="era5",
                  registry=registry, cache_dir=cache_dir)
    values = data[vocabulary_name] * scale + offset if (scale, offset) != (1.0, 0.0) else data[vocabulary_name]
    values = values.assign_coords(time=values["time"] + shift, lon=np.mod(values["lon"], 360))
    return values.to_dataset(name=name).sortby("lat").sortby("lon")


def daily_era5(start: datetime.date, end: datetime.date, *, legacy_accumulation: bool = True,
               registry: Optional[SourceRegistry] = None, cache_dir: Optional[str] = None) -> xr.Dataset:
    """
    Return eddie_antarctica's daily ERA5 inputs for ``[start, end]``, from eddie_weather.

    Like the original, a month that ended by ``end`` is taken whole, so the result can start before ``start``.

    Parameters
    ----------
    start : datetime.date
        First day, inclusive.
    end : datetime.date
        Last day, inclusive.
    legacy_accumulation : bool
        Sum precipitation over CDS's days (23:00 to 23:00 UTC), as eddie_antarctica does.
    registry : Optional[SourceRegistry]
        The sources; None uses the instance's.
    cache_dir : Optional[str]
        eddie_weather's cache; None uses the instance's.

    Returns
    -------
    xr.Dataset
        Daily fields on the model grid, one variable per ``ANTARCTICA_VARIABLES``.
    """
    daily: List[xr.Dataset] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        month_end = datetime.date(year, month, calendar.monthrange(year, month)[1])
        first = datetime.date(year, month, 1) if month_end <= end else max(start, datetime.date(year, month, 1))
        last = min(month_end, end)
        for name in ANTARCTICA_VARIABLES:
            # One variable-month at a time, as eddie_antarctica does, to bound memory.
            daily.append(era5_to_1deg(hourly(name, first, last, legacy_accumulation=legacy_accumulation,
                                             registry=registry, cache_dir=cache_dir)).load())
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return xr.combine_by_coords(daily, combine_attrs="drop_conflicts")


if __name__ == "__main__":
    daily_era5(datetime.date.fromisoformat(sys.argv[1]), datetime.date.fromisoformat(sys.argv[2])) \
        .to_netcdf(sys.argv[3])
