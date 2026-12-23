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
The variable vocabulary every source answers in.

A request names variables from this table, and every source returns them under these names, in these units, with
these CF ``standard_name`` attributes. Each source converts from its own names and units.
"""
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class Variable:
    """
    One variable of the vocabulary.

    Attributes
    ----------
    name : str
        The name used in requests and in returned datasets, e.g. ``precipitation``.
    standard_name : str
        The CF standard name.
    units : str
        The units returned, as a CF / UDUNITS string.
    aggregation : Optional[str]
        How values combine to a coarser time step: ``sum`` for amounts over the step, ``mean`` for states.
        None where neither is right (e.g. a direction), so the variable cannot be resampled.
    long_name : str
        A human-readable description.
    """

    name: str
    standard_name: str
    units: str
    aggregation: Optional[str]
    long_name: str

    def attrs(self) -> Dict[str, str]:
        """
        Return the variable's attributes for a returned ``xarray.DataArray``.

        Returns
        -------
        Dict[str, str]
            ``standard_name``, ``units`` and ``long_name``.
        """
        return {"standard_name": self.standard_name, "units": self.units, "long_name": self.long_name}


VARIABLES: Dict[str, Variable] = {variable.name: variable for variable in [
    Variable("precipitation", "lwe_thickness_of_precipitation_amount", "mm", "sum",
             "Precipitation over the time step"),
    Variable("temperature", "air_temperature", "degC", "mean", "Near-surface air temperature"),
    Variable("relative_humidity", "relative_humidity", "%", "mean", "Near-surface relative humidity"),
    Variable("specific_humidity", "specific_humidity", "kg kg-1", "mean", "Near-surface specific humidity"),
    Variable("wind_speed", "wind_speed", "m s-1", "mean", "Near-surface wind speed"),
    Variable("wind_direction", "wind_from_direction", "degree", None,
             "Near-surface wind direction, the direction the wind blows from"),
    Variable("eastward_wind", "eastward_wind", "m s-1", "mean", "Near-surface (10 m) eastward wind component"),
    Variable("northward_wind", "northward_wind", "m s-1", "mean", "Near-surface (10 m) northward wind component"),
    Variable("surface_pressure", "surface_air_pressure", "hPa", "mean", "Air pressure at the surface"),
    Variable("sea_level_pressure", "air_pressure_at_mean_sea_level", "hPa", "mean", "Air pressure at mean sea level"),
    Variable("shortwave_radiation", "surface_downwelling_shortwave_flux_in_air", "W m-2", "mean",
             "Incoming shortwave radiation at the surface"),
    Variable("longwave_radiation", "surface_downwelling_longwave_flux_in_air", "W m-2", "mean",
             "Incoming longwave radiation at the surface"),
    Variable("evapotranspiration", "water_evapotranspiration_amount", "kg m-2", "sum",
             "Actual evapotranspiration over the time step (1 kg m-2 is 1 mm of water)"),
    Variable("potential_evapotranspiration", "water_potential_evapotranspiration_amount", "kg m-2", "sum",
             "Potential evapotranspiration over the time step (1 kg m-2 is 1 mm of water)"),
    Variable("sea_surface_temperature", "sea_surface_temperature", "degC", "mean", "Sea surface temperature"),
    Variable("land_area_fraction", "land_area_fraction", "1", "mean",
             "Fraction of the grid cell that is land (a land-sea mask)"),
]}
