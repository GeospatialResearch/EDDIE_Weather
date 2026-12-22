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
Collection of utils that are used for system and environment configuration.

Imported only where the settings are needed (not on importing the package), because the core's ``EnvVariable`` reads
every variable as it is imported.
"""

import pathlib
from typing import Optional

from eddie.config import EnvVariable as EnvVarBase


class EnvVariable(EnvVarBase):  # pylint: disable=too-few-public-methods
    """Encapsulates all environment variable fetching, ensuring proper defaults and types."""

    # Where downloaded and cached weather data is stored.
    WEATHER_DATA_DIR = pathlib.Path(EnvVarBase._get_env_variable("WEATHER_DATA_DIR"))

    # The JSON file declaring this instance's sources and their order of preference (see eddie_weather.sources).
    _SOURCES_FILE = EnvVarBase._get_env_variable("WEATHER_SOURCES_FILE", allow_empty=True)
    WEATHER_SOURCES_FILE: Optional[pathlib.Path] = pathlib.Path(_SOURCES_FILE) if _SOURCES_FILE else None

    # The most values (cells x times x variables) GET /weather/data returns; larger requests go to POST
    # /weather/requests, which runs them in the Celery worker.
    WEATHER_MAX_SYNC_VALUES = int(EnvVarBase._get_env_variable("WEATHER_MAX_SYNC_VALUES", default="5000000"))
