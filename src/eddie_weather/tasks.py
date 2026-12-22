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
Celery tasks: weather requests too large or slow to answer while an HTTP caller waits.

The core imports this module so the tasks register with its Celery app. Twins in the same instance can chain them
with their own tasks.
"""
import logging
from typing import Any, Dict

from eddie.tasks import OnFailureStateTask, app
from eddie_weather import api, output, sources
from eddie_weather.config import EnvVariable
from eddie_weather.request import WeatherRequest

log = logging.getLogger(__name__)


@app.task(base=OnFailureStateTask, bind=True)
def fetch_to_file(self: OnFailureStateTask, request: Dict[str, Any]) -> str:
    """
    Answer a request for a caller outside this instance, and write the data as a NetCDF file.

    Parameters
    ----------
    self : OnFailureStateTask
        The running task, for its id.
    request : Dict[str, Any]
        The request, as ``WeatherRequest.to_dict`` gives it: Celery passes JSON.

    Returns
    -------
    str
        The written file, ``WEATHER_DATA_DIR/requests/<task id>.nc``.
    """
    weather_request = WeatherRequest.from_dict(request)
    output.choose_for_service(weather_request, sources.default_registry())
    data = api.fetch(weather_request)
    path = output.write_netcdf(data, EnvVariable.WEATHER_DATA_DIR / "requests" / f"{self.request.id}.nc")
    log.info("Weather request %s written to %s", self.request.id, path)
    return path.as_posix()
