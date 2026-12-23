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
Endpoints this plugin adds to the core Flask app: the weather service for callers outside this instance.

The core app owns ``/``, ``/health-check``, ``/terria-catalog.json`` and ``/wps``.

Every route answers errors as JSON ``{"error": "..."}``: 400 for a malformed request, 404 for an unknown source or
request id, 403 for data whose licence does not allow serving it onward, 413 for a request too large to answer
directly (send it to ``POST /weather/requests``), 422 when no source covers the request, and 503 (with
``Retry-After`` when known) when a source's upstream service fails or is over its quota.
"""
from http.client import (ACCEPTED, BAD_REQUEST, FORBIDDEN, NOT_FOUND, OK, REQUEST_ENTITY_TOO_LARGE,
                         SERVICE_UNAVAILABLE, UNPROCESSABLE_ENTITY)
import pathlib
import tempfile
from types import ModuleType
from typing import Any, Dict, Tuple

from flask import Blueprint, Response, jsonify, request, send_file, url_for
import xarray as xr

import eddie_weather
from eddie_weather import api, output, sources
from eddie_weather.errors import (NoSourceError, RequestError, SourceUnavailableError, UnknownSourceError,
                                  WeatherDataError)
from eddie_weather.request import WeatherRequest

blueprint = Blueprint('eddie_weather', __name__)

#: The HTTP status for each kind of error.
ERROR_STATUS: Tuple[Tuple[type, int], ...] = (
    (RequestError, BAD_REQUEST),
    (UnknownSourceError, NOT_FOUND),
    (output.RedistributionError, FORBIDDEN),
    (NoSourceError, UNPROCESSABLE_ENTITY),
    (SourceUnavailableError, SERVICE_UNAVAILABLE),
)


@blueprint.errorhandler(WeatherDataError)
def weather_error(error: WeatherDataError) -> Tuple[Response, int]:
    """
    Answer a weather error as JSON, with the status for its kind.

    Parameters
    ----------
    error : WeatherDataError
        The error.

    Returns
    -------
    Tuple[Response, int]
        ``{"error": message}`` and its status.
    """
    status = next((code for kind, code in ERROR_STATUS if isinstance(error, kind)), BAD_REQUEST)
    response = jsonify(error=str(error))
    if isinstance(error, SourceUnavailableError) and error.retry_after:
        response.headers["Retry-After"] = str(int(error.retry_after + 0.5))
    return response, status


@blueprint.route('/weather/status')
def weather_status() -> Response:
    """
    Report that the weather plugin is loaded, and its version.
    Supported methods: GET

    Returns
    -------
    Response
        The HTTP Response. Expect OK carrying ``{"plugin": "eddie_weather", "version": "<version>"}``.
    """
    return jsonify(plugin=eddie_weather.__name__, version=eddie_weather.__version__)


@blueprint.route('/weather/sources')
def weather_sources() -> Response:
    """
    List the sources this instance answers from, in order of preference.
    Supported methods: GET

    Returns
    -------
    Response
        OK carrying ``{"sources": [description, ...]}``: each source's variables, extent, period and licence.
    """
    return jsonify(sources=[source.describe().to_dict() for source in sources.default_registry()])


@blueprint.route('/weather/sources/<source_id>')
def weather_source(source_id: str) -> Response:
    """
    Describe one source.
    Supported methods: GET

    Parameters
    ----------
    source_id : str
        The source's id.

    Returns
    -------
    Response
        OK carrying the source's description, or NOT_FOUND.
    """
    return jsonify(sources.default_registry().get(source_id).describe().to_dict())


@blueprint.route('/weather/data')
def weather_data() -> Response:
    """
    Return weather data directly: CSV for points, NetCDF for an area.

    Query parameters: ``variables`` (comma-separated); the place as ``lon`` and ``lat``, ``points``
    (``lon,lat;lon,lat``), ``bbox`` (``min_lon,min_lat,max_lon,max_lat``) or ``where`` (WKT); ``start`` and ``end``
    (the period ``[start, end)``, UTC); and optionally ``frequency``, ``source`` and ``format`` (``csv`` or
    ``netcdf``). Requests larger than ``WEATHER_MAX_SYNC_VALUES`` values are refused with 413: send those to
    ``POST /weather/requests``.
    Supported methods: GET

    Returns
    -------
    Response
        OK carrying the data, with ``X-Weather-Source``, ``X-Weather-License`` and ``X-Weather-Attribution`` headers.

    Raises
    ------
    RequestError
        If ``format`` is not ``netcdf``, or ``csv`` for points. Answered as BAD_REQUEST.
    """
    weather_request = WeatherRequest.from_params(request.args)
    data_format = request.args.get("format") or ("csv" if weather_request.is_points else "netcdf")
    if data_format not in ("csv", "netcdf") or (data_format == "csv" and not weather_request.is_points):
        raise RequestError("format must be 'netcdf', or 'csv' for points")
    output.choose_for_service(weather_request, sources.default_registry())
    data = api.fetch(weather_request)
    limit = _max_sync_values()
    if output.size(data) > limit:
        return jsonify(error=f"The request holds {output.size(data)} values, more than the {limit} answered "
                             "directly: send it to POST /weather/requests"), REQUEST_ENTITY_TOO_LARGE
    headers = output.provenance_headers(data)
    if data_format == "csv":
        return Response(output.to_csv(data.load()), OK, mimetype="text/csv", headers=headers)
    return _send_netcdf(data, "weather.nc", headers)


@blueprint.route('/weather/requests', methods=["POST"])
def submit_request() -> Tuple[Response, int]:
    """
    Accept a request of any size, to be answered in the background as a NetCDF file.

    The JSON body takes the same keys as ``GET /weather/data``'s query; ``variables`` may also be a list.
    Supported methods: POST

    Returns
    -------
    Tuple[Response, int]
        ACCEPTED carrying ``{"id", "status_url"}``.
    """
    body: Dict[str, Any] = request.get_json(silent=True) or {}
    if isinstance(body.get("variables"), list):
        body["variables"] = ",".join(body["variables"])
    weather_request = WeatherRequest.from_params(body)
    output.choose_for_service(weather_request, sources.default_registry())
    task = _tasks().fetch_to_file.delay(weather_request.to_dict())
    return jsonify(id=task.id, status_url=url_for(".request_status", request_id=task.id)), ACCEPTED


@blueprint.route('/weather/requests/<request_id>')
def request_status(request_id: str) -> Response:
    """
    Report a background request's progress.
    Supported methods: GET

    Parameters
    ----------
    request_id : str
        The id ``POST /weather/requests`` gave.

    Returns
    -------
    Response
        OK carrying ``{"id", "status"}``, plus ``result_url`` once it has succeeded or ``error`` if it failed.
        ``status`` is Celery's: PENDING (also for an unknown id), STARTED, SUCCESS or FAILURE.
    """
    result = _tasks().fetch_to_file.AsyncResult(request_id)
    body: Dict[str, Any] = {"id": request_id, "status": result.state}
    if result.state == "SUCCESS":
        body["result_url"] = url_for(".request_result", request_id=request_id)
    elif result.state == "FAILURE":
        body["error"] = str(result.result)
    return jsonify(body)


@blueprint.route('/weather/requests/<request_id>/result')
def request_result(request_id: str) -> Response:
    """
    Return a finished background request's NetCDF file.
    Supported methods: GET

    Parameters
    ----------
    request_id : str
        The id ``POST /weather/requests`` gave.

    Returns
    -------
    Response
        OK carrying the file, or NOT_FOUND if the request has not succeeded.
    """
    result = _tasks().fetch_to_file.AsyncResult(request_id)
    if result.state != "SUCCESS":
        return jsonify(error=f"Request {request_id} has no result: its status is {result.state}"), NOT_FOUND
    return send_file(pathlib.Path(result.result), mimetype="application/x-netcdf", as_attachment=True,
                     download_name=f"weather_{request_id}.nc")


def _send_netcdf(data: xr.Dataset, name: str, headers: Dict[str, str]) -> Response:
    """
    Send data as a NetCDF attachment, through a temporary file deleted once sent.

    Parameters
    ----------
    data : xr.Dataset
        The data.
    name : str
        The download's file name.
    headers : Dict[str, str]
        Extra response headers.

    Returns
    -------
    Response
        The file response.
    """
    directory = pathlib.Path(tempfile.mkdtemp(prefix="eddie_weather_"))
    path = output.write_netcdf(data, directory / name)
    payload = path.read_bytes()
    path.unlink()
    directory.rmdir()
    response = Response(payload, OK, mimetype="application/x-netcdf", headers=headers)
    response.headers["Content-Disposition"] = f"attachment; filename={name}"
    return response


def _max_sync_values() -> int:
    """
    Return the most values ``GET /weather/data`` answers directly.

    Returns
    -------
    int
        ``WEATHER_MAX_SYNC_VALUES``.
    """
    from eddie_weather.config import EnvVariable  # pylint: disable=import-outside-toplevel  # reads env on import
    return EnvVariable.WEATHER_MAX_SYNC_VALUES


def _tasks() -> ModuleType:
    """
    Return the tasks module, imported when first needed: it binds to the core's Celery app.

    Returns
    -------
    ModuleType
        ``eddie_weather.tasks``.
    """
    from eddie_weather import tasks  # pylint: disable=import-outside-toplevel  # binds to the core's Celery app
    return tasks
