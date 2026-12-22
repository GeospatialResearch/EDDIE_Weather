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
"""Tests for the service's endpoints, on a bare Flask app: no core, Celery or database."""
from http.client import (ACCEPTED, BAD_REQUEST, FORBIDDEN, NOT_FOUND, OK, REQUEST_ENTITY_TOO_LARGE,
                         UNPROCESSABLE_ENTITY)
import io
import pathlib
import types
from typing import Callable, Dict, List

import flask
from flask.testing import FlaskClient
import pandas as pd
import pytest
import xarray as xr

import eddie_weather
from eddie_weather import blueprint as weather_blueprint, sources
from eddie_weather.sources import NetcdfCollection, SourceRegistry

POINT = {"variables": "precipitation,temperature", "lon": "171.1", "lat": "-44.9", "start": "2021-07-01",
         "end": "2021-07-01 03:00"}
AREA = {"variables": "temperature", "bbox": "171.1,-44.9,172.2,-44.1", "start": "2021-07-01", "end": "2021-07-02"}


@pytest.fixture(name="client")
def fixture_client(collection: NetcdfCollection, make_collection: Callable[..., NetcdfCollection],
                   monkeypatch: pytest.MonkeyPatch) -> FlaskClient:
    """
    Return a test client of a Flask app with only this blueprint, answering from the synthetic collections.

    Parameters
    ----------
    collection : NetcdfCollection
        The synthetic collection, as ``synthetic``.
    make_collection : Callable[..., NetcdfCollection]
        Declares a second, ``internal-only``, that may not be served onward.
    monkeypatch : pytest.MonkeyPatch
        Installs the registry and a small size limit.

    Returns
    -------
    FlaskClient
        The client.
    """
    registry = SourceRegistry([collection, make_collection("internal-only", redistribution=False)])
    monkeypatch.setattr(sources, "default_registry", lambda: registry)
    # Small enough that AREA (24 hours x 9 cells = 216 values) is too large to answer directly.
    monkeypatch.setattr(weather_blueprint, "_max_sync_values", lambda: 100)
    app = flask.Flask(__name__)
    app.register_blueprint(weather_blueprint.blueprint)
    return app.test_client()


def test_status_reports_the_plugin_and_its_version(client: FlaskClient) -> None:
    """The status route answers without the core, Celery or the database."""
    response = client.get("/weather/status")

    assert response.status_code == OK
    assert response.get_json() == {"plugin": "eddie_weather", "version": eddie_weather.__version__}


def test_sources_are_listed_and_described(client: FlaskClient) -> None:
    """Each source's terms are public, so callers know the licence before they ask."""
    listed = client.get("/weather/sources").get_json()["sources"]
    described = client.get("/weather/sources/synthetic").get_json()

    assert [source["id"] for source in listed] == ["synthetic", "internal-only"]
    assert described["license"] == "CC-BY-4.0" and described["bbox"] == [169.75, -46.25, 175.25, -40.75]
    assert client.get("/weather/sources/era5").status_code == NOT_FOUND


def test_points_come_as_csv_with_provenance_headers(client: FlaskClient) -> None:
    """One row per time and point, units in the column names, licence and attribution in the headers."""
    response = client.get("/weather/data", query_string=POINT)

    assert response.status_code == OK and response.mimetype == "text/csv"
    table = pd.read_csv(io.StringIO(response.get_data(as_text=True)))
    assert list(table.columns) == ["time", "point", "lat", "lon", "requested_lat", "requested_lon",
                                   "precipitation [mm]", "temperature [degC]"]
    assert len(table) == 3 and table["time"][0] == "2021-07-01T00:00:00Z"
    assert response.headers["X-Weather-License"] == "CC-BY-4.0"
    assert response.headers["X-Weather-Source"] == "synthetic"


def test_an_area_comes_as_netcdf(client: FlaskClient, tmp_path: pathlib.Path) -> None:
    """The file carries the data and its provenance."""
    response = client.get("/weather/data", query_string={**AREA, "end": "2021-07-01 02:00"})

    assert response.status_code == OK and response.mimetype == "application/x-netcdf"
    path = tmp_path / "weather.nc"
    path.write_bytes(response.get_data())
    with xr.open_dataset(path) as data:
        assert data.sizes == {"time": 2, "lat": 3, "lon": 3}
        assert data.attrs["license"] == "CC-BY-4.0"


@pytest.mark.parametrize("query, status, message", [
    ({**POINT, "variables": "rainfall"}, BAD_REQUEST, "Unknown variable"),
    ({**AREA, "format": "csv"}, BAD_REQUEST, "format must be"),
    ({**POINT, "start": "2030-01-01", "end": "2030-01-02"}, UNPROCESSABLE_ENTITY, "No source covers"),
    ({**POINT, "source": "era5"}, NOT_FOUND, "No source 'era5'"),
    ({**POINT, "source": "internal-only"}, FORBIDDEN, "does not allow serving"),
    (AREA, REQUEST_ENTITY_TOO_LARGE, "POST /weather/requests"),
])
def test_errors_are_json_with_their_status(client: FlaskClient, query: Dict[str, str], status: int,
                                           message: str) -> None:
    """Each kind of error has its own status and says what to do."""
    response = client.get("/weather/data", query_string=query)

    assert response.status_code == status
    assert message in response.get_json()["error"]


class StubTask:  # pylint: disable=too-few-public-methods
    """Stands in for the Celery task: records what is sent, and reports a chosen state."""

    def __init__(self, state: str, result: object = None) -> None:
        """
        Create the stand-in.

        Parameters
        ----------
        state : str
            The state ``AsyncResult`` reports.
        result : object
            The result ``AsyncResult`` reports.
        """
        self.sent: List[dict] = []
        self.state, self.result = state, result

    def delay(self, request: dict) -> types.SimpleNamespace:
        """
        Record a request.

        Parameters
        ----------
        request : dict
            The request, as sent to Celery.

        Returns
        -------
        types.SimpleNamespace
            A task handle with an id.
        """
        self.sent.append(request)
        return types.SimpleNamespace(id="task-1")

    def AsyncResult(self, task_id: str) -> types.SimpleNamespace:  # noqa: N802  # pylint: disable=invalid-name
        """
        Report the chosen state.

        Parameters
        ----------
        task_id : str
            The id asked about.

        Returns
        -------
        types.SimpleNamespace
            ``state`` and ``result``.
        """
        del task_id
        return types.SimpleNamespace(state=self.state, result=self.result)


def stub_tasks(monkeypatch: pytest.MonkeyPatch, task: StubTask) -> None:
    """
    Make the blueprint use a stand-in task.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Installs it.
    task : StubTask
        The stand-in.
    """
    monkeypatch.setattr(weather_blueprint, "_tasks", lambda: types.SimpleNamespace(fetch_to_file=task))


def test_a_large_request_runs_in_the_background(client: FlaskClient,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """The request is checked, then sent to the worker; the answer says where to follow it."""
    task = StubTask("PENDING")
    stub_tasks(monkeypatch, task)

    response = client.post("/weather/requests", json={**AREA, "variables": ["temperature"]})

    assert response.status_code == ACCEPTED
    assert response.get_json() == {"id": "task-1", "status_url": "/weather/requests/task-1"}
    assert task.sent[0]["variables"] == ["temperature"] and task.sent[0]["where"].startswith("POLYGON")


def test_a_background_request_that_cannot_be_served_is_refused_at_once(client: FlaskClient,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Licence and coverage are checked before anything is queued."""
    task = StubTask("PENDING")
    stub_tasks(monkeypatch, task)

    response = client.post("/weather/requests", json={**AREA, "source": "internal-only"})

    assert response.status_code == FORBIDDEN and task.sent == []


def test_following_a_background_request(client: FlaskClient, monkeypatch: pytest.MonkeyPatch,
                                        tmp_path: pathlib.Path) -> None:
    """Status, then the file once it has succeeded."""
    result_file = tmp_path / "task-1.nc"
    result_file.write_bytes(b"netcdf bytes")
    stub_tasks(monkeypatch, StubTask("SUCCESS", str(result_file)))

    status = client.get("/weather/requests/task-1").get_json()
    result = client.get("/weather/requests/task-1/result")

    assert status == {"id": "task-1", "status": "SUCCESS", "result_url": "/weather/requests/task-1/result"}
    assert result.status_code == OK and result.get_data() == b"netcdf bytes"


def test_an_unfinished_request_has_no_result(client: FlaskClient,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Asking for the result too early is NOT_FOUND, with the status."""
    stub_tasks(monkeypatch, StubTask("STARTED"))

    response = client.get("/weather/requests/task-1/result")

    assert response.status_code == NOT_FOUND and "STARTED" in response.get_json()["error"]
