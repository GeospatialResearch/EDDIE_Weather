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
"""Tests for the parts of the service that run requests: the Celery task and the WPS process."""
import datetime
import importlib
import pathlib
import sys
import types
from typing import Iterator

import celery
import pytest
from pywps.app.exceptions import ProcessError
import xarray as xr

from eddie_weather import sources
from eddie_weather.fetch_process import FetchProcess
from eddie_weather.request import WeatherRequest
from eddie_weather.sources import NetcdfCollection, SourceRegistry

TASKS = "eddie_weather.tasks"


@pytest.fixture(name="registry", autouse=True)
def fixture_registry(collection: NetcdfCollection, monkeypatch: pytest.MonkeyPatch) -> SourceRegistry:
    """
    Answer from the synthetic collection.

    Parameters
    ----------
    collection : NetcdfCollection
        The collection.
    monkeypatch : pytest.MonkeyPatch
        Installs the registry.

    Returns
    -------
    SourceRegistry
        The registry.
    """
    registry = SourceRegistry([collection])
    monkeypatch.setattr(sources, "default_registry", lambda: registry)
    return registry


@pytest.fixture(name="tasks")
def fixture_tasks(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[types.ModuleType]:
    """
    Import the tasks with the core's Celery app and config stood in, writing to ``tmp_path``.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Installs the stand-ins.
    tmp_path : pathlib.Path
        Stands in for ``WEATHER_DATA_DIR``.

    Yields
    ------
    types.ModuleType
        ``eddie_weather.tasks``, whose tasks run in-process.
    """
    app = celery.Celery()
    app.conf.task_always_eager = True
    monkeypatch.setitem(sys.modules, "eddie.tasks", types.SimpleNamespace(app=app, OnFailureStateTask=celery.Task))
    monkeypatch.setitem(sys.modules, "eddie_weather.config", types.SimpleNamespace(
        EnvVariable=types.SimpleNamespace(WEATHER_DATA_DIR=tmp_path)))
    sys.modules.pop(TASKS, None)
    yield importlib.import_module(TASKS)
    sys.modules.pop(TASKS, None)


def test_the_task_writes_the_request_as_netcdf(tasks: types.ModuleType, tmp_path: pathlib.Path) -> None:
    """The worker answers a request sent as JSON, into a file named by the task id."""
    request = WeatherRequest.create("temperature", (171.1, -44.9, 172.2, -44.1), "2021-07-01", "2021-07-02")

    path = tasks.fetch_to_file.apply(args=[request.to_dict()], task_id="task-1").get()

    assert path == (tmp_path / "requests" / "task-1.nc").as_posix()
    with xr.open_dataset(path) as data:
        assert data.sizes == {"time": 24, "lat": 3, "lon": 3}


def wps_call(**inputs: object) -> tuple:
    """
    Build the WPS request and response objects the handler reads and writes.

    Parameters
    ----------
    **inputs : object
        Input values; a list gives several occurrences.

    Returns
    -------
    tuple
        The request and the response.
    """
    wrapped = {name: [types.SimpleNamespace(data=value)
                      for value in (values if isinstance(values, list) else [values])]
               for name, values in inputs.items()}
    return (types.SimpleNamespace(inputs=wrapped),
            types.SimpleNamespace(outputs={"data": types.SimpleNamespace(file=None)}))


def test_the_wps_process_answers_with_a_netcdf_file(tmp_path: pathlib.Path) -> None:
    """``weather.fetch`` takes WKT and dateTime inputs, and attaches the file."""
    process = FetchProcess()
    process.workdir = str(tmp_path)
    request, response = wps_call(variables=["precipitation", "temperature"], where="POINT (171.1 -44.9)",
                                 start=datetime.datetime(2021, 7, 1), end=datetime.datetime(2021, 7, 2),
                                 frequency="1D")

    process.handler(request, response)

    with xr.open_dataset(response.outputs["data"].file) as data:
        assert data.sizes == {"time": 1, "point": 1}
        assert float(data["precipitation"].squeeze()) == pytest.approx(24.0, rel=1e-5)


def test_the_wps_process_reports_what_is_wrong(tmp_path: pathlib.Path) -> None:
    """A request no source covers fails as a WPS process error carrying the reason."""
    process = FetchProcess()
    process.workdir = str(tmp_path)
    request, response = wps_call(variables="temperature", where="POINT (171.1 -44.9)",
                                 start=datetime.datetime(2030, 1, 1), end=datetime.datetime(2030, 1, 2))

    with pytest.raises(ProcessError, match="No source covers"):
        process.handler(request, response)
