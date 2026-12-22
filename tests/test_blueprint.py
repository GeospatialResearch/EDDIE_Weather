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
"""Tests for the endpoints the plugin adds to the core Flask app."""
from http.client import OK

import flask

import eddie_weather
from eddie_weather.blueprint import blueprint


def test_status_reports_the_plugin_and_its_version() -> None:
    """The status route answers without the core, Celery or the database."""
    app = flask.Flask(__name__)
    app.register_blueprint(blueprint)

    response = app.test_client().get("/weather/status")

    assert response.status_code == OK
    assert response.get_json() == {"plugin": "eddie_weather", "version": eddie_weather.__version__}
