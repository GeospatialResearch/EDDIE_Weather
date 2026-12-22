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
Endpoints this plugin adds to the core Flask app.

The core app owns ``/``, ``/health-check``, ``/terria-catalog.json`` and ``/wps``.
"""
from flask import Blueprint, Response, jsonify

import eddie_weather

blueprint = Blueprint('eddie_weather', __name__)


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
