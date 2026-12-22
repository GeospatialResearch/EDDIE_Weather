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
EDDIE Weather: an EDDIE plugin providing weather data on demand to digital twins.

The EDDIE core finds this package through the ``eddie.plugins`` entry point in pyproject.toml, then loads each
optional contribution it finds here: ``blueprint`` (Flask routes), ``processes`` (PyWPS processes, served at ``/wps``
as ``weather.<identifier>``), ``tasks`` (Celery tasks) and ``catalog`` (Terria catalog groups).
"""

__version__ = "0.0.1"
