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
"""Tests that the EDDIE core can find and load this package as a plugin."""
from importlib import metadata
import pathlib
import tomllib

from pywps import Process
import pytest

import eddie_weather
from eddie_weather.processes import processes

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_pyproject_declares_the_eddie_plugin_entry_point() -> None:
    """The core discovers plugins only through the ``eddie.plugins`` entry point group."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["entry-points"]["eddie.plugins"] == {"weather": "eddie_weather"}


def test_versions_agree() -> None:
    """pyproject.toml and the package report the same version."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["version"] == eddie_weather.__version__


def test_processes_are_pywps_processes() -> None:
    """The core's /wps service registers every item of ``processes`` as a PyWPS process."""
    assert all(isinstance(process, Process) for process in processes)


def test_the_core_discovers_this_plugin() -> None:
    """With this package installed, the core's own discovery finds it. Skipped when only on the path, not installed."""
    discover_plugins = pytest.importorskip("eddie.discover_plugins").discover_plugins
    try:
        metadata.distribution("eddie_weather")
    except metadata.PackageNotFoundError:
        pytest.skip("eddie_weather is not installed: run `pip install --no-deps -e .`")

    assert discover_plugins()["eddie_weather"] is eddie_weather
