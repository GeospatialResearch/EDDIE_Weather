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
"""Tests for choosing a request's source, and for building the registry from a sources file."""
import json
import pathlib
from typing import Callable

import pytest

from eddie_weather.errors import NoSourceError, RequestError, UnknownSourceError
from eddie_weather.request import WeatherRequest
from eddie_weather.sources import NetcdfCollection, SourceRegistry, load_sources_file

IN_JULY = ("2021-07-01", "2021-07-02")


@pytest.fixture(name="registry")
def fixture_registry(make_collection: Callable[..., NetcdfCollection]) -> SourceRegistry:
    """
    Return a registry of two collections over the same files, one mapping only temperature.

    Parameters
    ----------
    make_collection : Callable[..., NetcdfCollection]
        Declares collections over the synthetic product.

    Returns
    -------
    SourceRegistry
        ``temperature-only`` then ``full``.
    """
    temperature_only = make_collection("temperature-only", variables={"temperature": {"name": "tas"}})
    return SourceRegistry([temperature_only, make_collection("full")])


def test_the_first_source_in_order_that_covers_the_request(registry: SourceRegistry) -> None:
    """Temperature comes from the first registered source; precipitation from the only one that has it."""
    assert registry.choose(WeatherRequest.create("temperature", (172.5, -43.5), *IN_JULY)).id == "temperature-only"
    assert registry.choose(WeatherRequest.create("precipitation", (172.5, -43.5), *IN_JULY)).id == "full"


def test_preference_reorders_the_sources(registry: SourceRegistry) -> None:
    """A preference, the registry's or the caller's, is tried first."""
    request = WeatherRequest.create("temperature", (172.5, -43.5), *IN_JULY)

    assert registry.choose(request, preference=["full"]).id == "full"
    registry.preference = ["full", "not-registered"]
    assert registry.choose(request).id == "full"
    assert registry.order() == ["full", "temperature-only"]


def test_a_named_source_must_cover_the_request(registry: SourceRegistry) -> None:
    """A request naming a source gets it, or an error: never a substitute."""
    named = WeatherRequest.create("precipitation", (172.5, -43.5), *IN_JULY, source="temperature-only")

    with pytest.raises(NoSourceError, match="'temperature-only' does not cover"):
        registry.choose(named)


def test_no_source_covers(registry: SourceRegistry) -> None:
    """The error names the request and every source tried."""
    request = WeatherRequest.create("precipitation", (172.5, -43.5), "2030-01-01", "2030-01-02")

    with pytest.raises(NoSourceError, match=r"tried \['temperature-only', 'full'\]"):
        registry.choose(request)


def test_unknown_and_duplicate_sources(registry: SourceRegistry,
                                       make_collection: Callable[..., NetcdfCollection]) -> None:
    """Asking for an unregistered source, or registering an id twice, fails."""
    with pytest.raises(UnknownSourceError, match="No source 'era5'"):
        registry.get("era5")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(make_collection("full"))


def test_sources_file(tmp_path: pathlib.Path, product_dir: pathlib.Path) -> None:
    """A deployment's sources file declares collections and their order of preference."""
    sources_file = tmp_path / "sources.json"
    sources_file.write_text(json.dumps({
        "preference": ["synthetic"],
        "sources": [{"type": "netcdf_collection", "id": "synthetic", "paths": str(product_dir / "*.nc"),
                     "title": "Synthetic", "frequency": "1h", "license": "CC-BY-4.0", "attribution": "a",
                     "cache": True, "variables": {"temperature": {"name": "tas", "offset": -273.15}}}],
    }), encoding="utf-8")

    registry = load_sources_file(sources_file)

    source = registry.get("synthetic")
    assert source.cacheable and registry.preference == ["synthetic"]
    assert source.covers(WeatherRequest.create("temperature", (172.5, -43.5), *IN_JULY))


def test_sources_file_with_an_unknown_type(tmp_path: pathlib.Path) -> None:
    """An entry of a type this version does not know is refused, naming the known types."""
    sources_file = tmp_path / "sources.json"
    sources_file.write_text(json.dumps({"sources": [{"type": "carrier_pigeon", "id": "x"}]}), encoding="utf-8")

    with pytest.raises(RequestError, match="unknown type 'carrier_pigeon'"):
        load_sources_file(sources_file)
