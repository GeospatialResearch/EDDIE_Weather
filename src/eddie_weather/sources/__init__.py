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
The source registry: every source this instance can answer from, and how a request picks one.

A deployment declares its sources in a JSON file named by ``WEATHER_SOURCES_FILE``::

    {
      "preference": ["envlib:wrf-3km-nz", "local-wrf", "era5"],
      "sources": [
        {"type": "envlib", "id": "envlib:wrf-3km-nz", "product_code": "wrf-3km-nz"},
        {"type": "netcdf_collection", "id": "local-wrf", "paths": "/data/wrf/*.nc", "frequency": "1h",
         "title": "...", "license": "CC-BY-4.0", "attribution": "...",
         "variables": {"precipitation": "rain", "temperature": {"name": "t2", "offset": -273.15}}},
        {"type": "era5", "id": "era5"}
      ]
    }

Code can also register sources directly, e.g. a twin bringing a private source.
"""
import functools
import json
import logging
import pathlib
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

from eddie_weather.errors import NoSourceError, RequestError, UnknownSourceError
from eddie_weather.request import WeatherRequest
from eddie_weather.sources.base import BaseSource, CollectionVariable, SourceInfo, WeatherSource
from eddie_weather.sources.envlib import EnvlibSource, load_envlib
from eddie_weather.sources.era5 import Era5Source, load_era5
from eddie_weather.sources.netcdf_collection import NetcdfCollection, load_collection

__all__ = ["BaseSource", "CollectionVariable", "EnvlibSource", "Era5Source", "NetcdfCollection", "SourceInfo",
           "SourceRegistry", "WeatherSource", "default_registry", "load_sources_file"]

log = logging.getLogger(__name__)

#: Builds a source from its entry in the sources file, by the entry's ``type``.
SOURCE_TYPES: Dict[str, Callable[[Mapping[str, Any]], WeatherSource]] = {
    "netcdf_collection": load_collection,
    "era5": load_era5,
    "envlib": load_envlib,
}


class SourceRegistry:
    """The sources an instance can answer from, in a default order of preference."""

    def __init__(self, sources: Sequence[WeatherSource] = (), preference: Optional[Sequence[str]] = None) -> None:
        """
        Create a registry.

        Parameters
        ----------
        sources : Sequence[WeatherSource]
            Sources to register, in order.
        preference : Optional[Sequence[str]]
            Source ids to try first, in order, when a request names no source. Sources not listed are tried after
            them, in the order they were registered.
        """
        self._sources: Dict[str, WeatherSource] = {}
        self.preference: List[str] = list(preference or [])
        for source in sources:
            self.register(source)

    def register(self, source: WeatherSource) -> None:
        """
        Add a source.

        Parameters
        ----------
        source : WeatherSource
            The source.

        Raises
        ------
        ValueError
            If a source with the same id is already registered.
        """
        if source.id in self._sources:
            raise ValueError(f"A source with id {source.id!r} is already registered")
        self._sources[source.id] = source

    def get(self, source_id: str) -> WeatherSource:
        """
        Return a registered source.

        Parameters
        ----------
        source_id : str
            The source's id.

        Returns
        -------
        WeatherSource
            The source.

        Raises
        ------
        UnknownSourceError
            If no source has that id.
        """
        try:
            return self._sources[source_id]
        except KeyError:
            raise UnknownSourceError(f"No source {source_id!r}; registered: {list(self._sources)}") from None

    def __iter__(self) -> Iterator[WeatherSource]:
        """
        Iterate over the sources in order of preference.

        Returns
        -------
        Iterator[WeatherSource]
            The sources.
        """
        return iter(self._sources[source_id] for source_id in self.order())

    def order(self, preference: Optional[Sequence[str]] = None) -> List[str]:
        """
        Return every source id, in the order a request with no named source tries them.

        Parameters
        ----------
        preference : Optional[Sequence[str]]
            Ids to try first, replacing the registry's own preference.

        Returns
        -------
        List[str]
            The ids: the preference first (ids not registered are skipped), then the rest in registration order.
        """
        first = [source_id for source_id in (preference or self.preference) if source_id in self._sources]
        return first + [source_id for source_id in self._sources if source_id not in first]

    def choose(self, request: WeatherRequest, preference: Optional[Sequence[str]] = None) -> WeatherSource:
        """
        Return the source to answer a request from.

        A request naming a source gets that source, if it covers the request. Otherwise the first source, in order of
        preference, that covers the whole request answers it. Sources are never stitched together.

        Parameters
        ----------
        request : WeatherRequest
            The request.
        preference : Optional[Sequence[str]]
            Ids to try first, replacing the registry's own preference.

        Returns
        -------
        WeatherSource
            The source.

        Raises
        ------
        NoSourceError
            If the named source, or every source, does not cover the request.
        """
        if request.source:
            source = self.get(request.source)
            if not source.covers(request):
                raise NoSourceError(f"Source {request.source!r} does not cover {_summary(request)}")
            return source
        tried = self.order(preference)
        for source_id in tried:
            if self._sources[source_id].covers(request):
                return self._sources[source_id]
        raise NoSourceError(f"No source covers {_summary(request)}; tried {tried}")


def _summary(request: WeatherRequest) -> str:
    """
    Describe a request briefly, for error messages.

    Parameters
    ----------
    request : WeatherRequest
        The request.

    Returns
    -------
    str
        Its variables, bounds and period.
    """
    return (f"{list(request.variables)} over {tuple(round(value, 4) for value in request.where.bounds)} "
            f"for [{request.start}, {request.end})")


def load_sources_file(path: pathlib.Path) -> SourceRegistry:
    """
    Build a registry from a sources file.

    Parameters
    ----------
    path : pathlib.Path
        The JSON file: ``{"preference": [...], "sources": [{"type": ..., ...}, ...]}``.

    Returns
    -------
    SourceRegistry
        The sources, in file order, with the file's preference.

    Raises
    ------
    RequestError
        If an entry has an unknown ``type``.
    """
    config = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    registry = SourceRegistry(preference=config.get("preference"))
    for spec in config.get("sources", []):
        source_type = spec.get("type")
        if source_type not in SOURCE_TYPES:
            raise RequestError(f"Source {spec.get('id')!r} in {path} has unknown type {source_type!r}; "
                               f"known: {sorted(SOURCE_TYPES)}")
        registry.register(SOURCE_TYPES[source_type](spec))
    return registry


@functools.lru_cache(maxsize=1)
def default_registry() -> SourceRegistry:
    """
    Return this instance's registry, built once from ``WEATHER_SOURCES_FILE``. Empty if that is not set.

    Returns
    -------
    SourceRegistry
        The registry.
    """
    from eddie_weather.config import EnvVariable  # pylint: disable=import-outside-toplevel  # reads env on import
    if EnvVariable.WEATHER_SOURCES_FILE is None:
        log.warning("WEATHER_SOURCES_FILE is not set: no sources are registered")
        return SourceRegistry()
    registry = load_sources_file(EnvVariable.WEATHER_SOURCES_FILE)
    log.info("Weather sources registered: %s", registry.order())
    return registry
