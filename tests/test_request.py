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
"""Tests for the request model."""
from typing import Any, Dict

import pandas as pd
import pytest
from shapely.geometry import MultiPoint, Point, Polygon

from eddie_weather.errors import RequestError
from eddie_weather.request import WeatherRequest

PERIOD = ("2021-07-01", "2021-07-02")


@pytest.mark.parametrize("where, kind, is_points", [
    ((172.5, -43.5), Point, True),
    ([(172.5, -43.5), (173.0, -44.0)], MultiPoint, True),
    ((172.0, -44.0, 173.0, -43.0), Polygon, False),
    ("POLYGON ((172 -44, 173 -44, 173 -43, 172 -44))", Polygon, False),
    (Point(-176.5, -44.0), Point, True),
])
def test_every_way_of_giving_the_place(where: object, kind: type, is_points: bool) -> None:
    """A point, points, a bbox, WKT and a geometry are all read as one geometry."""
    request = WeatherRequest.create("precipitation", where, *PERIOD)

    assert isinstance(request.where, kind)
    assert request.is_points == is_points


def test_variables_are_split_checked_and_deduplicated() -> None:
    """A comma-separated string works, repeats are dropped, and order is kept."""
    request = WeatherRequest.create("temperature, precipitation,temperature", (172.5, -43.5), *PERIOD)

    assert request.variables == ("temperature", "precipitation")


@pytest.mark.parametrize("arguments, message", [
    ({"variables": "rainfall"}, "Unknown variable"),
    ({"variables": ""}, "at least one variable"),
    ({"start": "2021-07-02", "end": "2021-07-01"}, "must be before"),
    ({"end": "not a time"}, "is not a time"),
    ({"where": (172.0, -43.0, 171.0, -44.0)}, "must be (min_lon"),
    ({"where": "LINESTRING (172 -44, 173 -43)"}, "not LineString"),
    ({"where": (400.0, -43.0)}, "outside longitude"),
    ({"frequency": "fortnightly"}, "not a pandas frequency"),
])
def test_malformed_requests_are_refused(arguments: Dict[str, Any], message: str) -> None:
    """Each part is checked, and the error says what is wrong."""
    parts = {"variables": "precipitation", "where": (172.5, -43.5), "start": PERIOD[0], "end": PERIOD[1],
             **arguments}

    with pytest.raises(RequestError, match=message.replace("(", r"\(")):
        WeatherRequest.create(**parts)


def test_times_are_utc_without_a_timezone() -> None:
    """A New Zealand time becomes the same moment in UTC; a naive time is taken as UTC."""
    request = WeatherRequest.create("precipitation", (172.5, -43.5), "2021-07-01T12:00+12:00", "2021-07-02")

    assert request.start == pd.Timestamp("2021-07-01T00:00")
    assert request.start.tzinfo is None


def test_round_trip_through_a_dict() -> None:
    """``to_dict`` is JSON-safe and ``from_dict`` rebuilds the same request, as Celery needs."""
    request = WeatherRequest.create(["precipitation"], [(172.5, -43.5), (173.0, -44.0)], *PERIOD, frequency="1D",
                                    source="synthetic")

    assert WeatherRequest.from_dict(request.to_dict()) == request


@pytest.mark.parametrize("place, expected", [
    ({"lon": "172.5", "lat": "-43.5"}, [(172.5, -43.5)]),
    ({"points": "172.5,-43.5;173,-44"}, [(172.5, -43.5), (173.0, -44.0)]),
])
def test_query_parameters_give_points(place: Dict[str, str], expected: list) -> None:
    """The service's query forms of a place are read."""
    request = WeatherRequest.from_params({"variables": "precipitation", "start": PERIOD[0], "end": PERIOD[1],
                                          **place})

    assert request.points == expected


@pytest.mark.parametrize("params, message", [
    ({"lon": "172.5", "lat": "-43.5", "bbox": "172,-44,173,-43"}, "exactly once"),
    ({}, "exactly once"),
    ({"bbox": "172,-44,173"}, "Cannot read the place"),
    ({"lon": "172.5"}, "Malformed place"),
])
def test_query_parameters_need_exactly_one_place(params: Dict[str, str], message: str) -> None:
    """Two places, none, or a malformed one are refused."""
    with pytest.raises(RequestError, match=message):
        WeatherRequest.from_params({"variables": "precipitation", "start": PERIOD[0], "end": PERIOD[1], **params})
