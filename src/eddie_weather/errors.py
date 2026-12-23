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

"""Errors raised by eddie_weather. The service turns each kind into its own HTTP status."""


class WeatherDataError(Exception):
    """Base class of every error eddie_weather raises on purpose."""


class RequestError(WeatherDataError, ValueError):
    """The request is malformed or asks for something that cannot be answered as asked: a client error."""


class UnknownSourceError(WeatherDataError, KeyError):
    """The request names a source that is not registered."""

    def __str__(self) -> str:
        """
        Return the message, without the quotes ``KeyError`` would add.

        Returns
        -------
        str
            The message.
        """
        return str(self.args[0]) if self.args else ""


class NoSourceError(WeatherDataError):
    """No registered source covers the whole request: its variables, place and period."""


class SourceUnavailableError(WeatherDataError):
    """A source's upstream service failed, refused the request, or is over its quota: try again later."""

    def __init__(self, message: str, retry_after: float = 0.0) -> None:
        """
        Create the error.

        Parameters
        ----------
        message : str
            What went wrong.
        retry_after : float
            Seconds after which a retry may succeed, if the upstream service said; 0 if unknown.
        """
        super().__init__(message)
        self.retry_after = retry_after
