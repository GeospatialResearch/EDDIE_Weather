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

"""The ``weather.fetch`` WPS process: any weather request, answered as a NetCDF file."""
import pathlib
from typing import Any, Mapping, Optional, Sequence

from pywps import ComplexOutput, Format, LiteralInput, Process
from pywps.app.exceptions import ProcessError
from pywps.app.WPSRequest import WPSRequest
from pywps.response.execute import ExecuteResponse

from eddie_weather import api, output, sources
from eddie_weather.errors import WeatherDataError
from eddie_weather.request import WeatherRequest

NETCDF = Format("application/x-netcdf", extension=".nc")


class FetchProcess(Process):
    """The ``fetch`` process, served by the core as ``weather.fetch``."""

    def __init__(self) -> None:
        """Define the process's inputs and outputs."""
        inputs = [
            LiteralInput("variables", "Variables", data_type="string", min_occurs=1, max_occurs=50,
                         abstract="Names from the eddie_weather vocabulary, e.g. precipitation, temperature."),
            LiteralInput("where", "Place", data_type="string",
                         abstract="WKT in WGS84 longitude/latitude: POINT or MULTIPOINT for the nearest cells, "
                                  "POLYGON or MULTIPOLYGON for every cell covering it."),
            LiteralInput("start", "Start", data_type="dateTime", abstract="The first time included, UTC."),
            LiteralInput("end", "End", data_type="dateTime", abstract="The first time excluded, UTC."),
            LiteralInput("frequency", "Time step", data_type="string", min_occurs=0,
                         abstract="A coarser time step to aggregate to, e.g. 1D. Omit for the source's own."),
            LiteralInput("source", "Source", data_type="string", min_occurs=0,
                         abstract="A source id. Omit to use the first source that covers the request."),
        ]
        outputs = [ComplexOutput("data", "Weather data", supported_formats=[NETCDF], as_reference=True)]
        super().__init__(
            self._handler,
            identifier="fetch",
            title="Weather data",
            abstract="Weather data for a place and period, from the first source that covers it, as NetCDF. "
                     "The file's attributes carry the data's licence and the attribution it requires.",
            inputs=inputs,
            outputs=outputs,
            store_supported=True,
            status_supported=True,
        )

    def _handler(self, request: WPSRequest, response: ExecuteResponse) -> ExecuteResponse:
        """
        Answer the request and attach the NetCDF file.

        Parameters
        ----------
        request : WPSRequest
            The WPS request, carrying the inputs.
        response : ExecuteResponse
            The WPS response, to carry the output.

        Returns
        -------
        ExecuteResponse
            The response, with the ``data`` output set.

        Raises
        ------
        ProcessError
            If the request cannot be answered: malformed, not covered by any source, or not licensed for serving.
        """
        inputs = request.inputs
        try:
            weather_request = WeatherRequest.create(
                [value.data for value in inputs["variables"]], inputs["where"][0].data, inputs["start"][0].data,
                inputs["end"][0].data, frequency=_optional(inputs, "frequency"), source=_optional(inputs, "source"))
            output.choose_for_service(weather_request, sources.default_registry())
            data = api.fetch(weather_request)
        except WeatherDataError as error:
            raise ProcessError(str(error)) from error
        response.outputs["data"].file = str(output.write_netcdf(data, pathlib.Path(self.workdir) / "weather.nc"))
        return response


def _optional(inputs: Mapping[str, Sequence[Any]], name: str) -> Optional[str]:
    """
    Return an optional input's value.

    Parameters
    ----------
    inputs : Mapping[str, Sequence[Any]]
        The WPS request's inputs.
    name : str
        The input's identifier.

    Returns
    -------
    Optional[str]
        Its first value, or None if it was not given.
    """
    return inputs[name][0].data if name in inputs else None
