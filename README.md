Copyright © 2026 Geospatial Research Institute Toi Hangarau

# EDDIE Weather

## Introduction
An [EDDIE](https://github.com/GeospatialResearch/Digital-Twins) module that provides weather data on demand to
digital twins and other downstream applications, such as the
[flood resilience twin](https://github.com/GeospatialResearch/eddie_floodresilience) and the
[Antarctic twin](https://github.com/GeospatialResearch/eddie_antarctica).

This repository is the `eddie_weather` plugin package for EDDIE version 5. The EDDIE core, in the `lib/eddie`
submodule, owns the Flask backend, the `/wps` service and the Celery worker, and loads this package as a plugin through
the `eddie.plugins` entry point in `pyproject.toml`.

See the [design note](docs/design.md) for the planned sources, request model, caching and interfaces.

## How the plugin plugs in

The core looks for these optional contributions in `src/eddie_weather/`, as an attribute of the package or a submodule
of that name:

| Contribution | File           | What the core does with it                                                          |
|--------------|----------------|-------------------------------------------------------------------------------------|
| `blueprint`  | `blueprint.py` | Registers the Flask `Blueprint` on the backend, e.g. `GET /weather/status`.         |
| `processes`  | `processes.py` | Serves each `pywps.Process` at `/wps` as `weather.<identifier>`.                    |
| `tasks`      | `tasks.py`     | Imports it so its tasks register with the core's Celery app (`eddie.tasks.app`).    |
| `catalog`    | `catalog.py`   | Adds the `catalog()` groups to the Terria catalogue served by the backend.          |

## Using it

Sources are declared in a JSON file named by `WEATHER_SOURCES_FILE`; see
[weather_sources.example.json](weather_sources.example.json). Requests ask for variables from the
[vocabulary](src/eddie_weather/variables.py), a place (WGS84) and a period `[start, end)` in UTC.

| Source type         | What it reads                                                                                |
|---------------------|----------------------------------------------------------------------------------------------|
| `netcdf_collection` | NetCDF files on a regular lat/lon grid held by this instance, e.g. model output.              |
| `envlib`            | A product on [envlib](https://www.envlib.org/) through its OGC API-EDR, e.g. `wrf-3km-nz`.   |
| `era5`              | ERA5 hourly single levels from the Copernicus CDS; needs `CDSAPI_URL` and `CDSAPI_KEY`.       |

[examples/antarctica_era5.py](examples/antarctica_era5.py) gives eddie_antarctica's daily ERA5 inputs from
eddie_weather, for comparison before that plugin switches over.

From a twin in the same instance:

```python
import eddie_weather as ew

# The nearest cell to a point, hourly; or every cell over a box, as daily totals and means
series = ew.get(["precipitation", "temperature"], (172.6, -43.5), "2021-07-01", "2021-08-01")
daily = ew.get("precipitation", (172.0, -44.0, 173.0, -43.0), "2021-07-01", "2021-08-01", frequency="1D")
```

Every dataset returned carries its source's `license` and `attribution` in its attributes.

From outside the instance:

| Endpoint                                   | What it does                                                            |
|--------------------------------------------|-------------------------------------------------------------------------|
| `GET /weather/sources`                     | Lists the sources, with their variables, extent, period and licence.   |
| `GET /weather/data?variables=…&lon=…&lat=…&start=…&end=…` | Returns a small extract: CSV for points, NetCDF for an area (`bbox=` or `where=` WKT). |
| `POST /weather/requests`                   | Runs a large request in the worker; follow `status_url`, then fetch the result. |
| `/wps` process `weather.fetch`             | The same, as a WPS process returning NetCDF.                            |

## Running the tests and linters locally

1. Clone this repository with its submodule:
   `git clone --recurse-submodules https://github.com/GeospatialResearch/EDDIE_Weather.git`
   (in an existing clone: `git submodule update --init`).
1. Create the conda environment, then install the EDDIE core and this plugin into it:
   ```bash
   conda env create -f environment.yml
   conda activate eddie_weather
   SETUPTOOLS_SCM_PRETEND_VERSION_FOR_EDDIE=5.0.0rc1 pip install --no-deps lib/eddie   # PowerShell: $env:SETUPTOOLS_SCM_PRETEND_VERSION_FOR_EDDIE="5.0.0rc1"
   pip install --no-deps -e .
   pip install flake8==7.1.0 flake8-docstrings==1.7.0 flake8-annotations==3.1.1 pylint==3.2.6
   ```
1. Run `pytest tests`, `flake8 src tests examples` and `pylint src`. GitHub Actions runs the same on every push.

## Running the EDDIE Weather service (Docker)

### Requirements

* [Docker](https://www.docker.com/)

### Officially Supported Operating Systems

* Windows 10/11
* Ubuntu 22.04

We unfortunately do not support MacOS. Please
see [Digital-Twins#358](https://github.com/GeospatialResearch/Digital-Twins/issues/358) for updates or to contribute.

### Starting the service (localhost)

1. Create a file called `api_keys.env`, copy the contents of `api_keys.env.template` into it and fill in any keys.

1. Create a file called `.env` in the project root, copy the contents of `.env.template` and fill in all blank fields
   unless a comment says you can leave it blank, such as `POSTGRES_PASSWORD` and `GEOSERVER_ADMIN_PASSWORD`, which can
   be passwords of your choosing.

1. From project root, run the command `docker compose up -d` to run the database, backend web servers, and helper
   services. To keep the weather data in host folders instead (`WEATHER_DATA_DIR`, `DATA_DIR_GEOSERVER`), run
   `docker compose -f docker-compose.yml -f docker-compose-dev.yml up -d`.

1. You may inspect the logs of the backend using `docker compose logs -f backend celery_worker`.

The in-container paths are already set in `.env.docker-override`. The matching values in `.env` are only used when
running the code outside Docker.

## Using the service

* The API is available by default on <http://localhost:5000>, e.g. <http://localhost:5000/weather/status>.
  Visit <https://geospatialresearch.github.io/Digital-Twins/swagger> for the core's API documentation.
* WPS processes are listed at <http://localhost:5000/wps?service=WPS&request=GetCapabilities>.

## Updating the EDDIE core

`lib/eddie` is pinned to a release of [Digital-Twins](https://github.com/GeospatialResearch/Digital-Twins), currently
`v5.0.0-rc1`. To move to another release:
```bash
git -C lib/eddie fetch --tags
git -C lib/eddie checkout <tag>
git add lib/eddie
```
Then bring the core's pins in `environment.yml` and `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_EDDIE` (in
`docker/eddie.Dockerfile` and `.github/workflows/run-tests.yml`) into step with it.

## Contributing

If you are interested in contributing to this project, please see [our contributing page here](CONTRIBUTING.md).

## Support

If you run into an issue, bug, or need help with the software, please consider opening an issue or discussion, this will
be the best way to reach us.

## Licence

[GNU Affero General Public License v3.0](LICENSE).
