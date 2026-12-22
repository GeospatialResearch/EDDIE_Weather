# EDDIE Weather: design note

Status: draft for discussion, December 2026.

## 1. Purpose

`eddie_weather` is the single source of weather and climate data for EDDIE digital twins, and for external models
that are not EDDIE at all. It finds data for a place and a period, fetches it from whichever source holds it, caches
it, and hands it back in one consistent form. It also derives the statistical products twins need, such as rainfall
intensity-duration-frequency (IDF) curves and design storms.

Twins keep their own model-specific steps. For example, eddie_antarctica regrids to the sea ice model's 1° grid, and
eddie_floodresilience writes BG-Flood and Wflow input files.

Principles:

* **Global first.** Prefer sources that are global, or at least open internationally. A national provider can
  restrict or withdraw access at any time, as happened with HIRDS. National sources are welcome as extras, never as
  the only route to a product.
* **One request model for every source.** A twin asks for variables, a place and a period. It does not ask for "ERA5"
  unless it wants to.
* **Provenance travels with the data.** Every output carries its source, dataset version, licence and attribution.
* **Publish model output, don't host it.** Our own model output (WRF, and later others) goes to envlib rather than
  being served from here. This module still needs efficient access to NetCDF model output in the meantime, and for
  data that cannot go to envlib.

## 2. Consumers

| Consumer                  | Needs                                                                                         | Delivery       |
|---------------------------|-----------------------------------------------------------------------------------------------|----------------|
| eddie_antarctica          | ERA5 hourly single levels, south of 40°S, weekly for the sea ice forecast                     | In-process     |
| eddie_floodresilience     | Rainfall IDF and design storms for a catchment; hourly gridded forcing for Wflow (precipitation, temperature, PET) | In-process     |
| External models           | The same products, by HTTP                                                                    | Service        |

eddie_weather is often installed in the same EDDIE instance as the twins that use it, but does not need to be: it can
be run as a stand alone service which is called by other EDDIE instances or other non-EDDIE services. Section 7 covers
how both delivery modes share one implementation.

## 3. Request model

A request has the same parts for every source:

* **variables**: names from our vocabulary, which uses CF standard names, e.g. `precipitation` maps to
  `lwe_thickness_of_precipitation_amount` and `temperature` to `air_temperature`. envlib uses the same CF names.
* **where**: one of a point, a list of points, a bounding box, or a polygon (WGS84). A polygon request returns the
  grid cells covering it; area-weighted means are a separate product (section 6).
* **when**: start and end (UTC), plus an optional target frequency (`1h`, `1D`, ...).
* **source** (optional): pin a source, e.g. `era5`. Without it, the request goes to the highest-priority source that
  covers the place, period and variables (section 4.3).

The answer is an `xarray.Dataset`:

* variables use our names and units, with CF `standard_name` and `units` attributes;
* the dataset keeps the source's native grid and CRS (no silent regridding), with `crs` set via the CF grid mapping;
* time is UTC and labelled as the source does (period start or end), stated in a `time_label` attribute;
* global attributes carry `source`, `dataset_id`, `dataset_version`, `license`, `attribution`, `retrieved_at` and
  `history`.

## 4. Sources

### 4.1 The source interface

Every source implements one interface (a `typing.Protocol` in `eddie_weather.sources.base`):

```python
class WeatherSource(Protocol):
    id: str                                   # e.g. "era5", "envlib:wrf-3km-nz"

    def describe(self) -> SourceInfo:
        """Variables, frequencies, spatial and temporal coverage, licence, whether onward serving is allowed."""

    def covers(self, request: WeatherRequest) -> bool:
        """Whether this source can answer the whole request."""

    def fetch(self, request: WeatherRequest) -> xr.Dataset:
        """Fetch (or read from cache) and return the data in the module's common form."""
```

Sources register by name in a registry. A later step can open it to other packages through an entry point group
(`eddie_weather.sources`), so a twin can bring a private source without changing this module.

### 4.2 Planned sources

| Source                                    | Coverage                     | Access                                     | Licence                       | Order |
|-------------------------------------------|------------------------------|--------------------------------------------|-------------------------------|-------|
| ERA5 / ERA5-Land                          | Global, 1940 to ~5 days ago  | Copernicus CDS API (`cdsapi`), key needed  | Copernicus licence, open      | 1     |
| envlib `wrf-3km-nz`                       | NZ, hourly, 1980 to mid-2026 | `envlib` package, no key; OGC API-EDR      | CC-BY-4.0                     | 1     |
| envlib station records                    | Regional councils and FENZ gauges | `envlib` package                      | CC-BY-4.0                     | 2     |
| NetCDF collection (local or object store) | Whatever the files hold      | `xarray` over a declared set of files      | Per collection                | 2     |
| BARRA-R2 (BoM)                            | Australasia incl. NZ, 0.11°, hourly, 1979 to ~4 months ago | NCI THREDDS (OPeNDAP), no account | CC-BY-4.0          | 3     |
| BARRA-C2 (BoM)                            | Australia only, 0.04°, hourly, 1979 to ~4 months ago | NCI THREDDS (OPeNDAP), no account | CC-BY-4.0          | 3     |
| ECMWF AIFS                                | Global forecasts             | ECMWF open data                            | To confirm                    | Later |
| HIRDS                                     | NZ IDF tables                | Undocumented NIWA API                      | NIWA terms                    | Optional, for comparison |

envlib findings so far (checked with `envlib` 0.3.0 on 2026-12-23):

* The public catalogue needs no account or key. 70 datasets intersect NZ, all CC-BY-4.0, each with its own
  attribution text.
* `wrf-3km-nz` is a UC WRF v4.7.1 hindcast forced by ERA5: hourly, 534 × 315 cells on a Lambert conformal grid.
  Variables: precipitation, temperature, humidity, wind, pressure, radiation, snow, soil moisture,
  evapotranspiration and terrain.
* Data is stored as cfdb files on object storage and read lazily in chunks, so a point or catchment extract only
  downloads the chunks it needs.
* Results are cfdb objects, so the adapter converts them to xarray and carries over the grid mapping.
* On Windows, reading the local catalogue cache needs `portalocker[win32]` (pywin32). Linux and Docker are
  unaffected.
* The package is at version 0.3, so pin it, and keep all envlib calls inside the one adapter.

BARRA2 findings (checked over NCI THREDDS on 2026-12-23):

* **BARRA-R2** (`AUS-11`):
  * covers latitude 58°S to 13°N and longitude 88.5°E to 207.4°E, which includes all of NZ, on a regular grid of 0.11°;
  * files to August 2026 were present when checked.
* **BARRA-C2** (`AUST-04`): covers latitude 45.7°S to 5°S and longitude 108°E to 160°E, so Australia only, on a
  regular grid of 0.04°.
* Both run from January 1979, with frequencies `1hr`, `3hr`, `day` and `fx`.
* Variables follow CMIP names, e.g. `pr` (precipitation flux, kg m-2 s-1, hourly mean), `tas`, `evspsbl` (actual
  evaporation) and `evspsblpot` (potential evaporation).
* Data is in one NetCDF file per variable per month (about 850 MB for R2 hourly `pr`) at
  `thredds.nci.org.au/thredds/{catalog,dodsC,fileServer}/ob53/output/reanalysis/<domain>/BOM/ERA5/historical/hres/<product>/v1/<freq>/<var>/latest/`.
* OPeNDAP reads subsets anonymously, so an extract does not download whole files.
* Licence: CC-BY-4.0 (`ob53/BARRA2/license.txt`). Cite https://doi.org/10.25914/1x6g-2v48.

### 4.3 Choosing a source

When a request does not pin a source, each twin's configuration supplies an ordered preference list. For example:

* the default for NZ hourly gridded forcing is `envlib:wrf-3km-nz`, then `barra-r2`, then `era5`;
* the default elsewhere is `era5`.

The registry walks the list and uses the first source that `covers()` the whole request. It does not quietly stitch
sources together. If no source covers the request, the call fails and the error names the gap.

### 4.4 Hosting NetCDF model output

Our own model output (WRF runs, and BARRA files we hold locally) should be published to envlib. That makes it
available to anyone through the same catalogue. eddie_weather supports this in two ways:

1. **NetCDF collection source.** This reads a declared set of NetCDF files, on disk or in S3-compatible storage. It
   opens them lazily (`xarray.open_mfdataset` with dask, or Kerchunk/VirtualiZarr references for large collections),
   so extracts do not read whole files. It describes the files with the same `SourceInfo` as any other source.
   Before publication, this is how twins use local WRF and BARRA output.
2. **Publishing helper (later).** This uses envlib's own publishing tools to push a collection to envlib once its
   owners agree. Then the twin's preference list switches from the collection to `envlib:<product>`, with no code
   change.

## 5. Caching and storage

* **Raw extracts** are written as NetCDF under `WEATHER_DATA_DIR/cache/<source>/<dataset_version>/`, split into whole
  months of time. A request reads the months it needs and fetches only those that are missing. Two overlapping
  requests therefore share files, and a long series is built once.
* **The cache index** is, for now, the file path itself: `<root>/<source>/<version>/<key>/<YYYY-MM>.nc`, where the
  key is a hash of the variables and the snapped geometry, with a `manifest.json` in each key directory. Only
  complete months are stored, and every file is written atomically. A PostGIS table (`weather_cache`: source,
  dataset version, variables, bbox geometry, month, file path, retrieved time and licence) will come later. It would
  let a smaller area reuse a larger cached extract and answer "do we already hold this?" without listing directories.
* **Spatial extent:** each source rounds a bbox out to its own grid before caching, so small shifts in a catchment
  reuse the same extract.
* **Core's WPS result cache:** milestone 1 does not use it. Raw extracts rely on the module's own monthly cache,
  which also serves in-process callers. Raw extract processes may later opt in to spatial containment reuse
  (`supports_spatial_containment = True`), because a subset of a larger extract is exactly the smaller extract.
  Derived products (areal means, IDF fits, design storms) do not opt in, because their results depend on the whole
  area.
* **Licence guard:** a source whose licence forbids onward serving is marked `redistribution=False` in
  `SourceInfo`. The service then refuses its data to external callers, while in-process use is still allowed.

## 6. Derived products

* **Areal statistics:** an area-weighted mean, or other statistic, over a polygon. Each grid cell is weighted by its
  overlap with the polygon, or each station by its Thiessen polygon share (moved from eddie_floodresilience).
* **IDF curves:** computed from any hourly precipitation series:
  * annual maxima for each duration (10 min to 72 h, as the source's frequency allows);
  * fitted to a GEV, or to a Gumbel for short records;
  * depth and intensity reported for chosen return periods, with confidence intervals.

  For NZ, the default input is `wrf-3km-nz` (46 years, hourly). Gauge records from envlib validate the WRF extremes,
  and HIRDS can be compared where it is available.
* **Climate change adjustment:** IDF depths are adjusted for a chosen warming level or scenario. The method is
  pluggable, so several can sit side by side. Temperature scaling per degree of warming (as HIRDS v4 does) is the
  first. Each result records which method produced it.
* **Design storms (hyetographs):** alternating block and Chicago methods, moved from eddie_floodresilience. They take
  any IDF source as input, and give storm length, time to peak and time step.

## 7. Interfaces

One Python implementation sits under three thin layers.

**Python (in-process):**

```python
import eddie_weather as ew

forcing = ew.get(["precipitation", "temperature"], where=catchment, start="2021-07-01", end="2021-08-01")
curves = ew.idf(where=catchment, durations=["1h", "6h", "24h"], return_periods=[10, 100])
storm = ew.design_storm(curves, return_period=100, duration="48h", time_to_peak="24h", step="10min")
```

Periods are half-open: `end` is the first moment not included, so the example above covers all of July.

**Celery tasks:**

* each slow fetch (a CDS request can sit in Copernicus's queue for hours) runs as a task;
* scheduled refreshes, such as the weekly ERA5 update for eddie_antarctica, run on the beat schedule;
* twins in the same instance can chain these tasks with their own.

**Service (for callers outside the instance):**

* REST routes from the blueprint:
  * `GET /weather/sources` and `GET /weather/sources/<id>`, which describe each source;
  * `GET /weather/data`, which returns a small extract as CSV (points) or NetCDF (grids);
  * `POST /weather/requests`, which accepts a large request and returns a job id to poll at
    `GET /weather/requests/<id>`, with the file at `GET /weather/requests/<id>/result`.
* PyWPS processes at `/wps`: `weather.fetch`, `weather.idf` and `weather.design_storm`. These match how twins'
  front ends already call EDDIE, and they can use the core's result cache (section 5).
* Every response carries the attribution of the data it contains.
* Access control and quotas are a pluggable layer in front of these routes, and are off by default. A deployment that
  serves other teams turns them on. Section 10 explains why.

A later option is to follow OGC API-EDR query conventions (position, area, cube). envlib uses them, so external
callers would see one style.

## 8. Migration

**eddie_antarctica:**

* Replace `era5.sic_data_from_era5.download_era5` with `ew.get(..., source="era5")`. The daily means and 1° regridding
  stay in the plugin.
* The CDS key moves to eddie_weather's `api_keys.env`.
* Add `eddie_weather` to its dependencies, and install both plugins in one image.

**eddie_floodresilience (coordinate with the v5 port branch `39-wp5a-port-fredt-to-the-v5-core`):**

* Move the HIRDS fetch, parse and store code, the Thiessen polygons and the hyetographs here. The plugin keeps only
  the step that writes BG-Flood inputs (`rainfall_model_input`).
* Replace `FORCING_PATH` (local BARRA and WRF files) with an `ew.get` call that writes the HydroMT forcing file. This
  starts from a NetCDF collection source over the same files, then switches to envlib once they are published.

## 9. Milestones

1. **Core (done, December 2026):** request model, source registry, cache, Python `get`, and the REST and WPS fetch.
   Built with a NetCDF collection source, which is testable offline with small fixtures. Deferred from it:
   * the PostGIS cache index (section 5);
   * projected grids in the NetCDF collection source, such as the WRF Lambert grid (regular lat/lon only for now);
   * Docker wiring for the sources file (`WEATHER_SOURCES_FILE`) and the data mounts it points at;
   * the access control and quota layer.
2. **ERA5 and envlib sources:** migrate eddie_antarctica.
3. **IDF, areal statistics and design storms:** migrate the eddie_floodresilience rainfall pipeline.
4. **BARRA2:** then the Wflow forcing migration.
5. **Forecast sources (AIFS),** the publishing helper, and the EDR-style API.

## 10. Decisions and open questions

Decided (December 2026):

1. **Evapotranspiration:** potential and actual evapotranspiration are both needed, for different purposes. The
   vocabulary keeps them as separate variables (`potential_evapotranspiration` and `evapotranspiration`), and sources
   declare which they provide.
2. **envlib terms:** envlib is open and suits our purpose.
3. **BARRA2:** BARRA-R2 covers NZ and BARRA-C2 does not. Both are CC-BY-4.0, with anonymous OPeNDAP access
   (section 4.2).
4. **IDF climate change adjustment:** this is a pluggable choice, and several methods will be brought in. Temperature
   scaling of depths per degree of warming (as HIRDS v4 does) is the first.
5. **Service operation:**
   * We will not run a fully open public service.
   * The service exists to support our own downstream services, with quotas.
   * Other groups can install this repository and run their own service.
   * So access control and quotas are pluggable and off by default.

Open:

1. **envlib publishing of our WRF output:** not started yet. It needs coordinating with the envlib team, and we will
   come back to it.
2. **envlib rate limits:** unknown, though reported to be much improved. Ask the envlib team, or measure them in
   milestone 2.
3. **Quotas for our own deployment:** who gets them, and what limits apply.
