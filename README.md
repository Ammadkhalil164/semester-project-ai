# Flood Router: AI semester project

Flood extent from an elevation raster (PostGIS) + vehicle-aware A* routing on the OSM road network.
Water levels, vehicle limits and most road widths are DUMMY / assumed values.

## Run (3 steps)
1. Load data into PostGIS (once). Files in the same folder:
   `osm_data.gpkg`, `islamabad_dem_buffered.tif`, `islamabad_roi_buffered.shp` (+ .shx .dbf .prj .cpg)

       python load_to_postgis.py --dsn postgresql://postgres:PASSWORD@localhost:5432/flooddb

2. Start the app (use your own password):

       Windows PowerShell:  $env:DATABASE_URL="postgresql://postgres:PASSWORD@localhost:5432/flooddb"
       python app.py

3. Open http://localhost:5000 . Pick a rainfall scenario, click the map for start and end.

## Pipeline
OSM + DEM -> PostgreSQL/PostGIS (storage) -> Python reads tables:
- NumPy: DEM grid, flood depth, water depth sampled along every road
- pandas: vehicle rules table, road table with `ok_<vehicle>` columns, comparison tables
- A* (own code, heapq): fastest route per vehicle
- matplotlib: flood overlay picture and the comparison chart
- Flask: API.  Leaflet: map page

## Flood model (height above nearest stream)
1. Stream cells are the "water source".
2. For every cell find the nearest stream cell and its bed height.
3. Cell floods if  elevation < nearest stream bed + water rise,  it is within 3 km of the stream
   and is connected to the stream. Depth = (bed + rise) - elevation.
4. Water depth on a road = the maximum depth along it. Bridges are treated as dry.

## Vehicle rules (assumed, edit in engine.py RULES)
| Vehicle | Max water | Min road width | Speed |
|---|---|---|---|
| bike | 0.20 m | 1.5 m | 30 km/h |
| sedan | 0.30 m | 3 m | 45 km/h |
| ambulance | 0.60 m | 4 m | 55 km/h |
| bus | 0.90 m | 6 m | 40 km/h |

## A*
Graph: nodes = road ends, edges = road segments. A road is usable if wide enough AND water depth is
within the vehicle limit. Cost g = minutes = length / speed x (1 + 2 x depth / max depth).
Heuristic h = straight-line distance / speed (never overestimates, so the route is optimal).

## API
| URL | Returns |
|---|---|
| /api/dummy/flood-data | rainfall scenarios (dummy) |
| /api/dummy/vehicles | vehicle rules (dummy) |
| /api/info | map bounds, DEM size |
| /api/flood?rise=3 | flooded area, max depth, blocked road counts |
| /api/flood.png?rise=3 | flood picture for the map |
| /api/blocked?rise=3&vehicle=sedan | flooded roads (GeoJSON) |
| /api/route?rise=3&vehicle=bus&start_lat=..&start_lon=..&end_lat=..&end_lon=.. | one route |
| /api/compare?rise=3&start_lat=..&... | all vehicles |
| /api/chart.png?... | matplotlib comparison chart |

## Limitations (say these in the report)
- DEM is a surface model (buildings and trees included), 30 m cells; flood depths are approximate.
- Rainfall -> water rise is a made-up table, not a hydrological model.
- Most OSM roads have no width tag, so widths are assumed by road type.
- Roads are treated as two-way; no traffic.
