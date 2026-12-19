"""Read the project data back out of PostgreSQL / PostGIS (tables made by load_to_postgis.py)."""
import os

import geopandas as gpd
import numpy as np
import psycopg2
from sqlalchemy import create_engine

from engine import World

DSN = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/flooddb")


def read_dem(dsn):
    """Read every raster tile from PostGIS and stitch them into one NumPy array."""
    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("""SELECT ST_UpperLeftX(rast), ST_UpperLeftY(rast), ST_ScaleX(rast), ST_ScaleY(rast),
                              ST_Width(rast), ST_Height(rast), ST_DumpValues(rast, 1)
                       FROM dem_raw""")
        tiles = cur.fetchall()
    if not tiles:
        raise RuntimeError("dem_raw is empty. Run load_to_postgis.py first.")
    sx, sy = tiles[0][2], abs(tiles[0][3])
    x0 = min(t[0] for t in tiles)
    y0 = max(t[1] for t in tiles)
    cols = max(round((t[0] - x0) / sx) + t[4] for t in tiles)
    rows = max(round((y0 - t[1]) / sy) + t[5] for t in tiles)
    dem = np.full((rows, cols), np.nan)
    for ulx, uly, _, _, w, h, vals in tiles:
        c, r = round((ulx - x0) / sx), round((y0 - uly) / sy)
        dem[r:r + h, c:c + w] = np.array(vals, dtype=float)
    dem[dem == 0] = np.nan                       # zeros from masked cells = no data
    dem = np.where(np.isnan(dem), np.nanmin(dem), dem)
    return dem, (x0, y0), (sx, sy)


def load_world(dsn=DSN):
    eng = create_engine(dsn.replace("postgresql://", "postgresql+psycopg2://"))
    roads = gpd.read_postgis("SELECT name, highway, is_bridge, width_m, geom FROM roads", eng, geom_col="geom")
    streams = gpd.read_postgis("SELECT geom FROM streams", eng, geom_col="geom")
    dem, origin, pixel = read_dem(dsn)
    print(f"DEM {dem.shape[1]} x {dem.shape[0]} cells | roads {len(roads)} | stream lines {len(streams)}")
    return World(dem, origin, pixel, roads, streams)
