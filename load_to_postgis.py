"""Load your project data into PostgreSQL / PostGIS.

Tables created (EPSG:4326):
    roads, bridges, streams   <- from osm_data.gpkg
    roi                       <- from the buffered boundary shapefile
    dem_raw                   <- the DEM GeoTIFF, stored as 256x256 raster tiles

Usage (from the folder that holds your files):
    pip install geopandas sqlalchemy geoalchemy2 psycopg2-binary
    python load_to_postgis.py

Different file names or password:
    python load_to_postgis.py --gpkg osm_data.gpkg --dem islamabad_dem_buffered.tif \
        --roi islamabad_roi_buffered.shp \
        --dsn postgresql://postgres:YOURPASSWORD@localhost:5432/flooddb

You must create the database first (once):  createdb flooddb   (or pgAdmin -> Create database)
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
from urllib.parse import urlparse, unquote

import geopandas as gpd
import psycopg2
from sqlalchemy import create_engine, text

DEFAULT_DSN = "postgresql://postgres:postgres@localhost:5432/flooddb"


def find_tool(name):
    """Find raster2pgsql / psql, also in the usual Windows install folders."""
    path = shutil.which(name)
    if path:
        return path
    patterns = [
        rf"C:\Program Files\PostgreSQL\*\bin\{name}.exe",
        rf"C:\Program Files\PostgreSQL\*\bin\postgisgui\{name}.exe",
        rf"C:\Program Files\PostGIS*\bin\{name}.exe",
        rf"C:\OSGeo4W*\bin\{name}.exe",
        f"/usr/lib/postgresql/*/bin/{name}",
        f"/opt/homebrew/bin/{name}",
        f"/usr/local/bin/{name}",
    ]
    for p in patterns:
        hits = sorted(glob.glob(p), reverse=True)
        if hits:
            return hits[0]
    return None


def load_vectors(engine, gpkg, roi_path):
    layers = set(gpd.list_layers(gpkg)["name"])
    for name in ("roads", "bridges", "streams"):
        if name not in layers:
            print(f"  skipped {name}: not in {gpkg}")
            continue
        gdf = gpd.read_file(gpkg, layer=name).to_crs(4326).rename_geometry("geom")
        gdf.to_postgis(name, engine, if_exists="replace", index=False)
        with engine.begin() as c:
            c.execute(text(f"CREATE INDEX {name}_geom_idx ON {name} USING GIST (geom)"))
        print(f"  {name}: {len(gdf)} rows")
    if roi_path:
        roi = gpd.read_file(roi_path).to_crs(4326).rename_geometry("geom")
        roi[["geom"]].to_postgis("roi", engine, if_exists="replace", index=False)
        with engine.begin() as c:
            c.execute(text("CREATE INDEX roi_geom_idx ON roi USING GIST (geom)"))
        print(f"  roi: {len(roi)} polygon(s)")


def load_dem(dsn, tif):
    u = urlparse(dsn)
    r2p, psql = find_tool("raster2pgsql"), find_tool("psql")
    if not r2p or not psql:
        sys.exit("Could not find raster2pgsql / psql. Add your PostgreSQL 'bin' folder to PATH "
                 "(Windows: C:\\Program Files\\PostgreSQL\\16\\bin) and run again.")
    env = dict(os.environ, PGPASSWORD=unquote(u.password or ""))
    r = subprocess.Popen([r2p, "-s", "4326", "-I", "-C", "-M", "-d", "-t", "256x256", tif, "public.dem_raw"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p = subprocess.run([psql, "-q", "-h", u.hostname or "localhost", "-p", str(u.port or 5432),
                        "-U", unquote(u.username or "postgres"), "-d", u.path.lstrip("/"),
                        "-v", "ON_ERROR_STOP=1"],
                       stdin=r.stdout, env=env, capture_output=True, text=True)
    r.stdout.close()
    r.wait()
    if r.returncode or p.returncode:
        sys.exit("DEM load failed:\n" + r.stderr.read().decode(errors="replace") + p.stderr)
    print("  dem_raw: loaded")


def summary(dsn):
    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        for t in ("roads", "bridges", "streams", "roi"):
            try:
                cur.execute(f"SELECT count(*) FROM {t}")
                print(f"  {t:8} {cur.fetchone()[0]:>8} rows")
            except psycopg2.Error:
                conn.rollback()
        try:
            cur.execute("""SELECT count(*), min((ST_SummaryStats(rast)).min),
                                  max((ST_SummaryStats(rast)).max) FROM dem_raw""")
            n, lo, hi = cur.fetchone()
            print(f"  dem_raw  {n:>8} tiles, elevation {lo:.0f} to {hi:.0f} m")
        except psycopg2.Error:
            conn.rollback()


def main(gpkg="osm_data.gpkg", dem="islamabad_dem_buffered.tif",
         roi="islamabad_roi_buffered.shp", dsn=DEFAULT_DSN):
    """In a notebook:  main(gpkg=..., dem=..., roi=..., dsn=...)   In a terminal: see top of file."""
    for label, path in (("gpkg", gpkg), ("dem", dem)):
        if not os.path.exists(path):
            sys.exit(f"File not found ({label}): {path}")
    if roi and not os.path.exists(roi):
        print(f"  note: {roi} not found, skipping the roi table")
        roi = None
    engine = create_engine(dsn.replace("postgresql://", "postgresql+psycopg2://"))
    with engine.begin() as c:
        c.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
        c.execute(text("CREATE EXTENSION IF NOT EXISTS postgis_raster"))
    print("Loading vectors...")
    load_vectors(engine, gpkg, roi)
    print("Loading DEM (can take a minute)...")
    load_dem(dsn, dem)
    print("\nIn the database now:")
    summary(dsn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpkg", default="osm_data.gpkg")
    ap.add_argument("--dem", default="islamabad_dem_buffered.tif")
    ap.add_argument("--roi", default="islamabad_roi_buffered.shp")
    ap.add_argument("--dsn", default=DEFAULT_DSN)
    a = ap.parse_args()
    main(a.gpkg, a.dem, a.roi, a.dsn)
