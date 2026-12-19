"""Download roads, bridges and streams from OpenStreetMap inside your Islamabad boundary.

Usage:
    pip install osmnx geopandas pandas shapely pyogrio
    python fetch_osm.py islamabad_roi.shp            # saves osm_data.gpkg
    python fetch_osm.py islamabad_roi.shp --postgis  # also loads into PostGIS (flooddb)
In a notebook / Colab:
    from fetch_osm import main
    main("islamabad_roi.shp")                        # or main("islamabad_roi.shp", postgis=True)

Output layers in osm_data.gpkg: roads, bridges, streams
Road widths are DUMMY values by road type when OSM has no width tag (column width_src says which).
"""
import argparse
import re
import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd

BUFFER_M = 5000  # extra km around the boundary, so Rawalpindi / Nullah Lai is included
UTM = 32643      # UTM zone 43N, good for Islamabad (metres)
ROAD_FILTER = ('["highway"~"motorway|trunk|primary|secondary|tertiary|unclassified|residential'
               '|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link|living_street"]')
WATERWAYS = ["river", "stream", "canal", "drain", "ditch"]

# Dummy road widths in metres, by OSM highway type (assumed, label them in your report)
DUMMY_WIDTH = {
    "motorway": 14, "trunk": 12, "primary": 10, "secondary": 8, "tertiary": 6,
    "unclassified": 4, "residential": 4, "living_street": 3,
}


def first(value):
    """OSM tags can be lists after simplification; keep the first item."""
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def parse_width(value):
    """'7', '7 m', '7.5;6' -> 7.0. Returns NaN when it can't be read."""
    value = first(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    m = re.search(r"\d+(\.\d+)?", str(value))
    return float(m.group()) if m else np.nan


def get_roi(path):
    roi = gpd.read_file(path)
    if roi.crs is None:
        roi = roi.set_crs(4326)
    roi = roi.to_crs(UTM)
    shape = roi.geometry.union_all().buffer(BUFFER_M)
    return gpd.GeoSeries([shape], crs=UTM).to_crs(4326).iloc[0]


def get_roads(polygon):
    G = ox.graph_from_polygon(polygon, custom_filter=ROAD_FILTER, simplify=True, retain_all=True)
    edges = ox.graph_to_gdfs(G, nodes=False).reset_index(drop=True)
    for col in ("highway", "name", "bridge", "tunnel", "width", "lanes", "oneway"):
        if col not in edges.columns:
            edges[col] = None
    edges["highway"] = edges["highway"].map(first)
    edges["name"] = edges["name"].map(first)
    edges["bridge"] = edges["bridge"].map(first)
    edges["tunnel"] = edges["tunnel"].map(first)
    edges["is_bridge"] = edges["bridge"].notna() & (edges["bridge"] != "no")
    edges["is_tunnel"] = edges["tunnel"].notna() & (edges["tunnel"] != "no")
    osm_w = edges["width"].map(parse_width)
    dummy_w = edges["highway"].str.replace("_link", "", regex=False).map(DUMMY_WIDTH).fillna(4)
    edges["width_m"] = osm_w.fillna(dummy_w)
    edges["width_src"] = np.where(osm_w.notna(), "osm", "dummy")
    edges["length_m"] = edges.geometry.to_crs(UTM).length
    keep = ["osmid", "name", "highway", "is_bridge", "is_tunnel", "width_m", "width_src",
            "length_m", "geometry"]
    edges["osmid"] = edges["osmid"].map(lambda v: str(first(v)))
    return edges[keep]


def get_streams(polygon):
    gdf = ox.features_from_polygon(polygon, tags={"waterway": WATERWAYS}).reset_index(drop=True)
    gdf = gdf[gdf.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
    for col in ("name", "waterway"):
        if col not in gdf.columns:
            gdf[col] = None
    return gdf[["name", "waterway", "geometry"]]


DEFAULT_DSN = "postgresql://postgres:postgres@localhost:5432/flooddb"


def main(roi=None, out="osm_data.gpkg", postgis=False, dsn=DEFAULT_DSN):
    """Call from a notebook:  main("islamabad_roi.shp")
    or from a terminal:       python fetch_osm.py islamabad_roi.shp"""
    if roi is None:  # terminal mode
        ap = argparse.ArgumentParser()
        ap.add_argument("roi", help="shapefile of the region of interest")
        ap.add_argument("--out", default=out)
        ap.add_argument("--postgis", action="store_true", help="also load layers into PostGIS")
        ap.add_argument("--dsn", default=dsn)
        a = ap.parse_args()
        roi, out, postgis, dsn = a.roi, a.out, a.postgis, a.dsn

    ox.settings.requests_timeout = 600
    ox.settings.use_cache = True
    polygon = get_roi(roi)

    print("Downloading roads (this can take several minutes)...")
    roads = get_roads(polygon)
    bridges = roads[roads["is_bridge"]].copy()
    print("Downloading streams...")
    streams = get_streams(polygon)

    roads.to_file(out, layer="roads", driver="GPKG")
    bridges.to_file(out, layer="bridges", driver="GPKG")
    streams.to_file(out, layer="streams", driver="GPKG")

    print(f"\nroads:   {len(roads):>7}  ({(roads.width_src == 'osm').sum()} with real width, "
          f"{(roads.width_src == 'dummy').sum()} dummy)")
    print(f"bridges: {len(bridges):>7}")
    print(f"streams: {len(streams):>7}")
    print(roads.groupby("highway").size().sort_values(ascending=False).to_string())
    print(f"\nSaved to {out}")

    if postgis:
        from sqlalchemy import create_engine, text
        eng = create_engine(dsn.replace("postgresql://", "postgresql+psycopg2://"))
        with eng.begin() as c:
            c.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
        for name, g in (("roads", roads), ("bridges", bridges), ("streams", streams)):
            g.to_postgis(name, eng, if_exists="replace", index=False)
            with eng.begin() as c:
                c.execute(text(f"CREATE INDEX IF NOT EXISTS {name}_geom_idx ON {name} USING GIST (geometry)"))
        print("Loaded roads, bridges, streams into PostGIS.")


if __name__ == "__main__":
    main()
