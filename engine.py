"""Flood model + road graph + A* routing.

NumPy  : DEM grid, flood fill, depth sampling along roads
pandas : vehicle rules table, results tables
A*     : our own implementation (heapq) on the OSM road graph
All thresholds are DUMMY / assumed values for the project.
"""
import heapq
import math

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

UTM = 32643  # UTM zone 43N (Islamabad), metres
MAX_FLOOD_DIST_M = 3000  # water never spreads further than this from a stream (assumed)

# ---- vehicle rules (pandas table) -------------------------------------------------------
RULES = pd.DataFrame([
    # vehicle,   max water depth (m), min road width (m), speed (km/h), map colour
    ("bike",      0.20, 1.5, 30, "#ff9f1c"),
    ("sedan",     0.30, 3.0, 45, "#e63946"),
    ("ambulance", 0.60, 4.0, 55, "#2a9d8f"),
    ("bus",       0.90, 6.0, 40, "#7b2cbf"),
], columns=["vehicle", "max_depth_m", "min_width_m", "speed_kmh", "color"]).set_index("vehicle")

# ---- dummy rainfall scenarios (pandas table) ---------------------------------------------
SCENARIOS = pd.DataFrame([
    ("normal",   10, 0.3),
    ("moderate", 60, 1.5),
    ("heavy",    120, 3.0),
    ("extreme",  220, 6.0),
], columns=["scenario", "rainfall_mm", "water_rise_m"])


# ---- 1. flood extent (NumPy) -------------------------------------------------------------
def local_min3(a):
    """Lowest value in each 3x3 neighbourhood (stream bed is lower than the noisy DSM around it)."""
    p = np.pad(a, 1, mode="edge")
    h, w = a.shape
    return np.min([p[i:i + h, j:j + w] for i in range(3) for j in range(3)], axis=0)


def prepare_hand(dem, seed_idx):
    """For every cell: distance to the nearest stream cell and that stream cell's bed height."""
    mask = np.ones(dem.shape, bool)
    mask.ravel()[seed_idx] = False
    dist, (ri, ci) = ndi.distance_transform_edt(mask, return_indices=True)
    bed = local_min3(dem)
    return dist, bed[ri, ci]


def flood_depth(dem, seed_idx, dist, bed_near, rise, max_dist_cells):
    """A cell floods when it is less than `rise` metres above its NEAREST stream bed, is within
    max_dist of the stream, and is connected to the stream. Returns depth (m) for every cell."""
    level = bed_near + rise
    cand = (dem < level) & (dist <= max_dist_cells)
    lab, _ = ndi.label(cand)
    wet_labels = np.unique(lab.ravel()[seed_idx])
    keep = np.isin(lab, wet_labels[wet_labels > 0])
    return np.where(keep, level - dem, 0.0)


# ---- 2. world: DEM + roads + streams, graph, sampling points ---------------------------------
class World:
    def __init__(self, dem, origin, pixel, roads, streams):
        self.dem = dem
        self.h, self.w = dem.shape
        self.x0, self.y0 = origin           # lon / lat of the top-left corner
        self.px, self.py = pixel            # degrees per cell (both positive)
        self.cell_m = float(self.py * 111_320)  # approx metres per cell (north-south)
        self._flood_cache = {}
        self._build_streams(streams)
        self._build_roads(roads)

    # lon/lat -> flat cell index (-1 if outside the DEM)
    def cell_index(self, lon, lat):
        c = np.floor((lon - self.x0) / self.px).astype(int)
        r = np.floor((self.y0 - lat) / self.py).astype(int)
        ok = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        return np.where(ok, r * self.w + c, -1)

    def _densify(self, geoms_utm, step):
        """Points every ~step metres along every line. Returns (edge_id per point, lon, lat)."""
        lengths = shapely.length(geoms_utm)
        n = np.maximum(2, np.ceil(lengths / step).astype(int) + 1)
        edge_id = np.repeat(np.arange(len(geoms_utm)), n)
        frac = np.concatenate([np.linspace(0, 1, k) for k in n])
        pts = shapely.line_interpolate_point(geoms_utm[edge_id], frac, normalized=True)
        xy = shapely.get_coordinates(pts)
        lon, lat = Transformer.from_crs(UTM, 4326, always_xy=True).transform(xy[:, 0], xy[:, 1])
        return edge_id, np.asarray(lon), np.asarray(lat), n

    def _build_streams(self, streams):
        g = streams.to_crs(UTM).geometry
        g = g[g.geom_type.isin(["LineString", "MultiLineString"])]
        lines = np.array([ls for geom in g for ls in
                          (geom.geoms if geom.geom_type == "MultiLineString" else [geom])], dtype=object)
        self.seeds = np.array([], int)
        self.dist = self.bed_near = None
        if len(lines) == 0:
            return
        _, lon, lat, _ = self._densify(lines, self.cell_m / 2)
        idx = self.cell_index(lon, lat)
        self.seeds = np.unique(idx[idx >= 0])
        if len(self.seeds):
            self.dist, self.bed_near = prepare_hand(self.dem, self.seeds)

    def _build_roads(self, roads):
        r = roads.reset_index(drop=True).copy()
        r = r[r.geometry.geom_type == "LineString"].reset_index(drop=True)
        ru = r.to_crs(UTM)
        geoms = ru.geometry.values
        self.roads = pd.DataFrame({
            "name": r["name"].fillna("").values, "highway": r["highway"].values,
            "is_bridge": r["is_bridge"].fillna(False).astype(bool).values,
            "width_m": r["width_m"].astype(float).values,
            "length_m": shapely.length(geoms),
        })
        self.geoms_ll = r.geometry.values          # lon/lat lines, for map output
        # graph nodes = line end points
        start = shapely.get_coordinates(shapely.get_point(geoms, 0))
        end = shapely.get_coordinates(shapely.get_point(geoms, -1))
        key = pd.DataFrame(np.round(np.vstack([start, end]), 1), columns=["x", "y"])
        node_id, uniq = pd.factorize(pd.MultiIndex.from_frame(key))
        m = len(geoms)
        self.eu, self.ev = node_id[:m], node_id[m:]
        self.node_xy = np.array(uniq.to_list())     # metres (UTM)
        self.n_nodes = len(self.node_xy)
        self.adj = [[] for _ in range(self.n_nodes)]
        for e, (u, v) in enumerate(zip(self.eu, self.ev)):
            self.adj[u].append((v, e))
            self.adj[v].append((u, e))
        # sample points along each road for water depth
        eid, lon, lat, n = self._densify(geoms, self.cell_m / 1.5)
        self.samp_cell = self.cell_index(lon, lat)
        self.samp_start = np.concatenate([[0], np.cumsum(n)[:-1]])
        self.bounds = (float(self.x0), float(self.y0 - self.h * self.py),
                       float(self.x0 + self.w * self.px), float(self.y0))  # west, south, east, north

    # ---- flood for one scenario -----------------------------------------------------------
    def flood(self, rise):
        key = round(float(rise), 2)
        if key not in self._flood_cache:
            if self.dist is None:
                depth = np.zeros(self.dem.shape)
            else:
                depth = flood_depth(self.dem, self.seeds, self.dist, self.bed_near, key,
                                    MAX_FLOOD_DIST_M / self.cell_m)
            cells = np.where(self.samp_cell >= 0, depth.ravel()[self.samp_cell.clip(0)], 0.0)
            cells = np.where(self.samp_cell >= 0, cells, 0.0)
            edge_depth = np.maximum.reduceat(cells, self.samp_start)
            edge_depth = np.where(self.roads["is_bridge"].values, 0.0, edge_depth)  # bridges stay dry
            if len(self._flood_cache) > 6:
                self._flood_cache.pop(next(iter(self._flood_cache)))
            self._flood_cache[key] = (depth, edge_depth)
        return self._flood_cache[key]

    # ---- road table (pandas) with passability per vehicle ---------------------------------------
    def road_table(self, rise):
        _, ed = self.flood(rise)
        t = self.roads.copy()
        t["max_water_m"] = ed
        for v, row in RULES.iterrows():
            t[f"ok_{v}"] = (t["width_m"] >= row.min_width_m) & (t["max_water_m"] <= row.max_depth_m)
        return t

    # ---- A* ---------------------------------------------------------------------------------
    def nearest_node(self, lon, lat, usable):
        x, y = Transformer.from_crs(4326, UTM, always_xy=True).transform(lon, lat)
        nodes = np.unique(np.concatenate([self.eu[usable], self.ev[usable]]))
        if len(nodes) == 0:
            return None
        d, i = cKDTree(self.node_xy[nodes]).query([x, y])
        return int(nodes[i]), float(d)

    def route(self, start, end, vehicle, rise):
        """start / end = (lon, lat). Fastest route in minutes for this vehicle."""
        rule = RULES.loc[vehicle]
        table = self.road_table(rise)
        usable = table[f"ok_{vehicle}"].values
        a = self.nearest_node(*start, usable)
        b = self.nearest_node(*end, usable)
        if a is None or b is None:
            return {"vehicle": vehicle, "found": False, "reason": "no road is usable by this vehicle"}
        s, t = a[0], b[0]
        m_per_min = rule.speed_kmh * 1000 / 60
        # minutes per edge: length / speed, slower when wading through water
        cost = (table.length_m / m_per_min * (1 + 2 * table.max_water_m / rule.max_depth_m)).values.tolist()
        ok = usable.tolist()
        xy = self.node_xy
        tx, ty = xy[t]

        def h(n):  # straight-line time at full speed never overestimates
            return math.hypot(xy[n][0] - tx, xy[n][1] - ty) / m_per_min

        heap = [(h(s), 0.0, s)]
        best, parent, explored = {s: 0.0}, {}, 0
        while heap:
            _, g, n = heapq.heappop(heap)
            if g > best.get(n, 1e18):
                continue
            explored += 1
            if n == t:
                break
            for nb, e in self.adj[n]:
                if not ok[e]:
                    continue
                ng = g + cost[e]
                if ng < best.get(nb, 1e18):
                    best[nb] = ng
                    parent[nb] = (n, e)
                    heapq.heappush(heap, (ng + h(nb), ng, nb))
        else:
            return {"vehicle": vehicle, "found": False, "nodes_explored": explored,
                    "reason": "no passable road connects the two points"}
        # rebuild path
        edges, node = [], t
        while node != s:
            node, e = parent[node][0], parent[node][1]
            edges.append(e)
        edges.reverse()
        coords, cur = [], s
        for e in edges:
            c = list(self.geoms_ll[e].coords)
            if self.eu[e] != cur:
                c.reverse()
            coords.extend(c if not coords else c[1:])
            cur = self.ev[e] if self.eu[e] == cur else self.eu[e]
        sel = table.iloc[edges] if edges else table.iloc[[]]
        return {"vehicle": vehicle, "found": True,
                "distance_km": round(float(sel.length_m.sum()) / 1000, 2),
                "time_min": round(best[t], 1),
                "max_water_m": round(float(sel.max_water_m.max()) if len(sel) else 0.0, 2),
                "roads_used": int(len(edges)), "nodes_explored": explored,
                "snap_m": [round(a[1]), round(b[1])],
                "geojson": {"type": "LineString", "coordinates": coords}}

    def compare(self, start, end, rise):
        res = [self.route(start, end, v, rise) for v in RULES.index]
        df = pd.DataFrame([{k: v for k, v in r.items() if k != "geojson"} for r in res])
        return res, df

    def summary(self, rise):
        depth, _ = self.flood(rise)
        wet = depth > 0
        t = self.road_table(rise)
        cell_area = (self.px * 111_320 * math.cos(math.radians(self.y0))) * (self.py * 111_320)
        return {"rise_m": rise, "flooded_cells": int(wet.sum()),
                "flooded_area_km2": round(float(wet.sum()) * cell_area / 1e6, 2),
                "max_depth_m": round(float(depth.max()), 2),
                "flooded_roads": int((t.max_water_m > 0).sum()),
                **{f"blocked_for_{v}": int(((t.max_water_m > r.max_depth_m)).sum())
                   for v, r in RULES.iterrows()}}
