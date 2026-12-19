"""Flask API + map page.

Run:  python app.py      then open http://localhost:5000
"""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

import data
from engine import RULES, SCENARIOS

FLOOD_OPACITY = (0.60, 0.70)   # flood overlay opacity: shallow, deep  (lower = more see-through)

app = Flask(__name__)
world = None


def W():
    global world
    if world is None:
        world = data.load_world()
    return world


def rise_arg():
    return round(float(request.args.get("rise", 1.5)), 2)


def point(prefix):
    return float(request.args[f"{prefix}_lon"]), float(request.args[f"{prefix}_lat"])


@app.errorhandler(KeyError)
@app.errorhandler(ValueError)
def bad(e):
    return jsonify(error=f"bad request: {e}"), 400


@app.get("/")
def home():
    return render_template("index.html")


# ---- dummy data API (what the project asked for) ---------------------------------------------
@app.get("/api/dummy/flood-data")
def dummy_flood():
    return jsonify(SCENARIOS.to_dict("records"))


@app.get("/api/dummy/vehicles")
def dummy_vehicles():
    return jsonify(RULES.reset_index().to_dict("records"))


PLACES = pd.DataFrame([
    ("I-8 Markaz", 33.6661, 73.0746), ("I-9", 33.6560, 73.0550), ("I-10", 33.6446, 73.0343),
    ("E-11", 33.7040, 72.9800), ("F-6 Super Market", 33.7294, 73.0786), ("F-7 Jinnah Super", 33.7215, 73.0560),
    ("F-8", 33.7118, 73.0390), ("F-10", 33.6960, 73.0100), ("G-6 Aabpara", 33.7099, 73.0830),
    ("G-9 Markaz", 33.6886, 73.0360), ("G-11", 33.6690, 72.9910), ("H-8", 33.6825, 73.0550),
    ("Blue Area", 33.7104, 73.0630), ("PIMS Hospital", 33.7054, 73.0498), ("Zero Point", 33.6938, 73.0690),
    ("Faizabad", 33.6590, 73.0830), ("Chandni Chowk (Rawalpindi)", 33.6370, 73.0720),
    ("Committee Chowk (Rawalpindi)", 33.6100, 73.0640), ("Saddar (Rawalpindi)", 33.5980, 73.0480),
    ("Raja Bazaar (Rawalpindi)", 33.6070, 73.0540),
], columns=["place", "lat", "lon"])


@app.get("/api/dummy/places")
def dummy_places():
    return jsonify(PLACES.to_dict("records"))


# ---- real calculations ---------------------------------------------------------------------
@app.get("/api/info")
def info():
    w = W()
    west, south, east, north = w.bounds
    return jsonify(bounds=[south, west, north, east], rows=w.h, cols=w.w,
                   elevation_min=round(float(w.dem.min())), elevation_max=round(float(w.dem.max())),
                   roads=len(w.roads), stream_seed_cells=int(len(w.seeds)))


@app.get("/api/flood")
def flood():
    return jsonify(W().summary(rise_arg()))


@app.get("/api/flood.png")
def flood_png():
    """Flood depth as a transparent picture for the map (matplotlib colormap)."""
    depth, _ = W().flood(rise_arg())
    s = int(np.ceil(max(depth.shape) / 1500))
    d = depth[::s, ::s]
    # glassy white: 60% opaque in shallow water, 70% where it is deeper
    rgba = np.ones(d.shape + (4,), dtype=float)
    rgba[..., 3] = np.where(d > 0, FLOOD_OPACITY[0] + (FLOOD_OPACITY[1] - FLOOD_OPACITY[0]) * np.clip(d / 4, 0, 1), 0.0)
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


@app.get("/api/blocked")
def blocked():
    """Flooded roads for one vehicle: red = cannot pass, orange = passable but wet."""
    w, v, rise = W(), request.args.get("vehicle", "sedan"), rise_arg()
    t = w.road_table(rise)
    wet = t[t.max_water_m > 0]
    feats = []
    for i, r in wet.iterrows():
        ok = bool(r[f"ok_{v}"])
        feats.append({"type": "Feature",
                      "properties": {"name": r["name"], "depth": round(r.max_water_m, 2),
                                     "width": r.width_m, "status": "wet" if ok else "blocked"},
                      "geometry": w.geoms_ll[i].__geo_interface__})
    return jsonify({"type": "FeatureCollection", "features": feats})


@app.get("/api/route")
def route():
    return jsonify(W().route(point("start"), point("end"), request.args.get("vehicle", "ambulance"), rise_arg()))


@app.get("/api/compare")
def compare():
    res, df = W().compare(point("start"), point("end"), rise_arg())
    return jsonify(routes=res, table=df.where(df.notna(), None).to_dict("records"))


@app.get("/api/chart.png")
def chart():
    """matplotlib bar chart: travel time per vehicle (for the report)."""
    _, df = W().compare(point("start"), point("end"), rise_arg())
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    colors = [RULES.loc[v, "color"] for v in df.vehicle]
    ok = df.found.astype(bool)
    ax.bar(df.vehicle[ok], df.time_min[ok], color=[c for c, k in zip(colors, ok) if k])
    for v in df.vehicle[~ok]:
        ax.bar(v, 0)
        ax.text(v, 0.2, "no route", ha="center", color="crimson", rotation=90, va="bottom")
    ax.set_ylabel("travel time (min)")
    ax.set_title(f"Fastest route by vehicle, water rise {rise_arg()} m")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


if __name__ == "__main__":
    W()
    app.run(port=5000, debug=False)
