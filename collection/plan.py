"""Rank parent cells with public map hints. Keep development and blind areas disjoint."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pyproj import Transformer

T = Transformer.from_crs(26915, 4326, always_xy=True)
T2 = Transformer.from_crs(4326, 26915, always_xy=True)
# New collections must supply their own disjoint sampling windows in longitude/latitude.
windows = json.loads(Path("windows.json").read_text(encoding="utf8"))


def region(e, n):
    zones = [
        k
        for k in ("dev", "test")
        if windows[k][0] < e < windows[k][2] and windows[k][1] < n < windows[k][3]
    ]
    if len(zones) > 1:
        raise ValueError("Use disjoint windows")
    return zones[0] if zones else None


def group():
    a = np.load("work/hints.npy")
    x, y, k, w = a.T
    cx = np.floor(x / 500) * 500 + 250
    cy = np.floor(y / 500) * 500 + 250
    dx = np.clip(np.rint(x - cx), -68, 68)
    dy = np.clip(np.rint(y - cy), -68, 68)
    off = np.maximum(abs(cx + dx - x), abs(cy + dy - y))
    ok = np.flatnonzero(off < 146)
    bysite = defaultdict(dict)
    for j in ok:
        p = (int(x[j] // 1000) * 1000, int(y[j] // 1000) * 1000)
        which = ["road", "river", "bridge"][int(k[j])]
        val = w[j] - off[j] * 0.27
        if which not in bysite[p] or val > bysite[p][which]["score"]:
            bysite[p][which] = {
                "x": p[0],
                "y": p[1],
                "cx": int(cx[j] + dx[j]),
                "cy": int(cy[j] + dy[j]),
                "scene_hint": which,
                "score": round(float(val), 1),
            }
    vx, vy = np.array(list(bysite.keys())).T
    lon, lat = T.transform(vx + 500, vy + 500)
    tiles = defaultdict(dict)
    for p, e, n in zip(bysite, lon, lat):
        if not region(e, n):
            continue
        key = (math.floor(e * 16) / 16, math.floor(n * 16) / 16)
        if region(key[0] + 0.03125, key[1] + 0.03125) != region(e, n):
            continue
        tiles[key][p] = bysite[p]
    return tiles


def rank(tiles):
    ranks = []
    for (u, v), ps in tiles.items():
        corners = [T2.transform(a, b) for a in (u, u + 0.0625) for b in (v, v + 0.0625)]
        lx, ly = np.min(corners, axis=0) - 260
        rx, ry = np.max(corners, axis=0) + 260
        ps = {p: z for p, z in ps.items() if lx < p[0] < rx - 1000 and ly < p[1] < ry - 1000}
        rows = []
        used = set()
        for kind in ["bridge", "road", "river"]:
            choices = [z[kind] for p, z in ps.items() if kind in z and p not in used]
            choices.sort(key=lambda x: x["score"], reverse=True)
            take = choices[: (7 if kind == "bridge" else 8)]
            rows += take
            used.update((x["x"], x["y"]) for x in take)
        ct = Counter(r["scene_hint"] for r in rows)
        score = (
            4 * min(ct["bridge"], 5)
            + 2 * min(ct["river"], 6)
            + 2 * min(ct["road"], 6)
            + sum(r["score"] for r in rows) / 120
        )
        if min(ct["road"], ct["river"]) >= 3 and ct["bridge"] >= 2:
            ranks.append(
                {
                    "split": region(u + 0.03125, v + 0.03125),
                    "lon": u + 0.03125,
                    "lat": v + 0.03125,
                    "score": score,
                    "counts": dict(ct),
                    "cells": [s for z in ps.values() for s in z.values()],
                }
            )
    return sorted(ranks, key=lambda t: -t["score"])


if __name__ == "__main__":
    ranks = rank(group())
    chosen = []
    for split in ["dev", "test"]:
        group_ct = Counter()
        d = []
        for a in ranks:
            if a["split"] != split:
                continue
            if any(
                math.hypot((a["lon"] - b["lon"]) * 82, (a["lat"] - b["lat"]) * 111) < 9
                for b in chosen
            ):
                continue
            chosen.append(a)
            d.append(a)
            if len(d) <= 20:
                group_ct.update(a["counts"])
        print(split, len(d), group_ct, [list(x["counts"].values()) for x in d[:23]])
    Path("work/ranks.json").write_text(json.dumps(chosen))
