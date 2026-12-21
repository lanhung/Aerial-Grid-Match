"""Generate search hints only from © OpenStreetMap contributors, ODbL. No gold labels."""

from collections import defaultdict

import numpy as np
import osmium
import shapely
from pyproj import Transformer
from shapely.geometry import LineString

T = Transformer.from_crs(4326, 26915, always_xy=True)
roads = {"unclassified", "residential", "tertiary", "secondary", "living_street"}
edges = defaultdict(int)
pts = {}
bridges = []
rivers = []
classes = []
proc = (
    osmium.FileProcessor("support/iowa.osm.pbf")
    .with_locations("flex_mem")
    .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
    .with_filter(osmium.filter.KeyFilter("waterway", "highway"))
)
for w in proc:
    hw = w.tags.get("highway")
    wat = w.tags.get("waterway")
    if hw not in roads and wat not in ("river", "stream"):
        continue
    try:
        pairs = [(p.lon, p.lat) for p in w.nodes]
    except osmium.InvalidLocationError:
        continue
    if len(pairs) < 2:
        continue
    if hw in roads:
        if w.tags.get("access") in ("private", "no") or w.tags.get("tunnel") == "yes":
            continue
        if w.tags.get("bridge") in ("yes", "viaduct", "bridge"):
            bridges.append(pairs)
        for j, p in enumerate(w.nodes):
            if j == 0 or j == len(pairs) - 1 or edges.get(p.ref):
                edges[p.ref] += 1 if j in (0, len(pairs) - 1) else 2
                pts[p.ref] = pairs[j]
            else:
                edges[p.ref] = 2
    elif w.tags.get("intermittent") != "yes":
        rivers.append(pairs)
        classes.append(wat)
print(len(bridges), len(rivers), len(pts), flush=True)


def project(lines):
    counts = [len(x) for x in lines]
    flat = np.concatenate([np.asarray(x) for x in lines])
    flat = np.stack(T.transform(*flat.T), axis=1)
    return np.split(flat, np.cumsum(counts)[:-1])


rivers = project(rivers)
tree = shapely.STRtree([LineString(l) for l in rivers])
data = []
for b in project(bridges):
    line = LineString(b)
    if not (9 < line.length < 220):
        continue
    near = tree.query(line, predicate="dwithin", distance=10)
    if not len(near):
        continue
    p = line.interpolate(0.5, normalized=True)
    data.append((p.x, p.y, 2, min(110, line.length) + 30 * ("river" in [classes[i] for i in near])))
for i, river in enumerate(rivers):
    if len(river) < 4:
        continue
    seg = np.linalg.norm(np.diff(river, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] < 180:
        continue
    d = np.arange(85, s[-1] - 85, 70)

    def xy(a, chainage=s, points=river):
        return np.column_stack([np.interp(a, chainage, z) for z in points.T])

    bend = 170 - np.linalg.norm(xy(d + 85) - xy(d - 85), axis=1)
    for (x, y), score in zip(xy(d), bend):
        if score >= 6:
            data.append((x, y, 1, min(140, score) + (classes[i] == "river") * 50))
rd = [(*xy, edges[n]) for n, xy in pts.items() if edges[n] >= 3]
a, b, k = np.array(rd).T
for x, y, z in zip(*T.transform(a, b), k):
    data.append((x, y, 0, 10 * min(5, z)))
a = np.array(data)
print("counts", np.bincount(a[:, 2].astype(int)))
np.save("work/hints.npy", a)
