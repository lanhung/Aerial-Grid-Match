import collections
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def save(f, value):
    Path(f).write_text(json.dumps(value, indent=2, ensure_ascii=False))


def load(f):
    return json.loads(Path(f).read_text())


api = "https://planetarycomputer.microsoft.com/api/"


def catalog(r):
    x, y = r["lon"], r["lat"]
    out = "metadata/center_" + str(x) + "_" + str(y) + ".json"
    for retry in range(4):
        try:
            if not Path(out).exists():
                res = requests.get(
                    api + "stac/v1/search",
                    params={
                        "collections": "naip",
                        "bbox": f"{x - 0.0002},{y - 0.0002},{x + 0.0002},{y + 0.0002}",
                        "limit": 25,
                    },
                    timeout=22,
                )
                res.raise_for_status()
                items = res.json()["features"]
                items = [
                    z
                    for z in items
                    if z["id"].startswith("ia_m_")
                    and z["properties"]["datetime"][:4] in ("2019", "2021")
                    and z["properties"].get("proj:epsg") == 26915
                    and z["properties"]["gsd"] == 0.6
                ]
                save(out, items)
            items = load(out)
            if len(items) != 2 or len({i["properties"]["datetime"][:4] for i in items}) != 2:
                return None
            match = {}
            for item in items:
                yr = item["properties"]["datetime"][:4]
                match[yr] = item["id"]
                save("metadata/" + item["id"] + ".json", item)
            cells = []
            for s in r["cells"]:
                for a in items:
                    l, b, h, t = a["properties"]["proj:bbox"]
                    if not (l + 3 <= s["x"] <= h - 1003 and b + 3 <= s["y"] <= t - 1003):
                        break
                else:
                    cells.append(s)
            return {"split": r["split"], "sources": match, "score": r["score"], "cells": cells}
        except (requests.RequestException, ValueError, KeyError, OSError) as e:
            print("retry", r["split"], retry, type(e).__name__)
            time.sleep(retry + 1)
    return None


def pick(items):
    groups = []
    for split in ["dev", "test"]:
        group = [r for r in items if r and r["split"] == split]
        for r in group:
            counts = collections.Counter(s["scene_hint"] for s in r["cells"])
            r["rank"] = r["score"] + 4 * min(counts["bridge"], 7)
        group.sort(key=lambda t: -t["rank"])
        print("available", split, len(group))
        target = 35 if split == "dev" else 86
        n = 0
        idx = 0
        while n < target or idx < (6 if split == "dev" else 15):
            if idx >= len(group):
                raise ValueError("Not enough sites. Expand sampling windows in a new run.")
            r = group[idx]
            idx += 1
            r["block"] = f"{split}_{idx:02d}"
            n += sum(s["scene_hint"] == "bridge" for s in r["cells"])
            groups.append(r)
            print(r["block"], len({(s["x"], s["y"]) for s in r["cells"]}), n)
        print("selected", split, idx)
    assert len(groups) <= 28
    save("work/selected.json", groups)


if __name__ == "__main__":
    rows = load("work/ranks.json")
    chosen = [
        r
        for split, n in [("dev", 22), ("test", 48)]
        for r in [a for a in rows if a["split"] == split][:n]
    ]
    with ThreadPoolExecutor(6) as pool:
        items = list(pool.map(catalog, chosen))
    pick(items)
