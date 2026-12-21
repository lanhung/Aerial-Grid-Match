import itertools
import math
import random
import secrets
from collections import Counter
from pathlib import Path

from catalog import load, save


def key(s):
    return (s["x"], s["y"])


def prepare(rows, split):
    rows = [r for r in rows if r["split"] == split]
    ct = (
        {"bridge": 33, "road": 35, "river": 32}
        if split == "dev"
        else {"bridge": 82, "road": 88, "river": 80}
    )
    cells = [
        dict(z, block=r["block"], split=split, sources=r["sources"])
        for r in rows
        for z in r["cells"]
    ]
    picked = []
    used = set()

    def add(z):
        assert key(z) not in used
        used.add(key(z))
        picked.append(z)

    for name, n in ct.items():
        options = [z for z in cells if z["scene_hint"] == name and key(z) not in used]
        options.sort(key=lambda z: -z["score"])
        q = Counter()
        for _ in range(n):
            z = max(options, key=lambda z: z["score"] - q[z["block"]] * 5)
            q[z["block"]] += 1
            add(z)
            options.remove(z)
    extra = []
    rng = random.SystemRandom()
    rng.shuffle(picked)
    for z in picked:
        z["id"] = secrets.token_hex(8)
        cells_order = ["NW", "NE", "SW", "SE"]
        rng.shuffle(cells_order)
        z["ref_order"] = dict(zip("ABCD", cells_order))
        z["true_quad"] = ("N" if z["cy"] - z["y"] >= 500 else "S") + (
            "E" if z["cx"] - z["x"] >= 500 else "W"
        )
        z["true_option"] = next(k for k, v in z["ref_order"].items() if v == z["true_quad"])
        assert 180 <= z["cx"] % 500 <= 320 and 180 <= z["cy"] % 500 <= 320
        z["annotation"] = None
        z["policy_label"] = None
        z["caption"] = None
        z["crop_bbox_m"] = [z["cx"] - 180, z["cy"] - 180, z["cx"] + 180, z["cy"] + 180]
    # Additional held-out candidate sets. No coordinates from other groups.
    for scene, n in zip(["river", "road", "bridge"], [4, 4, 2] if split == "dev" else [10, 10, 5]):
        for z in [z for z in picked if z["scene_hint"] == scene][:n]:
            choices = [o for o in cells if key(o) not in used and o["block"] != z["block"]]
            d = max(choices, key=lambda o: (o["scene_hint"] == scene, o["score"]))
            used.add(key(d))
            extra.append(
                {
                    "id": z["id"],
                    "x": d["x"],
                    "y": d["y"],
                    "block": d["block"],
                    "split": split,
                    "source": d["sources"]["2019"],
                    "scene_hint": d["scene_hint"],
                    "ref_order": z["ref_order"],
                }
            )
    print(
        split,
        Counter(z["scene_hint"] for z in picked),
        Counter(z["true_option"] for z in picked),
        len(extra),
    )
    return picked, extra


if Path("metadata/dev_inventory.json").exists():
    raise FileExistsError("Use a new working directory to avoid replacing randomized IDs.")
rows = load("work/selected.json")
sets = [prepare(rows, s) for s in ["dev", "test"]]
main = [r for a, _ in sets for r in a]
other = [r for _, b in sets for r in b]
assert len({key(z) for z in main + other}) == 385
assert len({z["id"] for z in main}) == 350
assert len({k for r in rows for k in r["sources"].values()}) == len(rows) * 2


def footprint(r):
    a, b = [
        load("metadata/" + k + ".json")["properties"]["proj:bbox"] for k in r["sources"].values()
    ]
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def gap(a, b):
    return math.hypot(max(0, a[0] - b[2], b[0] - a[2]), max(0, a[1] - b[3], b[1] - a[3]))


gaps = [
    (gap(footprint(r), footprint(q)), r["split"] != q["split"])
    for r, q in itertools.combinations(rows, 2)
]
assert min(z[0] for z in gaps) > 0
summary = {
    "min_source_gap_m": min(z[0] for z in gaps),
    "min_dev_test_gap_m": min(g for g, v in gaps if v),
}
print(summary)
save("metadata/separation.json", summary)
for split in ["dev", "test"]:
    save("metadata/" + split + "_inventory.json", [s for s in main if s["split"] == split])
    save("metadata/" + split + "_absent.json", [s for s in other if s["split"] == split])
