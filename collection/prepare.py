"""Cut anonymous potential queries and 4 references. No human annotations or outcome labels."""

import fcntl
import hashlib
import time
from collections import defaultdict
from contextlib import ExitStack

import numpy as np
import rasterio
from catalog import Path, load, save
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

offsets = {"NW": (0, 500), "NE": (500, 500), "SW": (0, 0), "SE": (500, 0)}


def write(ds, bbox, out, width):
    x, y, r, t = bbox
    assert (
        x >= ds.bounds.left
        and r <= ds.bounds.right
        and y >= ds.bounds.bottom
        and t <= ds.bounds.top
    )
    win = from_bounds(*bbox, transform=ds.transform)
    arr = ds.read(
        [1, 2, 3], window=win, out_shape=(3, width, width), resampling=Resampling.bilinear
    ).transpose((1, 2, 0))
    assert arr.shape == (width, width, 3)
    v = float(np.mean(np.all(arr == 0, axis=2)))
    avg = np.mean(arr, axis=2)
    std = float(avg.std())
    im = Image.fromarray(arr)
    im.save(out.with_suffix(".tmp"), format="JPEG", quality=93, subsampling=0, optimize=True)
    out.with_suffix(".tmp").replace(out)
    return {
        "file": str(out),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "width": width,
        "source_window": [win.col_off, win.row_off, win.width, win.height],
        "source": Path(ds.name).stem,
        "extent_m": bbox,
        "black_fraction": round(v, 6),
        "gray_std": round(std, 2),
        "flag": (v > 0.01 or std < 8.0),
    }


def cut(row, ds, extra=False):
    path = Path("derived") / row["split"] / ("absent" if extra else "main") / row["id"]
    path.mkdir(parents=True, exist_ok=True)
    records = []
    if not extra:
        records.append(write(ds["2021"], row["crop_bbox_m"], path / "query.jpg", 576))
    for k, q in row["ref_order"].items():
        u, v = offsets[q]
        x = row["x"] + u
        y = row["y"] + v
        records.append(write(ds["2019"], [x, y, x + 500, y + 500], path / (k + ".jpg"), 800))
    return records


def block(b, rows):
    out = Path("metadata") / (b["block"] + "_images.json")
    if out.exists():
        return True
    src = {yr: Path("raw") / (n + ".tif") for yr, n in b["sources"].items()}
    for p in src.values():
        if not p.exists():
            return False
        m = load("metadata/" + p.stem + ".asset.json")
        if not m.get("sha256"):
            return False
        assert m["bytes"] == p.stat().st_size
    records = []
    with ExitStack() as stack:
        ds = {yr: stack.enter_context(rasterio.open(p)) for yr, p in src.items()}
        for geofile in ds.values():
            assert (
                geofile.crs.to_epsg() == 26915
                and geofile.count == 4
                and geofile.dtypes[0] == "uint8"
            )
        for s, extra in rows:
            records.extend(cut(s, ds, extra))
    save(out, records)
    print(
        b["block"],
        len(records),
        "images",
        sum(z["flag"] for z in records),
        "need checking",
        flush=True,
    )
    return True


if __name__ == "__main__":
    with open("work/prepare.lock", "w") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        blocks = load("work/selected.json")
        rows = defaultdict(list)
        for split in ("dev", "test"):
            for part in ["inventory", "absent"]:
                for s in load("metadata/" + split + "_" + part + ".json"):
                    rows[s["block"]].append((s, part == "absent"))
        with rasterio.Env(GDAL_CACHEMAX=256 * 1024**2):
            for _ in range(480):
                ready = [block(b, rows[b["block"]]) for b in blocks]
                if all(ready):
                    break
                time.sleep(20)
            else:
                raise TimeoutError("missing sources")
        print("DONE")
