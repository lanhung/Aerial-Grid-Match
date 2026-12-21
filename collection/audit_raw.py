"""Read every block of every full-resolution source. Cache result per digest."""

import fcntl
import hashlib
import time
from pathlib import Path

import rasterio
from catalog import load, save

with open("work/audit.lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assets = [n for r in load("work/selected.json") for n in r["sources"].values()]
    out = Path("metadata/full_decode.json")
    good = load(out) if out.exists() else {}
    with rasterio.Env(GDAL_CACHEMAX=150 * 1024**2):
        for _ in range(300):
            for n in assets:
                fp = Path("raw/" + n + ".tif")
                if not fp.exists():
                    continue
                m = load("metadata/" + n + ".asset.json")
                if not m.get("sha256") or (
                    n in good
                    and good[n]["sha256"] == m["sha256"]
                    and good[n]["mtime"] == fp.stat().st_mtime_ns
                ):
                    continue
                with fp.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                assert digest == m["sha256"] and m["bytes"] == fp.stat().st_size
                p = load("metadata/" + n + ".json")["properties"]
                with rasterio.open(fp) as ds:
                    assert (
                        ds.count == 4
                        and list(ds.shape) == p["proj:shape"]
                        and ds.crs.to_epsg() == 26915
                    )
                    assert all(
                        abs(a - b) < 0.001 for a, b in zip(ds.transform, p["proj:transform"])
                    )
                    pixels = 0
                    for _, window in ds.block_windows(1):
                        arr = ds.read(window=window)
                        assert arr.shape[0] == 4
                        pixels += arr.size // 4
                    assert pixels == ds.width * ds.height
                good[n] = {"sha256": digest, "pixels": pixels, "mtime": fp.stat().st_mtime_ns}
                save(out.with_suffix(".tmp"), good)
                out.with_suffix(".tmp").replace(out)
                print(len(good), n, flush=True)
            if set(assets) == set(good):
                print("DONE")
                break
            time.sleep(30)
