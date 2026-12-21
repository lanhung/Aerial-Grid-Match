"""Resumable retrieval of the original NAIP COGs. Private SAS only in process memory."""

import base64
import datetime
import fcntl
import hashlib
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import rasterio
import requests
from catalog import api, load, save

thread = threading.local()
lock = threading.Lock()
auth = ["", 0]
start = time.monotonic()
CHUNK = 4194304


def sign():
    with lock:
        if auth[1] < time.monotonic():
            token = requests.get(api + "sas/v1/token/naip", timeout=15).json()["token"]
            auth[:] = [token, time.monotonic() + 1300]
        return auth[0]


def atomic(path, data):
    tmp = Path(str(path) + ".tmp")
    save(tmp, data)
    tmp.replace(path)


def now():
    return datetime.datetime.now(datetime.UTC).isoformat()


def http(url, rg=None, etag=None):
    if not hasattr(thread, "s"):
        thread.s = requests.Session()
    if not url.startswith("https://naipeuwest.blob.core.windows.net/naip/") or "?" in url:
        raise ValueError("Expected an unsigned NAIP asset URL")
    for j in range(9):
        try:
            head = {"Accept-Encoding": "identity"}
            if rg:
                head.update(
                    {"Range": f"bytes={rg[0]}-{rg[1]}", "x-ms-range-get-content-md5": "true"}
                )
            if etag:
                head["If-Match"] = etag
            r = thread.s.get(url + "?" + sign(), headers=head, timeout=(15, 65))
            if r.status_code == 403:
                auth[1] = 0
            r.raise_for_status()
            if rg:
                if (
                    r.status_code != 206
                    or not r.headers["Content-Range"].startswith("bytes {}-{}/".format(*rg))
                    or len(r.content) != rg[1] - rg[0] + 1
                ):
                    raise ValueError("range")
                if etag and r.headers["ETag"] != etag:
                    raise ValueError("etag")
                if (
                    r.headers.get("Content-MD5")
                    and r.headers["Content-MD5"]
                    != base64.b64encode(hashlib.md5(r.content).digest()).decode()
                ):
                    raise ValueError("md5")
            return r
        except (requests.RequestException, ValueError, KeyError, OSError) as e:
            print(
                "retry",
                type(e).__name__,
                getattr(getattr(e, "response", None), "status_code", None),
                rg,
                flush=True,
            )
            time.sleep(min(30, 1.7**j))
    raise RuntimeError("Failed asset " + url)


def inspect(name):
    z = load("metadata/" + name + ".json")
    url = z["assets"]["image"]["href"]
    rec = Path("metadata/" + name + ".asset.json")
    if rec.exists():
        return load(rec)
    r = http(url, (0, 16383))
    d = {
        "name": name,
        "url": url,
        "bytes": int(r.headers["Content-Range"].split("/")[-1]),
        "etag": r.headers["ETag"],
        "modified": r.headers.get("Last-Modified"),
        "range_md5": bool(r.headers.get("Content-MD5")),
        "acquisition": z["properties"]["datetime"],
        "gsd": z["properties"]["gsd"],
        "crs": z["properties"]["proj:epsg"],
        "credit": "NAIP imagery provided by USDA Farm Service Agency / Aerial Photography Field Office, via Microsoft Planetary Computer",
        "conditions": [
            "https://www.fpacbc.usda.gov/geospatial-services/customer-services",
            "https://www.fisheries.noaa.gov/inport/item/68084",
            api + "stac/v1/collections/naip",
        ],
    }
    atomic(rec, d)
    return d


def path(d):
    return Path("raw") / (d["name"] + ".tif")


def download(d, pool):
    file = path(d)
    if file.exists():
        rec = load("metadata/" + d["name"] + ".asset.json")
        if rec.get("sha256") and file.stat().st_size == d["bytes"]:
            return
    part = file.with_suffix(".part")
    state = file.with_suffix(".state")
    done = (
        set(load(state)["starts"])
        if part.exists() and state.exists() and load(state)["etag"] == d["etag"]
        else set()
    )
    if shutil.disk_usage(".").free < 7 * 1024**3:
        raise RuntimeError("low disk space")
    fd = os.open(part, os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, d["bytes"])
    chunks = list(range(0, d["bytes"], CHUNK))

    def get(i):
        end = min(d["bytes"], i + CHUNK) - 1
        r = http(d["url"], (i, end), d["etag"])
        if os.pwrite(fd, r.content, i) != len(r.content):
            raise OSError("short write")
        return i

    try:
        fs = [pool.submit(get, i) for i in chunks if i not in done]
        for future in as_completed(fs):
            done.add(future.result())
            if len(done) % 10 == 0 or len(done) == len(chunks):
                os.fdatasync(fd)
                atomic(state, {"etag": d["etag"], "starts": sorted(done)})
        if set(chunks) != done:
            raise RuntimeError("missing ranges")
    finally:
        os.close(fd)
    with rasterio.open(part) as ds:
        assert (
            ds.crs.to_epsg() == 26915
            and ds.count == 4
            and list(ds.shape)
            == load("metadata/" + d["name"] + ".json")["properties"]["proj:shape"]
        )
        ds.read(1, window=((0, 10), (0, 10)))
        ds.read(1, window=((ds.height - 10, ds.height), (ds.width - 10, ds.width)))
    with part.open("rb") as f:
        d["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    d.update(retrieved=now())
    if file.exists() and load("metadata/" + d["name"] + ".asset.json").get("sha256") == d["sha256"]:
        part.unlink()
        state.unlink(missing_ok=True)
        return
    part.replace(file)
    atomic("metadata/" + d["name"] + ".asset.json", d)
    state.unlink(missing_ok=True)
    print(now(), file, d["bytes"], round(time.monotonic() - start, 2), flush=True)


def sidecar(name):
    z = load("metadata/" + name + ".json")
    if "metadata" in z["assets"]:
        txt = Path("metadata/" + name + ".txt")
        if not txt.exists():
            txt.write_bytes(http(z["assets"]["metadata"]["href"]).content)


if __name__ == "__main__":
    with open("work/run.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = load("work/selected.json")
        names = list(dict.fromkeys(n for row in rows for n in row["sources"].values()))
        print("start", now(), len(names))
        with ThreadPoolExecutor(8) as p:
            assets = list(p.map(inspect, names))
        size = sum(t["bytes"] for t in assets)
        print("size", size, "md5", sum(t["range_md5"] for t in assets))
        if (
            sum(t["bytes"] for t in assets if not path(t).exists())
            > shutil.disk_usage(".").free - 7 * 1024**3
        ):
            raise RuntimeError("disk budget")
        with ThreadPoolExecutor(18) as pool, ThreadPoolExecutor(3) as writers:
            list(writers.map(lambda d: download(d, pool), assets))
        with ThreadPoolExecutor(5) as p:
            list(p.map(sidecar, names))
        atomic(
            "metadata/source_manifest.json", [load("metadata/" + n + ".asset.json") for n in names]
        )
        print("DONE", now(), size, flush=True)
