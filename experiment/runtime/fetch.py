from pathlib import Path
import concurrent.futures as cf, hashlib, requests, json, time, random, os, sys, zipfile, shutil

root = Path(__file__).resolve().parent
repo = "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF"
rev = "508edd0afaa66bb9e9f40587acc2184f02daf1f6"


def req(url, **kw):
    r = requests.get(url, timeout=(12, 65), **kw)
    if r.status_code not in (200, 206):
        raise RuntimeError(str(r.status_code))
    return r


def check(p, digest):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def fetch(name, urls, size, digest):
    assert len(digest) == 64 and Path(name).name == name
    dest = root / name
    par = root / (name + ".download")
    if dest.exists() and check(dest, digest):
        return
    chunk = 32 * 1024**2
    if not par.exists():
        par.touch()

    def part(i):
        a = i * chunk
        b = min(size, a + chunk)
        marker = root / (name + f".ok{i}")
        if marker.exists() and par.stat().st_size >= b:
            return
        for j in range(8):
            try:
                with req(
                    urls[j % len(urls)],
                    headers={
                        "Range": f"bytes={a}-{b - 1}",
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                ) as r:
                    if r.status_code != 206 and not (a == 0 and size <= chunk):
                        raise RuntimeError("range ignored")
                    if r.status_code == 206 and not r.headers.get(
                        "Content-Range", ""
                    ).startswith("bytes " + str(a) + "-"):
                        raise RuntimeError("wrong range")
                    with par.open("r+b") as out:
                        out.seek(a)
                        for data in r.iter_content(262144):
                            if out.tell() + len(data) > b:
                                raise RuntimeError("too large")
                            out.write(data)
                        assert out.tell() == b
                marker.touch()
                if i % 6 == 0 or b == size:
                    print(name, i + 1, "of", (size + chunk - 1) // chunk, flush=True)
                return
            except Exception as e:
                if i < 4:
                    print(
                        name,
                        i,
                        j,
                        type(e).__name__,
                        str(e)[:36].split("?")[0],
                        flush=True,
                    )
                time.sleep(min(8, 1 + j * 2))
        raise RuntimeError(f"part {i} failed, {name}")

    with cf.ThreadPoolExecutor(5 if size > 1000000000 else 2) as ex:
        fut = [ex.submit(part, i) for i in range((size + chunk - 1) // chunk)]
        for f in cf.as_completed(fut):
            if f.exception():
                for g in fut:
                    g.cancel()
                f.result()
    assert par.stat().st_size == size and check(par, digest), name + " hash"
    par.replace(dest)
    for path in root.glob(name + ".ok[0-9]*"):
        path.unlink()
    print("verified", name, digest, flush=True)


def hf():
    meta = req(
        "https://huggingface.co/api/models/" + repo + "/revision/" + rev + "?blobs=true"
    ).json()
    assert meta["sha"] == rev
    entries = [
        d
        for d in meta["siblings"]
        if d["rfilename"].endswith(("Q4_K_M.gguf", "Q8_0.gguf"))
        and ("mmproj" in d["rfilename"] or "Q4_K_M" in d["rfilename"])
    ]
    assert len(entries) == 2
    manifest = json.loads((root / "weights.json").read_text("utf8"))
    if {a["rfilename"]: a["lfs"]["sha256"] for a in entries} != {
        a["rfilename"]: a["lfs"]["sha256"] for a in manifest["files"]
    }:
        raise ValueError("Different weight digests")
    with cf.ThreadPoolExecutor(2) as ex:
        fut = []
        for d in entries:
            n = d["rfilename"]
            fut.append(
                ex.submit(
                    fetch,
                    n,
                    [
                        "https://" + h + "/" + repo + "/resolve/" + rev + "/" + n
                        for h in ["huggingface.co"]
                    ],
                    d["size"],
                    d["lfs"]["sha256"],
                )
            )
        for f in fut:
            f.result()


def ll():
    tag = "b7050"
    meta = req(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/" + tag
    ).json()

    def unpack(d):
        name = d["name"]
        print(name, d["digest"], flush=True)
        fetch(name, [d["browser_download_url"]], d["size"], d["digest"].split(":")[-1])
        target = root / ("vulkan" if "vulkan" in name else "cuda")
        target.mkdir(exist_ok=True)
        with zipfile.ZipFile(root / name) as z:
            for f in z.infolist():
                if f.filename.lower().endswith(
                    (".dll", "llama-server.exe", "license", "license.txt")
                ):
                    with (
                        (target / Path(f.filename).name).open("wb") as out,
                        z.open(f) as src,
                    ):
                        shutil.copyfileobj(src, out)

    with cf.ThreadPoolExecutor(3) as ex:
        list(
            ex.map(
                unpack,
                [
                    a
                    for a in meta["assets"]
                    if "win" in a["name"] and "cuda-12.4-x64" in a["name"]
                ],
            )
        )


if __name__ == "__main__":
    (hf if sys.argv[1] == "hf" else ll)()
