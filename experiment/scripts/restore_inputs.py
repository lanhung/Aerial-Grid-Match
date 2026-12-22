"""Rebuild only the selected public development images, with SHA-256 and filename checks."""

from pathlib import Path
import json, hashlib, zipfile, re

D = Path(__file__).resolve().parents[1]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def public_dev():
    filename = "aerial-grid-match-dev-v0.1.0.zip"
    cfg = json.loads((D / "results/config.json").read_text("utf8"))
    for z in (
        D / "data/dev.zip",
        D / filename,
        D.parent / filename,
        D.parent.parent / filename,
    ):
        if z.is_file():
            if sha(z) != cfg["dev_archive"]:
                raise ValueError(f"Incorrect public ZIP digest: {z}")
            return z
    raise FileNotFoundError(
        "Save the v0.1.0 development archive from https://doi.org/10.5281/zenodo.25481991 as data/dev.zip"
    )


def restore():
    archive = public_dev()
    root = D / "runtime/dev"
    inp = root / "inputs.jsonl"
    if (
        sha(inp)
        != json.loads((D / "results/config.json").read_text("utf8"))["code_inputs"][
            "runtime/dev/inputs.jsonl"
        ]
    ):
        raise ValueError("Manifest modified")
    rows = [json.loads(t) for t in inp.read_text("utf8").splitlines()]
    files = {s for x in rows for s in [x["query"], *x["candidates"].values()]}
    if len(rows) != 89 or len(files) != 436:
        raise ValueError("Unexpected manifest")
    (root / "images").mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as f:
        for name in sorted(files):
            if not re.fullmatch(r"images/[a-f0-9]{16}\.jpg", name):
                raise ValueError("Unexpected member name")
            data = f.read(name)
            out = root / name
            if out.is_symlink() or out.resolve().parent != root.resolve() / "images":
                raise ValueError("Unsafe output")
            if out.exists():
                if out.read_bytes() != data:
                    raise ValueError(f"Unexpected local image {name}")
            else:
                with out.open("xb") as dst:
                    dst.write(data)
    print("PASS: selected public development images", len(files))


if __name__ == "__main__":
    restore()
