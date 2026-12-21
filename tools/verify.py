"""Validate the v0.1.0 development ZIP and optionally build an offline browser."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(z):
    """Check the package without extracting any files to the working tree."""
    names = z.namelist()
    require(len(names) == len(set(names)), "duplicate names")
    entries = z.read("SHA256SUMS").decode("ascii").splitlines()
    hashes = {s[66:]: s[:64] for s in entries}
    require(len(hashes) == len(entries) and set(hashes) == set(names) - {"SHA256SUMS"}, "manifest")
    for name, expected in hashes.items():
        require(hashlib.sha256(z.read(name)).hexdigest() == expected, name)

    def read(path):
        return [json.loads(line) for line in z.read(path).splitlines()]

    records = read("labels/annotations.jsonl")
    inputs = read("inputs.jsonl")
    questions = {q["event_id"]: q for q in inputs}
    require(len(inputs) == len(questions) == len(records) == 110, "lineup count")
    require(set(questions) == {r["event_id"] for r in records}, "event links")
    main = {r["site_id"]: r for r in records if r["set_id"] == "main"}
    require(len(main) == 100 and sum(r["set_id"] == "absent" for r in records) == 10, "sites")
    required_images = set()
    for r in records:
        key = r["event_id"]
        q = questions[key]
        require(r["annotation_type"] == "machine_only" and r["split"] == "dev", key)
        require(q["text"] == r["text"] and q["query"] == r["query"]["file"], key)
        require(set(q) == {"event_id", "query", "candidates", "text"}, key)
        require(q["candidates"] == {k: r["candidates"][k]["file"] for k in "ABCD"}, key)
        require(r["site_id"] in main and main[r["site_id"]]["query"] == r["query"], key)
        require(len(r["evidence"]) == 2, key)
        for b in r["evidence"]:
            x, y, right, bottom = b["bbox_xyxy"]
            require(0 <= x < right <= 576 and 0 <= y < bottom <= 576, key)
            require(q["text"][slice(*b["span"])] == b["sentence"], key)
        for f in [r["query"], *r["candidates"].values()]:
            require(hashes[f["file"]] == f["sha256"], f["file"])
            required_images.add(f["file"])
    require(
        len(required_images) == 540 and required_images == {n for n in names if n.endswith(".jpg")},
        "JPEG count",
    )
    coco = json.loads(z.read("labels/evidence.coco.json"))
    image_map = {im["id"]: im["site_id"] for im in coco["images"]}
    require(len(image_map) == 100 and len(coco["annotations"]) == 200, "COCO count")
    for b in coco["annotations"]:
        r = main[image_map[b["image_id"]]]
        target = r["evidence"][b["sentence_index"]]
        x, y, w, h = b["bbox"]
        require(
            target["bbox_xyxy"] == [x, y, x + w, y + h] and target["sentence"] == b["sentence"],
            "COCO link",
        )
    pairs = read("labels/paired_text.jsonl")
    require(
        len(pairs) == 200
        and {(p["site_id"], p["variant"]) for p in pairs}
        == {(site, version) for site in main for version in ("B", "C_text")},
        "paired text",
    )
    print("PASS | 100 sites | 110 lineups | 540 JPEGs | 200 evidence boxes | 200 paired texts")
    return records, required_images


def viewer(z, records, names, out):
    """Generate the browser only for the pinned, reviewed archive."""
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    images = {n: base64.b64encode(z.read(n)).decode("ascii") for n in sorted(names)}
    records.sort(key=lambda r: (r["set_id"] != "main", r["site_id"]))
    data = json.dumps(
        {"records": records, "images": images}, ensure_ascii=False, separators=(",", ":")
    )
    with out.open("x", encoding="utf8") as f:
        f.write(template.replace("__DATA__", data.replace("<", "\\u003c")))
    print("Open", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--viewer", type=Path, help="Write a new self-contained HTML file.")
    args = ap.parse_args()
    with args.archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print("SHA-256", digest)
    require(
        digest == "bb578018c19f182d9857f87ffad740bea6dd6b5f8ec96bc5be4bdcd5412037b2",
        "Archive differs from the pinned v0.1.0 development release",
    )
    with ZipFile(args.archive) as archive:
        records, images = check(archive)
        if args.viewer:
            viewer(archive, records, images, args.viewer)
