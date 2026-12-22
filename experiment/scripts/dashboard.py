"""Build a self-contained local record viewer. It never contacts a server."""

from pathlib import Path
import json, io, base64
from PIL import Image
from qapi import D, DATA, inputs


def thumb(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((448, 448))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=84)
    return base64.b64encode(buf.getvalue()).decode()


def display(records, source, file, stats=None):
    images = {}
    items = []
    for r in records:
        x = source[r["event_id"]]
        paths = [x["query"]] + [x["candidates"][k] for k in "ABCD"]
        indices = []
        for p in paths:
            if p not in images:
                images[p] = (len(images), thumb(DATA / p))
            indices.append(images[p][0])
        items.append(dict(**r, pictures=indices))
    raw = json.dumps(
        dict(images=[im[1] for im in images.values()], rows=items, summary=stats),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    template = (D / "scripts/dashboard.html").read_text(encoding="utf8")
    file.write_text(
        template.replace("/*STORE*/null", raw.replace("<", r"\u003c")), encoding="utf8"
    )


if __name__ == "__main__":
    rows = [
        json.loads(x)
        for x in (D / "results/dossier.jsonl").read_text(encoding="utf8").splitlines()
    ]
    display(
        rows,
        {r["event_id"]: r for r in inputs()},
        D / "viewer.html",
        json.loads((D / "results/summary.json").read_text("utf8")),
    )
