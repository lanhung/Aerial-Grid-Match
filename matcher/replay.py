"""Recompute development results offline from the native BF16 development archive."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from . import fusion, methods

CUTS = {
    "prototype": {"min_score": 0.14, "min_gap": 0.04, "objective": 0.9609375},
    "single": {"min_score": 0.18, "min_gap": 0.04, "objective": 0.6953125},
}
ARCHIVE_SHA256 = "543a67b4e96499a565b3c2604534fffc49b757900eddcf97746030991d60117c"
IMAGES_SHA256 = "bb578018c19f182d9857f87ffad740bea6dd6b5f8ec96bc5be4bdcd5412037b2"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def checked(path, digest):
    with path.open("rb") as stream:
        check(
            hashlib.file_digest(stream, "sha256").hexdigest() == digest,
            "Unexpected archive digest for " + str(path),
        )
    return ZipFile(path)


def records(z, name):
    return [json.loads(line) for line in z.read(name + ".jsonl").splitlines()]


def index(data, key="id"):
    result = {x[key]: x for x in data}
    check(len(result) == len(data), "Duplicate identifiers for " + key)
    return result


def predict(raw, features, cell):
    # Coordinate controls use the previously released categorical outputs only.
    # Never pass an answer to an inference or decision function.
    answers = methods.outputs(raw, cell["arm"], {key: cell[key] for key in ("A", "B")}, CUTS)
    out = {k: v["choice"] for k, v in answers.items()}
    full = fusion.assess(features)
    out["optimized"] = full["choice"]
    out["spatial_only"] = full["spatial_choice"]
    for mode in ("without_logit", "without_points", "without_repair"):
        out[mode] = fusion.assess(features, ablation=mode)["choice"]
    return out


def aggregate(rows):
    summary = {}
    for group in ("all", "calibration", "validation"):
        sel = [r for r in rows if group == "all" or r["fold"] == group]
        stats = {}
        for name in sorted({k for r in sel for k in r["choices"]}):
            pairs = [(r["choices"][name], r["true"]) for r in sel if name in r["choices"]]
            main = [(a, b) for a, b in pairs if b != "X"]
            controls = [a for a, b in pairs if b == "X"]
            stats[name] = dict(
                main=len(main),
                correct=sum(a == b for a, b in main),
                wrong=sum(a != "?" and a != b for a, b in main),
                undecided=sum(a == "?" for a, b in main),
                controls=len(controls),
                false_matches=sum(a != "?" for a in controls),
            )
        summary[group] = stats
    return summary


def compute(z):
    raw = index(records(z, "raw"))
    feat = index(records(z, "features"))
    cases = index(records(z, "inputs"), "event_id")
    cells = json.loads(z.read("cells.json"))
    check(
        len(cells) == 89 and cells.keys() == cases.keys() == raw.keys() == feat.keys(),
        "Development ID mismatch",
    )
    fit = []
    for i, cell in cells.items():
        check(
            raw[i]["text"] == cases[i]["text"] == feat[i]["text"]
            and raw[i]["query"] == cases[i]["query"],
            "Input mismatch",
        )
        check((cell["true"] == "X") == (cell["split"] == "absent"), "Control mismatch")
        check(cell["fold"] in ("calibration", "validation"), "Unknown partition")
        if cell["fold"] == "calibration":
            fit.append((raw[i], cell["true"]))
    check({m: methods.tune(fit, m) for m in CUTS} == CUTS, "Calibration changed")
    rows = []
    for i, cell in sorted(cells.items()):
        choices = predict(raw[i], feat[i], cell)
        rows.append(dict(event_id=i, fold=cell["fold"], true=cell["true"], choices=choices))
    return aggregate(rows), rows


def verify_pixels(z, images):
    from tempfile import TemporaryDirectory

    from . import features

    cases = records(z, "inputs")
    ground = index(records(z, "ground"))
    points = {k: [] for k in ground}
    for r in records(z, "points"):
        points[r["file"]].append(r)
    raw = index(records(z, "raw"))
    feat = index(records(z, "features"))
    counters = {"cases": 0, "choices": 0, "evidence_proposals": 0}
    with TemporaryDirectory() as tmp, checked(images, IMAGES_SHA256) as src:
        d = Path(tmp)
        (d / "images").mkdir()
        for a in cases:
            item = dict(id=a["event_id"], query=a["query"], refs=a["candidates"], text=a["text"])
            for f in [a["query"], *a["candidates"].values()]:
                check(Path(f).parent == Path("images") and f.endswith(".jpg"), "Unexpected image name")
                if not (d / f).exists():
                    (d / f).write_bytes(src.read(f))
            result = features.one(item, d, ground, points, raw)
            previous = feat[item["id"]]
            counters["cases"] += 1
            counters["evidence_proposals"] += int(result["evidence"] == previous["evidence"])
            choice = lambda x: fusion.assess(x, ablation="without_logit")["choice"]
            counters["choices"] += int(choice(result) == choice(previous))
    print("Pixel replay", counters)
    check(
        len(set(counters.values())) == 1,
        "A pixel-based proposal or decision differed. Check dependency versions.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Unmodified v0.3.0 results ZIP")
    parser.add_argument(
        "--output", type=Path, help="New directory for metrics and per-lineup predictions"
    )
    parser.add_argument(
        "--images", type=Path, help="Rebuild geometric features from the original v0.1.0 image ZIP"
    )
    args = parser.parse_args()
    with checked(args.cache, ARCHIVE_SHA256) as z:
        summary, rows = compute(z)
        check(json.loads(z.read("metrics.json")) == summary, "Metrics differ from the released table")
        if args.images:
            verify_pixels(z, args.images)
    print("Verified", len(rows), "lineups.", len(summary["all"]), "comparisons.")
    for name, m in summary["all"].items():
        print(
            f"{name:20} {m['correct']:2}/{m['main']} correct  {m['wrong']:2} wrong  {m['undecided']:2} deferred  {m['false_matches']}/{m['controls']} false on absent"
        )
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", "utf8")
        with (args.output / "predictions.csv").open("x", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["event_id", "fold", "true", *summary["all"]])
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    dict(event_id=r["event_id"], fold=r["fold"], true=r["true"], **r["choices"])
                )


if __name__ == "__main__":
    main()
