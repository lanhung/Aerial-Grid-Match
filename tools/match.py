"""Run image-only voting on the release ZIP. Optional checks use the saved AI notes."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import vision


def replay(vote, review):
    """Apply the same arbitration to fresh votes and the archived visual assessment."""
    if vote["choice"]:
        return "unique", vote["choice"]
    if review:
        code = review["code"]
        if code in "ABCD" and set(vote["shortlist"]).issubset({code}):
            return "unique", code
        if code == "N" and not vote["shortlist"]:
            return "none", None
    return "uncertain", None


def run(archive, output, workers, audit):
    if workers < 1:
        raise ValueError("workers must be positive")
    with ZipFile(archive) as z:

        def read_rows(path):
            return [json.loads(x) for x in z.read(path).splitlines()]

        inputs = read_rows("inputs.jsonl")
        answers = {}
        if audit:
            answers = {a["event_id"]: a for a in read_rows("labels/annotations.jsonl")}

        def process(row):
            uid = row["event_id"]
            query = z.read(row["query"])
            refs = {k: z.read(v) for k, v in row["candidates"].items()}
            vote = vision.match(vision.feat(query), refs)
            result = {
                "event_id": uid,
                "cv_status": vote["status"],
                "cv_choice": vote["choice"],
                "votes": {m: v["winner"] for m, v in vote["votes"].items()},
                "third_required": vote["third_required"],
                "raw": vote,
            }
            if audit:
                a = answers[uid]
                replayed = replay(vote, a["vision_review"])
                # Use fresh global scores and shifts, while retaining the archived boxes.
                scores = {c: {m: v["values"][c] for m, v in vote["votes"].items()} for c in "ABCD"}
                checks = vision.check(dict(a, scores=scores), query, refs)["regions"]
                result["audit"] = {
                    "votes_reproduced": result["votes"] == a["vote"],
                    "replay_reproduced": replayed == (a["status"], a["choice"]),
                    "regions_reproduced": all(
                        reg["passes"] == b["local_check"]["passes"]
                        and reg["top"] == b["local_check"]["top"]
                        for reg, b in zip(checks, a["evidence"])
                    ),
                    "regions": checks,
                }
            return result

        counts = Counter()
        with (
            ThreadPoolExecutor(max_workers=workers) as executor,
            output.open("x", encoding="utf8") as f,
        ):
            for i, result in enumerate(executor.map(process, inputs), 1):
                counts[result["cv_status"]] += 1
                if audit:
                    for key, val in result["audit"].items():
                        if key.endswith("_reproduced") and val:
                            counts[key] += 1
                f.write(json.dumps(result, separators=(",", ":")) + "\n")
                if i % 10 == 0:
                    print(f"{i}/{len(inputs)}", flush=True)
        print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="New JSONL file. Existing files are preserved.")
    parser.add_argument("--workers", default=3, type=int)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Reuse saved AI decisions and boxes to check consistency. Not blind evaluation.",
    )
    args = parser.parse_args()
    run(args.archive, args.output, args.workers, args.audit)
