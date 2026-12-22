"""Resumable B and paired ablations. Input manifest only. No answer key."""

from engine import *
import argparse


def rows(p):
    return (
        [json.loads(l) for l in p.read_text(encoding="utf8").splitlines()]
        if p.exists()
        else []
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["B", "ablations", "full"], default="full")
    args = ap.parse_args()
    cases = inputs()
    ids = set(json.loads((D / "proposal/paired_events.json").read_text("utf8")))
    out = D / "results/pairs.jsonl"
    seen = {(r["event_id"], r["mode"]) for r in rows(out)}
    lookup = {r["event_id"]: r for r in rows(D / "results/pass1.jsonl")}
    if not lookup:
        raise RuntimeError("run pass1 first")
    with out.open("a", encoding="utf8") as f:
        for mode in VARIANTS:
            if (
                args.mode == "ablations"
                and mode == "B"
                or args.mode == "B"
                and mode != "B"
            ):
                continue
            for i, x in enumerate(cases):
                eid = x["event_id"]
                if mode != "B" and eid not in ids or (eid, mode) in seen:
                    continue
                if eid not in lookup:
                    lookup = {r["event_id"]: r for r in rows(D / "results/pass1.jsonl")}
                loc = lookup[eid]["ground"]
                start = time.monotonic()
                d = evaluate(x, loc, mode, swap=True)
                d["sec"] = round(time.monotonic() - start, 3)
                f.write(
                    json.dumps(
                        d, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                    )
                    + "\n"
                )
                f.flush()
                print(
                    len(seen) + 1, mode, i + 1, d["sec"], d.get("skip", ""), flush=True
                )
                seen.add((eid, mode))


if __name__ == "__main__":
    main()
