"""Repeat prediction with no key access. Save separate immutable replay traces."""

from engine import *
from pass1 import locate
from decision import *
from freeze import lines


def run():
    ids = set(json.loads((D / "proposal/paired_events.json").read_text()))
    old = {r["event_id"]: r for r in lines("pairs.jsonl") if r["mode"] == "B"}
    prv = {r["event_id"]: r for r in lines("pass1.jsonl")}
    cfg = json.loads((D / "results/config.json").read_text())["parameters"]["fusion"]
    log = D / "results/recheck.jsonl"
    done = {} if not log.exists() else {r["event_id"]: r for r in lines(log.name)}
    cache = {r["query"]: r["new_ground"] for r in done.values()}
    with log.open("a", encoding="utf8") as f:
        for x in inputs():
            i = x["event_id"]
            if i not in ids or i in done:
                continue
            if x["query"] not in cache:
                cache[x["query"]] = locate(photo(x["query"]), x["text"])
            loc = cache[x["query"]]
            d = evaluate(x, loc)
            a = old[i]
            z = dict(
                event_id=i,
                query=x["query"],
                same_raw_ground=loc["response"] == prv[i]["ground"]["response"],
                same_windows=d["evidence"] == a["evidence"],
                same_decision=decide(raw(d, "fusion"), cfg)["choice"]
                == decide(raw(a, "fusion"), cfg)["choice"],
                max_delta_change=max(
                    abs(llr(d, k, s) - llr(a, k, s))
                    for k in KEYS
                    for s in ["forward", "reverse"]
                ),
                new_ground=loc,
                run=d,
            )
            f.write(json.dumps(z, ensure_ascii=False) + "\n")
            f.flush()
            print(
                len(done) + 1,
                z["same_decision"],
                z["same_windows"],
                z["max_delta_change"],
                flush=True,
            )
            done[i] = z


if __name__ == "__main__":
    run()
