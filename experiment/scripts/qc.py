"""Machine audit, agreement counts, review flags and human-freeze guards. Run after score.py --final."""

import collections, json, statistics, hashlib, math
from qapi import D
from score import lines, write, csv_out


def main():
    rc = {x["event_id"]: x for x in lines("review.jsonl")}
    c = {x["event_id"]: x for x in lines("consensus.jsonl")}
    ck = lines("recheck.jsonl")
    assert len(rc) == len(c) == 89 and len(ck) == 18
    assert set(rc) == set(c)
    assert len({r["event_id"] for r in ck}) == 18
    main = [r for r in rc.values() if r["set_id"] == "main"]
    changes = {r["event_id"]: r for r in ck}
    rows = []
    for i, v in rc.items():
        a = c[i]
        b = v["output"]
        re = changes.get(i)
        flags = list(b["flags"])
        if not a["agreed_choice"]:
            flags.append("machine_disagreement")
        if a["agreed_choice"] and a["agreed_choice"] != b["choice"]:
            flags.append("different_finalists")
        if a["needs_more_evidence"]:
            flags.append("weak_box_support")
        if any(u["source"] == "corner-fallback" for u in v["clues"]):
            flags.append("fallback_crop")
        if re and not re["same_windows"]:
            flags.append("box_replay_changed")
        rows.append(
            dict(
                event_id=i,
                group=v["fold"],
                set_id=v["set_id"],
                choice=b["choice"],
                rootsift=a["first"]["choice"] or "?",
                orb=(a["third"]["choice"] or "?") if a["third"] else "not_called",
                agreement=a["agreed_choice"] or "?",
                regions_supported=sum(u["supported"] for u in a["regions"]),
                repeat_equal=re["same_decision"] if re else None,
                flags=",".join(flags),
                human_verified=False,
            )
        )
        v["extra"] = dict(
            agreed=a["agreed_choice"],
            support=[o["supported"] for o in a["regions"]],
            repeat_equal=re["same_windows"] if re else None,
            flags=flags,
        )
    csv_out("triage.csv", rows)
    score = json.loads((D / "results/summary.json").read_text(encoding="utf8"))
    assert score["complete"] and score["checks"]["rotated"] == 89
    machine = dict(
        samples=len(c),
        third=sum(bool(r["third"]) for r in c.values()),
        agreements=sum(bool(r["agreed_choice"]) for r in c.values()),
        regions_supported=dict(
            collections.Counter(r["regions_supported"] for r in rows)
        ),
        repeat=len(ck),
        repeat_decision=sum(r["same_decision"] for r in ck),
        repeat_windows=sum(r["same_windows"] for r in ck),
        repeat_raw=sum(r["same_raw_ground"] for r in ck),
        max_logit_gap_change=max(r["max_delta_change"] for r in ck),
        time_median_s=round(
            statistics.median(sum(r["seconds"].values()) for r in main), 3
        ),
        machine_passes_only=sum(not r["flags"] for r in rows),
        human_approved=0,
    )
    score["qc"] = machine
    write("summary.json", score)
    (D / "results/dossier.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rc.values()),
        encoding="utf8",
    )
    print(machine)


if __name__ == "__main__":
    main()
