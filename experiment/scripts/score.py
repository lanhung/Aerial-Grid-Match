"""Read-only comparison against source geometry AFTER anonymized inference. No model requests."""

import argparse, collections, csv, math, zipfile, statistics
from decision import *
from engine import VARIANTS
from freeze import lines, digest
from qapi import D, inputs, json


def write(name, x):
    (D / "results" / name).write_text(
        json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


def csv_out(name, rs):
    if not rs:
        return
    with (D / "results" / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def simple(k):
    return dict(
        top=k,
        choice=k if k in KEYS else "?",
        candidates=[k] if k in KEYS else list(KEYS),
        flags=[] if k in KEYS else ["not_resolved"],
    )


def metric(pairs):
    xs = [(d, y) for d, y in pairs if y != "X"]
    zs = [d for d, y in pairs if y == "X"]
    n = len(xs)
    good = sum(d["choice"] == y for d, y in xs)
    wrong = sum(d["choice"] in KEYS and d["choice"] != y for d, y in xs)
    return dict(
        main=n,
        correct=good,
        wrong=wrong,
        review=n - good - wrong,
        rank_correct=sum(d["top"] == y for d, y in xs),
        retained=sum(y in d["candidates"] for d, y in xs),
        mean_cells=round(statistics.mean(len(d["candidates"]) for d, y in xs), 3)
        if n
        else None,
        absent=len(zs),
        absent_false_matches=sum(d["choice"] in KEYS for d in zs),
    )


def iou(a, b):
    x, y, X, Y = a
    u, v, U, V = b
    area = max(0, min(X, U) - max(x, u)) * max(0, min(Y, V) - max(y, v))
    return area / ((X - x) * (Y - y) + (U - u) * (V - v) - area)


def main(final):
    cfg = json.loads((D / "results/config.json").read_text("utf8"))
    for n, v in cfg["code_inputs"].items():
        assert digest(D / n) == v, n
    keys = json.loads((D / "data/cells.json").read_text("utf8"))
    ini = {r["event_id"]: r for r in lines("pass1.jsonl")}
    rot = (
        {r["event_id"]: r for r in lines("rotation.jsonl")}
        if (D / "results/rotation.jsonl").exists()
        else {}
    )
    reports = lines("pairs.jsonl")
    records = {(r["event_id"], r["mode"]): r for r in reports}
    assert len(records) == len(reports)
    valid = set(json.loads((D / "proposal/paired_events.json").read_text()))
    if final:
        assert len(rot) == len(ini) == len(keys) == 89
        assert set(records) == {
            (e, m) for e in keys for m in (VARIANTS if e in valid else ["B"])
        }
    event_inputs = {r["event_id"]: r for r in inputs()}
    assert set(event_inputs) == set(keys) == set(ini)
    cfgs = cfg["parameters"]
    from restore_inputs import public_dev

    z = public_dev()
    with zipfile.ZipFile(z) as f:
        old = {
            r["event_id"]: r
            for r in map(json.loads, f.read("labels/annotations.jsonl").splitlines())
        }
    splitdata = collections.defaultdict(list)
    rec = []
    comparison = []
    measures = {}
    arms = []
    abld = []
    evdata = []
    for e, y in sorted(keys.items()):
        r = records[e, "B"]
        whole = ini[e]["whole"]
        x = event_inputs[e]
        decision = {m: decide(raw(r, m), c) for m, c in cfgs.items()}
        decision.update(
            coordinate_A=simple(y["A"]),
            coordinate_B=simple(y["B"]),
            whole=simple(whole["response"]),
        )
        if e in rot:
            decision["whole_rotated"] = simple(rot[e]["choice"])
        info = details(x, r, "fusion", cfgs["fusion"])
        gt = y["true"]
        assert info["choice"] == decision["fusion"]["choice"]
        for name, pred in decision.items():
            for split in [y["fold"], "all"]:
                splitdata[split, name].append((pred, gt))
        comparable = y["split"] == "main"
        status = info["simulation"][y["arm"]]["status"]
        compare = dict(
            event=e,
            fold=y["fold"],
            set=y["split"],
            truth=gt,
            **{k: v["choice"] for k, v in decision.items()},
            fallback_count=sum(b["source"] != "Qwen-window" for b in r["evidence"]),
            order_stable=info["stable"],
            match_score=round(info["score"], 5),
            gap=round(info["margin"], 5),
            candidate_cells="".join(info["candidates"]),
            SIM_P1=info["simulation"]["SIM-P1"]["status"],
            SIM_S1=info["simulation"]["SIM-S1"]["status"],
            elapsed_seconds=r["sec"],
        )
        comparison.append(compare)
        if comparable:
            arms.append(
                dict(
                    fold=y["fold"],
                    arm=y["arm"],
                    status=status,
                    correct_cell=gt == info["choice"],
                )
            )
        clue = old[e]["evidence"]
        fo = ini[e]["ground"]
        evidence = []
        for idx, qb in enumerate(r["evidence"]):
            src = clue[idx]
            assert r["caption"][slice(*src["span"])] == src["sentence"]
            u = iou(qb["xyxy"], src["bbox_xyxy"])
            v = dict(
                **qb,
                role=idx + 1,
                original_sentence=src["sentence"],
                span=src["span"],
                previous_bbox=src["bbox_xyxy"],
                machine_iou=round(u, 4),
            )
            evidence.append(v)
            if comparable:
                evdata.append(
                    dict(
                        event=e,
                        role=idx + 1,
                        source=v["source"],
                        overlap=round(u, 4),
                        raw_valid=bool(fo["boxes"][idx]),
                    )
                )
        record = dict(
            event_id=e,
            fold=y["fold"],
            set_id=y["split"],
            truth=gt,
            source="geometry_after_inference",
            main_condition=y["arm"] if comparable else None,
            output=info,
            clues=evidence,
            baselines=compare,
            whole_order=rot.get(e, {}).get("choices"),
            whole_scores=whole["logp"],
            review_status="unreviewed",
            formal=False,
            seconds=dict(whole=whole["sec"], ground=fo["sec"], pair=r["sec"]),
        )
        rec.append(record)
        if e not in valid:
            continue
        for m in VARIANTS:
            s = records.get((e, m))
            if s is None or "skip" in s:
                continue
            pred = decide(raw(s, "fusion"), cfgs["fusion"])
            splitdata["variant", m].append((pred, gt))
            abld.append(
                dict(
                    event=e,
                    set=y["split"],
                    mode=m,
                    truth=gt,
                    accepted=pred["choice"],
                    top=pred["top"],
                    stable=pred["stable"],
                    gap=round(pred["margin"], 6),
                    true_score=round(pred["scores"][gt], 6) if gt != "X" else "",
                    cells=len(pred["candidates"]),
                    correct=gt == pred["choice"],
                    retained=gt in pred["candidates"],
                    decision=policy(pred, y["arm"], "sim01", "north_up_four_grid")[
                        "status"
                    ]
                    if comparable
                    else "",
                    caption=s["caption"],
                )
            )
    for (split, m), samples in splitdata.items():
        measures.setdefault(split, {})[m] = metric(samples)
    grouped = {(x["event"], x["mode"]): x for x in abld if x["set"] == "main"}
    diff = []
    for a, b in [
        ("B", "mask_primary"),
        ("mask_control", "mask_primary"),
        ("B", "drop_direction"),
        ("drop_control", "drop_direction"),
        ("B", "C_text"),
    ]:
        pairs = [
            (grouped[i, a], grouped[i, b])
            for i in sorted(valid)
            if (i, a) in grouped and (i, b) in grouped
        ]
        if not pairs:
            continue
        diff.append(
            dict(
                reference=a,
                intervention=b,
                n=len(pairs),
                score_change=round(
                    statistics.mean(
                        y["true_score"] - x["true_score"] for x, y in pairs
                    ),
                    6,
                ),
                change_correct=sum(
                    int(y["correct"]) - int(x["correct"]) for x, y in pairs
                ),
                top_flips=sum(x["top"] != y["top"] for x, y in pairs),
                decision_flips=sum(x["decision"] != y["decision"] for x, y in pairs),
            )
        )
    checks = dict(
        main_count=80,
        n_events=89,
        whole_response=collections.Counter(
            r["whole"]["response"] for r in ini.values()
        ),
        whole_stable=sum(r["consistent"] for r in rot.values()),
        rotated=len(rot),
        binary_runs=sum(
            len(x.get("forward", {})) + len(x.get("reverse", {})) for x in reports
        ),
        skips=sum("skip" in x for x in reports),
        raw_valid=sum(x["raw_valid"] for x in evdata),
        boxes=len(evdata),
        median_machine_iou=round(statistics.median(x["overlap"] for x in evdata), 4),
        machine_iou_ge_05=sum(x["overlap"] >= 0.5 for x in evdata),
        human_labels=0,
        independent_test=0,
        human_review_time=None,
        human_evidence_reproduction=None,
        formal_fnr=None,
        formal_fpr=None,
        median_pair_seconds=round(
            statistics.median(x["sec"] for x in reports if x["mode"] == "B"), 3
        ),
    )
    summary = dict(
        complete=final,
        metrics=measures,
        checks=checks,
        ablations=diff,
        simulated_arm_outputs={
            a: dict(collections.Counter(x["status"] for x in arms if x["arm"] == a))
            for a in DEFAULT_RULES["grids"]
        },
        notes="Review includes uncertain, conflict or absent. Retained includes unresolved all-cell sets. Geometry and label comparisons are development diagnostics. Not blind validation of leakage or human evidence.",
    )
    write("summary.json", summary)
    (D / "results/review.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rec),
        encoding="utf8",
    )
    csv_out("comparison.csv", comparison)
    csv_out("evidence.csv", evdata)
    csv_out("ablation.csv", abld)
    csv_out("paired_changes.csv", diff)
    csv_out(
        "metrics.csv",
        [
            dict(group=k, method=m, **p)
            for k, v in measures.items()
            for m, p in v.items()
        ],
    )
    print(checks)
    print(
        "Validation",
        [
            (m, r["correct"], r["wrong"], r["review"], r["absent_false_matches"])
            for m, r in measures["validation"].items()
        ],
    )
    print(
        "Development",
        [
            (m, r["correct"], r["wrong"], r["review"])
            for m, r in measures["all"].items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true")
    main(p.parse_args().final)
