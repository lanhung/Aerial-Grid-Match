"""Score accepted locations separately from policy consistency. Never interprets a missing match as safety."""

from engine import values, KEYS, llr
import math

DEFAULT_RULES = {
    "version": "AGM-SIM-2.0",
    "receiver": "sim01",
    "context": "north_up_four_grid",
    "grids": {"SIM-P1": 1000, "SIM-S1": 500},
}


def rank(d):
    names = sorted(d, key=lambda x: -d[x])
    return names[0], d[names[0]], d[names[0]] - d[names[1]]


def raw(item, method):
    d = values(item, method)
    k, s, m = rank(d)
    stable = True
    if method in ("fusion", "binary"):
        stable = bool(item.get("reverse")) and all(
            rank(values(item, method, i))[0] == k for i in ("forward", "reverse")
        )
    return dict(top=k, score=s, margin=m, stable=stable, scores=d)


def decide(r, cut):
    flags = []
    if not r["stable"]:
        flags.append("order_conflict")
    if r["score"] < cut["min_score"]:
        flags.append("weak_score")
    if r["margin"] < cut["min_gap"] or r["margin"] < 1e-8:
        flags.append("small_margin")
    accepted = not flags
    return dict(
        **r,
        choice=r["top"] if accepted else "?",
        candidates=[r["top"]] if accepted else list(KEYS),
        flags=flags,
    )


def policy(d, rule, receiver, context, cfg=DEFAULT_RULES):
    a = cfg.get("grids", {}).get(rule)
    out = dict(
        rule=rule,
        version=cfg.get("version"),
        receiver=receiver,
        allowed_m=a,
        context=context,
        estimated_m=500 if d["choice"] in KEYS else None,
    )
    if (
        not cfg.get("version")
        or receiver != cfg.get("receiver")
        or context != cfg.get("context")
        or a not in (500, 1000)
    ):
        return dict(out, status="REVIEW", reason="rule_missing_or_not_applicable")
    if d["choice"] not in KEYS or d.get("flags"):
        return dict(out, status="REVIEW", reason="insufficient_or_conflicting_evidence")
    return dict(
        out,
        status="ALERT" if out["estimated_m"] < a else "WITHIN_GRID",
        reason="simulated_granularity_only",
    )


def calibration(training, method):
    # Only the calibration block. Maximize correct accepted matches and reject controls.
    data = [(raw(r, method), truth) for r, truth in training]
    n = sum(t != "X" for r, t in data)
    b = len(data) - n
    assert n and b
    levels = (
        [0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46, 0.50]
        if method != "binary"
        else [-4, -2, -1, 0, 0.5, 1, 2, 3, 4]
    )
    margins = (
        [0.01, 0.025, 0.04, 0.055, 0.075, 0.10, 0.14, 0.18, 0.22]
        if method != "binary"
        else [0.01, 0.05, 0.1, 0.25, 0.5, 1, 1.5]
    )
    best = None
    for a in levels:
        for gap in margins:
            accepted = [
                (r["top"], t)
                for r, t in data
                if r["stable"] and r["score"] >= a and r["margin"] >= gap
            ]
            hits = sum(k == t for k, t in accepted)
            err = sum(k != t and t != "X" for k, t in accepted)
            fa = sum(t == "X" for k, t in accepted)
            objective = 0.5 * ((hits - 2 * err) / n + (1 - fa / b))
            cand = (objective, -fa, -err, hits, gap, a)
            if best is None or cand > best:
                best = cand
    return dict(
        min_score=best[-1],
        min_gap=best[-2],
        calibration_objective=round(best[0], 8),
        n_main=n,
        n_absent=b,
    )


def details(x, r, method, cut):
    d = decide(raw(r, method), cut)
    d["forward"] = {k: round(llr(r, k, "forward"), 6) for k in KEYS}
    d["reverse"] = {k: round(llr(r, k, "reverse"), 6) for k in KEYS}
    d["queries"] = r["evidence"]
    d["caption"] = r["caption"]
    d["reference_box_candidates"] = r["cv"][d["top"]]["regions"]
    d["simulation"] = {
        k: policy(d, k, "sim01", "north_up_four_grid") for k in DEFAULT_RULES["grids"]
    }
    return d
