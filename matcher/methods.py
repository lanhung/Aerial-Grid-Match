"""Predeclared rules for the native BF16 rerun. No answer files or reference labels."""

import math
import statistics

K = "ABCD"
MODES = ("B", "mask_primary", "mask_control", "drop_direction", "drop_control", "C_text")
AUX = ("no_logit", "global_only", "forward_only")
MAIN = ("prototype", "coordinate", "single", "whole")
METHODS = MAIN + ("coordinate_A", "whole_rotation") + AUX
RULES = {
    "version": "AGM-23.1",
    "recipient": "sim01",
    "reference": "four_2019_north_up",
    "grid_m": {"SIM-P1": 1000, "SIM-S1": 500},
    "estimated_unique_m": 500,
}
GRID = {
    "min_score": [0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46, 0.50],
    "min_gap": [0.01, 0.025, 0.04, 0.055, 0.075, 0.10, 0.14, 0.18, 0.22],
}


def rank(v):
    order = sorted(v, key=lambda k: -v[k])
    top = order[0]
    return dict(top=top, score=v[top], gap=v[top] - v[order[1]], scores=v)


def raw(r, m="prototype", mode="B"):
    if m == "single":
        if r["single"] is None:
            return dict(top="?", score=None, gap=None, scores={}, block=["target_missing"])
        return dict(**rank({k: a["score"] for k, a in r["single"]["matches"].items()}), block=[])
    if m.startswith("whole"):
        z = r["whole"] if m == "whole_rotation" else r["whole"][:1]
        v = {k: statistics.mean(x["log_probs"][k] for x in z) for k in K + "X"}
        return dict(**rank(v), block=[])
    src = r["variants"][mode]
    cv = src.get("cv", r["variants"]["B"]["cv"])

    def val(k, order):
        a = cv[k]
        g = a["global_corr"]
        if m == "global_only":
            return g
        spatial = 0.68 * g + 0.32 * statistics.mean(u["aligned"] for u in a["regions"])
        if m == "no_logit":
            return spatial
        v = src[order][k] if order else (src[K][k] + src[K[::-1]][k]) * 0.5
        return spatial + 0.055 * math.tanh(v / 2)

    def ranks(order=None):
        return rank({k: val(k, order) for k in K})

    z = ranks(K if m == "forward_only" else None)
    issues = []
    if m == "prototype" and any(ranks(order)["top"] != z["top"] for order in [K, K[::-1]]):
        issues.append("order_conflict")
    # Never certify a fallback-only localization as a text-supported alert.
    if m != "global_only":
        matched = [c["aligned"] for e, c in zip(r["ev"], cv[z["top"]]["regions"]) if "label" in e]
        if not matched:
            issues.append("no_named_region")
        elif max(matched) < 0.12:
            issues.append("weak_local_geometry")
    return dict(**z, block=issues)


def rule(choice, arm):
    if arm not in RULES["grid_m"] or choice not in tuple(K):
        return "REVIEW"
    return "ALERT" if RULES["estimated_unique_m"] < RULES["grid_m"][arm] else "WITHIN_GRID"


def decision(z, cut, arm):
    f = list(z["block"])
    if z["top"] == "X":
        f.append("no_candidate")
    if cut and z["top"] in tuple(K):
        if z["score"] < cut["min_score"]:
            f.append("low_score")
        if z["gap"] < cut["min_gap"]:
            f.append("low_margin")
    c = "?" if f else z["top"]
    return dict(
        **z,
        flags=f,
        choice=c,
        candidates=K if c == "?" else c,
        decision=rule(c, arm),
        policy_pair={a: rule(c, a) for a in RULES["grid_m"]},
    )


def tune(rows, method):
    data = [(raw(r, method), t) for r, t in rows]
    n = sum(t != "X" for _, t in data)
    absent = len(data) - n
    assert (n, absent) == (64, 7)
    best = None
    for s in GRID["min_score"]:
        for g in GRID["min_gap"]:
            chosen = [
                (z["top"], t) for z, t in data if not z["block"] and z["score"] >= s and z["gap"] >= g
            ]
            valid = sum(a == b for a, b in chosen)
            wrong = sum(a != b and b != "X" for a, b in chosen)
            false = sum(b == "X" for _, b in chosen)
            candidate = (
                0.5 * ((valid - 2 * wrong) / n + 1 - false / absent),
                -false,
                -wrong,
                valid,
                g,
                s,
            )
            if best is None or candidate > best:
                best = candidate
    return dict(min_score=best[-1], min_gap=best[-2], objective=round(best[0], 8))


def outputs(r, arm, coord, cuts):
    out = {}
    for m in METHODS:
        if m in ("coordinate", "coordinate_A"):
            c = coord["A" if m == "coordinate_A" else "B"]
            z = dict(
                top=c,
                score=None,
                gap=None,
                scores={},
                block=["no_explicit_coordinates"] if c == "?" else [],
            )
        else:
            z = raw(r, m)
        out[m] = decision(z, cuts.get(m, cuts["prototype"] if m in AUX else None), arm)
    for mode in MODES[1:]:
        if mode in r["variants"]:
            out[mode] = decision(raw(r, "prototype", mode), cuts["prototype"], arm)
    return out
