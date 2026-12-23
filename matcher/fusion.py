"""AGM-23.2. Score the visual match and the evidence separately. Input is a blind feature record."""

import math

K = "ABCD"
DEFAULTS = dict(min_global=0.15, min_gap=0.045, min_detail=0.085, min_local=0.12, min_local_gap=0.020)


def rank(v):
    ks = sorted(v, key=lambda k: -v[k])
    return ks[0], v[ks[0]] - v[ks[1]]


def assess(x, params=None, ablation="full"):
    p = DEFAULTS if params is None else params
    z = x["vis"]
    signals = x.get("signals")
    scores = {}
    geo = {}
    consensus = {}
    for k, a in z.items():
        sift = a["sift"]
        agree = lambda b: math.dist(a["d"], b) <= 10.0
        votes = int(agree(a["d2"])) + int(agree(a["d3"]))
        consistent = (
            sift["count"] >= 3
            and sift["spread"] >= 60
            and sift["shift"] is not None
            and agree(sift["shift"])
        )
        consensus[k] = (votes, consistent)
        visual = 0.49 * a["g"] + 0.26 * a["detail"] + 0.25 * a["coarse"]
        geo[k] = visual + (0.026 if consistent else 0.0)

    def combine(order=None):
        def signal(k):
            if not signals or ablation == "without_logit":
                return 0
            if order:
                return signals[order][k]
            return sum(signals[o][k] for o in (K, K[::-1])) * 0.5

        return {k: geo[k] + 0.014 * math.tanh(0.5 * signal(k)) for k in K}

    scores = combine()
    best, gap = rank(scores)
    a = z[best]
    agree, consistent = consensus[best]
    gtop, ggap = rank({k: z[k]["g"] for k in K})
    narrow = rank({k: z[k]["detail"] for k in K})[0]
    wide = rank({k: z[k]["coarse"] for k in K})[0]
    tile_votes = sum(y >= 0.12 for y in a["tiles"])
    reason = []
    if any(rank(combine(order))[0] != best for order in [K, K[::-1]]):
        reason.append("order_conflict")
    if gtop != best or (best not in (narrow, wide) and not consistent):
        reason.append("scale_rank_conflict")
    if agree < 1 and not consistent:
        reason.append("translation_mismatch")
    if tile_votes < 4 and not consistent:
        reason.append("insufficient_spatial_coverage")
    strict = a["g"] >= p["min_global"] and a["detail"] >= p["min_detail"] and gap >= p["min_gap"]
    backup = consistent and a["g"] >= 0.105 and a["detail"] >= 0.060 and gap >= 0.026
    if not consistent and math.dist(a["d"], a["d3"]) > 16 and a["g"] < 0.22:
        reason.append("fine_shift_conflict")
    # Additional support needed below the primary score cut: large lead, dispersed spatial agreement and feature evidence later.
    reinforced = (
        a["g"] >= 0.12
        and a["detail"] >= 0.080
        and gap >= 0.055
        and tile_votes >= 8
        and math.dist(a["d"], a["d3"]) <= 16
        and agree >= 1
    )
    if not (strict or backup or reinforced):
        reason.append("ambiguous_geometry")
    support = []
    for i, e in enumerate(x["evidence"]):
        if ablation == "without_points" and e["source"] == "point":
            continue
        if (
            ablation == "without_repair"
            and e["source"] != "point"
            and (
                e["source"] == "recovered_box"
                or min(e["original"][2] - e["original"][0], e["original"][3] - e["original"][1]) < 22
            )
        ):
            continue
        score, ref = a["local"][i]
        margin = score - max(t["local"][i][0] for k, t in z.items() if k != best)
        if score < p["min_local"] or margin < p["min_local_gap"]:
            continue
        support.append({**e, "reference_box": ref, "score": score, "margin": round(margin, 6)})
    support.sort(key=lambda e: -e["margin"])
    if support:
        # Do not double count overlapping proposals for the same target.
        support = [support[0]] + [
            v for v in support[1:] if math.dist(support[0]["xyxy"][:2], v["xyxy"][:2]) >= 96
        ]
    geometric = best if not reason else "?"
    if reinforced and not (strict or backup) and len(support) < 2:
        reason.append("weak_geometry_needs_two_regions")
    if not support:
        reason.append("no_supported_named_feature")
    choice = best if not reason else "?"
    return dict(
        id=x["id"],
        choice=choice,
        top=best,
        candidates=choice if choice in K else K,
        reasons=reason,
        spatial_choice=geometric,
        evidence=support[:2],
        scores=scores,
        margin=round(gap, 6),
        gradient_gap=round(ggap, 6),
        shift=a["d"],
        coherent_scales=agree,
        tiles=tile_votes,
        sift_verified=consistent,
    )


def verdict(d, arm):
    if d["choice"] == "?" or not d["evidence"] or arm not in ("SIM-P1", "SIM-S1"):
        return "REVIEW"
    return "ALERT" if arm == "SIM-P1" else "WITHIN_GRID"
