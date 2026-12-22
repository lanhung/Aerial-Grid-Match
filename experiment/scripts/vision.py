"""Match anonymous images using only their RGB pixels. No source or label files read."""

import math

import cv2 as cv
import numpy as np

cv.setNumThreads(1)


def feat(p):
    """Decode JPEG bytes and compute the two keypoint descriptors and gradient field."""
    g = cv.imdecode(np.frombuffer(p, np.uint8), cv.IMREAD_GRAYSCALE)
    eq = cv.createCLAHE(2.0, (8, 8)).apply(g)

    def coords(detector, root):
        k, d = detector.detectAndCompute(eq, None)
        if d is not None and root:
            d = np.sqrt(d / (d.sum(axis=1, keepdims=True) + 1e-6))
        return np.float32([x.pt for x in k]), d

    sift = coords(cv.SIFT_create(nfeatures=1600, contrastThreshold=0.027), True)
    orb = coords(cv.ORB_create(nfeatures=1800, fastThreshold=10), False)
    # Independent directional gradient descriptor on a smoothed lower-resolution grid.
    a = cv.resize(g, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype(
        np.float32
    )
    a = cv.GaussianBlur(a, (5, 5), 1.15)
    x = cv.Sobel(a, cv.CV_32F, 1, 0)
    y = cv.Sobel(a, cv.CV_32F, 0, 1)
    norm = np.sqrt(x * x + y * y + 18**2)
    grad = np.stack([x / norm, y / norm], axis=2)
    return sift, orb, grad


def kp(q, r, orb):
    """Estimate a translation with a robust keypoint-consensus filter."""
    xy, d = q
    uv, e = r
    blank = {"score": 0, "shift": None, "points": [], "coverage": 0, "n": 0}
    if d is None or e is None or len(e) < 2:
        return blank
    hits = cv.BFMatcher_create(cv.NORM_HAMMING if orb else cv.NORM_L2).knnMatch(
        d, e, k=2
    )
    pairs = sorted(
        [
            (m.distance / n.distance, m.queryIdx, m.trainIdx)
            for m, n in hits
            if n.distance and m.distance < (0.83 if orb else 0.81) * n.distance
        ]
    )
    used = set()
    ix = []
    for v, i, j in pairs:
        if j not in used:
            ix.append([i, j])
            used.add(j)
    if len(ix) < 2:
        return blank
    a, b = np.array(ix).T
    f = xy[a]
    h = uv[b]
    delta = h - f
    ok = ((delta >= -22) & (delta <= 246)).all(axis=1)
    f = f[ok]
    delta = delta[ok]
    if len(f) < 2:
        return blank
    z = delta[:200, None, :] - delta[None, :, :]
    number = ((z * z).sum(axis=2) < 10**2).sum(axis=1)
    shift = delta[number.argmax()]
    for _ in range(2):
        mask = np.linalg.norm(delta - shift, axis=1) < 9
        if mask.sum() < 2:
            return blank
        shift = np.median(delta[mask], axis=0)
    points = f[mask]
    support = np.unique((points // 24).astype(int), axis=0)
    n = len(support)
    occupied = np.unique((points // 144).astype(int), axis=0)
    coverage = len(occupied)
    score = round(float(n * min(1, coverage / 3)), 3)
    return {
        "score": score,
        "n": n,
        "coverage": coverage,
        "shift": np.rint(shift).astype(int).tolist(),
        "points": np.rint(points).astype(int).tolist(),
    }


def dense(q, r):
    """Find the gradient-correlation peak and check its spatial coverage."""
    res = cv.matchTemplate(r[6:-6, 6:-6], q[8:-8, 8:-8], cv.TM_CCORR_NORMED)
    _, val, _, (x, y) = cv.minMaxLoc(res)
    shift = [(x - 2) * 4, (y - 2) * 4]
    a = q[8:-8, 8:-8]
    b = r[6 + y : 6 + y + 128, 6 + x : 6 + x + 128]

    def pool(u):
        return u.sum(axis=2).reshape(4, 32, 4, 32).sum(axis=(1, 3))

    cols = pool(a * b) / np.sqrt(pool(a * a) * pool(b * b) + 1e-4)
    pts = [
        (int(j * 128 + 96), int(i * 128 + 96)) for i, j in zip(*np.where(cols >= 0.30))
    ]
    return {"score": round(val, 5), "shift": shift, "coverage": len(pts), "points": pts}


def vote(values, method):
    """Apply the method-specific acceptance threshold and runner-up margin."""
    order = sorted(values, key=lambda k: -values[k]["score"])
    k = order[0]
    a = values[k]
    b = values[order[1]]["score"]
    if method == "gradient":
        ok = a["score"] >= 0.245 and a["score"] - b >= 0.055 and a["coverage"] >= 3
    else:
        minimum = 5 if method == "rootsift" else 7
        ok = a["score"] >= minimum and a["score"] >= b * 1.6 and a["coverage"] >= 2
    weak = a["score"] < (0.14 if method == "gradient" else 2)
    return {"winner": k if ok else None, "rank": order, "weak": weak, "values": values}


def match(q, ref):
    """Try RootSIFT and gradient agreement first, then consult ORB."""
    values = {"rootsift": {}, "gradient": {}, "orb": {}}
    for key in "ABCD":
        r = feat(ref[key])
        values["rootsift"][key] = kp(q[0], r[0], False)
        values["gradient"][key] = dense(q[2], r[2])
        values["orb"][key] = kp(q[1], r[1], True)
    votes = {m: vote(v, m) for m, v in values.items()}

    def agrees(m, n):
        k = votes[m]["winner"]
        if not k or votes[n]["winner"] != k:
            return False
        return (
            math.dist(votes[m]["values"][k]["shift"], votes[n]["values"][k]["shift"])
            <= 16
        )

    keep = None
    status = "uncertain"
    via = []
    for m, n in [("rootsift", "gradient"), ("rootsift", "orb"), ("gradient", "orb")]:
        if agrees(m, n):
            keep = votes[m]["winner"]
            via = [m, n]
            status = "unique"
            break
    if not keep and all(z["weak"] for z in votes.values()):
        status = "no_supported_match"
    shortlist = sorted({z["winner"] for z in votes.values() if z["winner"]})
    return {
        "status": status,
        "choice": keep,
        "shortlist": shortlist,
        "decision_by": via,
        "third_required": not agrees("rootsift", "gradient"),
        "votes": votes,
    }


def edges(path):
    """Return a half-resolution normalized gradient field."""
    a = cv.imdecode(np.frombuffer(path, np.uint8), cv.IMREAD_GRAYSCALE)
    a = cv.resize(a, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA).astype(
        np.float32
    )
    a = cv.GaussianBlur(a, (7, 7), 1.8)
    u = cv.Sobel(a, cv.CV_32F, 1, 0)
    v = cv.Sobel(a, cv.CV_32F, 0, 1)
    mag = np.sqrt(u * u + v * v + 12**2)
    return np.stack([u / mag, v / mag], axis=2)


def check(r, query_bytes, refs):
    """Refine registration locally around two proposed query regions."""
    k, t = r["site_id"], r["set_id"]
    q = edges(query_bytes)
    comps = {}
    ev = r["evidence"]
    for name in "ABCD":
        vals = r["scores"][name]
        # Use the whole-image gradient shift for all candidates. No look-up of the correct option.
        dx, dy = vals["gradient"]["shift"]
        ref = edges(refs[name])
        result = []
        for b in ev:
            x, y, X, Y = [round(v / 2) for v in b["bbox_xyxy"]]
            u = max(0, min(400 - X + x, x + dx // 2))
            v = max(0, min(400 - Y + y, y + dy // 2))
            l = max(0, u - 5)
            h = max(0, v - 5)
            score = cv.matchTemplate(
                ref[h : v + Y - y + 5, l : u + X - x + 5],
                q[y:Y, x:X],
                cv.TM_CCORR_NORMED,
            )
            _, best, _, (i, j) = cv.minMaxLoc(score)
            a = (i + l) * 2
            c = (j + h) * 2
            result.append(
                {
                    "xyxy": [a, c, a + (X - x) * 2, c + (Y - y) * 2],
                    "corr": round(best, 4),
                }
            )
        comps[name] = result
    side = []
    for j in [0, 1]:
        ranked = sorted("ABCD", key=lambda c: -comps[c][j]["corr"])
        best, second = [comps[c][j]["corr"] for c in ranked[:2]]
        gap = round(best - second, 4)
        side.append(
            {
                "top": ranked[0],
                "gap": gap,
                "passes": bool(best >= 0.25 and gap >= 0.05),
                "candidates": {c: comps[c][j] for c in "ABCD"},
            }
        )
    return {"site_id": k, "set_id": t, "regions": side}
