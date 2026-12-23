"""Extract identity-blind spatial consistency and query-only named evidence. No key or choice inputs."""

import re

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
K = "ABCD"


def img(p):
    with Image.open(p) as im:
        return np.asarray(ImageOps.autocontrast(im.convert("RGB"), cutoff=1).convert("L"))


def nameok(s, text):
    s = s.strip().strip("。")
    if not 1 < len(s) < 35 or s in (
        "地物",
        "地物名称",
        "北向上航片",
        "航拍图",
        "航片",
        "航拍影像",
        "地物名",
        "图片",
        "图像",
        "目标",
        "道路或河道",
    ):
        return False
    return s in text or any(
        s[i : i + 2] in text
        and s[i : i + 2]
        not in (
            "东南",
            "西北",
            "西南",
            "东北",
            "北侧",
            "东侧",
            "南侧",
            "西侧",
            "一处",
            "一条",
            "一片",
            "两侧",
            "中间",
            "有一",
            "可见",
            "一个",
        )
        for i in range(len(s) - 1)
    )


def window(cx, cy, w=144):
    l = max(0, min(576 - w, round(cx - w / 2)))
    t = max(0, min(576 - w, round(cy - w / 2)))
    return [l, t, l + w, t + w]


def targets(orig, pts, caption):
    # Constrain recovery to an unambiguous 4-number rectangle. No invented names or missing vertices.
    items = []

    def add(name, sentence, source, cx, cy, raw):
        if nameok(name, sentence) and 0 <= cx <= 576 and 0 <= cy <= 576:
            items.append(
                dict(label=name, sentence=sentence, source=source, xyxy=window(cx, cy), original=raw)
            )

    for p in pts:
        s = p["response"].replace("，", ",")
        m = re.search(r'"point_2d"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]', s)
        v = re.search(r'"label"\s*:\s*"([^"]+)"', s)
        if not (m and v):
            continue
        cx, cy = map(int, m.groups())
        assert p["sentence"] in caption
        add(v[1], p["sentence"], "point", cx * 576 / 448, cy * 576 / 448, [cx, cy])
    for o in re.findall(r"\{[^{}]*\}", orig["text"].replace("，", ",")):
        q = re.search(
            r'"bbox_2d"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*"([^"]+)"\s*)?\]',
            o,
        )
        if not q:
            continue
        names = re.findall(r'"label"\s*:\s*"([^"]+)"', o)
        if q[5]:
            names.append(q[5])
        if len(set(names)) != 1:
            continue
        name = names[0]
        box = [int(x) for x in q.groups()[:4]]
        x, y, X, Y = box
        if not (
            0 <= x < X <= 448
            and 0 <= y < Y <= 448
            and min(X - x, Y - y) >= 7
            and (X - x) * (Y - y) < 0.55 * 448**2
        ):
            continue
        sn = [t + "。" for t in caption.split("。") if t and nameok(name, t)]
        if not sn:
            continue
        add(
            name,
            max(sn, key=lambda s: int(name in s)),
            "recovered_box" if q[5] else "box",
            (x + X) * 288 / 448,
            (y + Y) * 288 / 448,
            box,
        )
    return items


def field(a, f, sigma):
    x = cv.resize(a, None, fx=f, fy=f, interpolation=cv.INTER_AREA).astype(np.float32)
    x = cv.GaussianBlur(x, (0, 0), sigma)
    g = cv.merge([cv.Sobel(x, cv.CV_32F, 1, 0), cv.Sobel(x, cv.CV_32F, 0, 1)])
    return g / np.sqrt((g * g).sum(2, keepdims=True) + 12**2)


def best(r, q, f):
    if np.std(q) < 0.003:
        return 0.0, [0, 0]
    _, v, _, (u, w) = cv.minMaxLoc(cv.matchTemplate(r, q, cv.TM_CCORR_NORMED))
    return round(v, 6), [int(u / f), int(w / f)]


def root(a):
    a = cv.createCLAHE(clipLimit=2.0, tileGridSize=(10, 10)).apply(a)
    k, d = cv.SIFT_create(nfeatures=1200, contrastThreshold=0.025).detectAndCompute(a, None)
    if d is None:
        return None
    return np.array([x.pt for x in k], np.float32), np.sqrt(d / (d.sum(1, keepdims=True) + 1e-8))


def geometric(q, r):
    empty = dict(count=0, shift=None, spread=0, pairs=[])
    if q is None or r is None or min(len(q[0]), len(r[0])) < 3:
        return empty
    matcher = cv.BFMatcher(cv.NORM_L2)
    a = matcher.knnMatch(q[1], r[1], k=2)
    b = matcher.match(r[1], q[1])
    # Mutual correspondences and a fixed-scale, north-up translation vote.
    pairs = [
        (i.queryIdx, i.trainIdx)
        for i, j in a
        if i.distance < 0.84 * j.distance and b[i.trainIdx].trainIdx == i.queryIdx
    ]
    if len(pairs) < 2:
        return empty
    qxy = np.stack([q[0][i] for i, j in pairs])
    rxy = np.stack([r[0][j] for i, j in pairs])
    off = rxy - qxy
    possible = ((off >= -9) & (off <= 233)).all(1)
    if not possible.any():
        return empty
    qxy = qxy[possible]
    rxy = rxy[possible]
    off = off[possible]
    d = ((off[:, None, :] - off[None, :, :]) ** 2).sum(-1)
    idx = np.argmax((d <= 7**2).sum(-1))
    keep = d[idx] <= 7**2
    med = np.median(off[keep], axis=0)
    keep = ((off - med) ** 2).sum(1) <= 7**2
    if not keep.any():
        return empty
    ix = []
    seen = set()
    for j in np.flatnonzero(keep):
        cell = tuple((qxy[j] // 12).astype(int))
        if cell not in seen:
            ix.append(j)
            seen.add(cell)
    points = np.concatenate([qxy[ix], rxy[ix]], axis=1).round().astype(int)
    span = float(np.linalg.norm(np.ptp(qxy[ix], axis=0)))
    return dict(
        count=len(ix),
        shift=np.median(off[ix], axis=0).round(2).tolist(),
        spread=round(span, 1),
        pairs=points[:22].tolist(),
    )


def nearest_roi(r, q, bb, shift):
    x, y, X, Y = [t // 2 for t in bb]
    i, j = map(lambda v: round(v / 2), shift)
    l = max(0, x + i - 5)
    t = max(0, y + j - 5)
    val, (u, v) = best(r[t : Y + j + 5, l : X + i + 5], q[y:Y, x:X], 0.5)
    return val, [l * 2 + u, t * 2 + v, l * 2 + u + (X - x) * 2, t * 2 + v + (Y - y) * 2]


def multi(a):
    f = field(a, 0.5, 1.8)
    c = field(a, 0.25, 1.3)
    fine = field(a, 0.5, 0.85)
    return f, c, fine, root(a)


def tile(q, r, off):
    x, y = [max(0, min(round(t / 2), 112)) for t in off]
    v = r[y : y + 288, x : x + 288]

    def sum16(z):
        return np.sum(z.reshape(4, 72, 4, 72, 2), axis=(1, 3, 4), dtype=np.float64).reshape(-1)

    d = sum16(q * v) / np.sqrt(sum16(q * q) * sum16(v * v) + 0.0001)
    return np.round(d, 5).tolist()


def one(x, base, grounds, points, legacy):
    a = img(base / x["query"])
    f, c, hi, kp = multi(a)
    ev = targets(grounds[x["query"]], points[x["query"]], x["text"])
    rec = legacy.get(x["id"])
    result = {}
    for k in K:
        r, s, fast, kref = multi(img(base / x["refs"][k]))
        primary, off = best(r, f, 0.5)
        coarse, o2 = best(s, c, 0.25)
        detail, o3 = best(fast, hi, 0.5)
        geo = geometric(kp, kref)
        zones = tile(f, r, off)
        local = [nearest_roi(r, f, b["xyxy"], off) for b in ev]
        result[k] = dict(
            g=primary,
            d=off,
            coarse=coarse,
            d2=o2,
            detail=detail,
            d3=o3,
            sift=geo,
            tiles=zones,
            local=local,
        )
    signals = None
    if rec is not None:
        b = rec["variants"]["B"]
        signals = {o: b[o] for o in [K, K[::-1]]}
    return dict(id=x["id"], text=x["text"], evidence=ev, vis=result, signals=signals)
