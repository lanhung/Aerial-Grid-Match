"""Query-side target windows and same-area comparison. Functions field and cv_scores follow the v0.2 implementation."""

import re

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
K = "ABCD"
MODES = ["B", "mask_primary", "mask_control", "drop_direction", "drop_control", "C_text"]


def box_at(x, y, w, h):
    x, y = max(0, min(round(x - w / 2), 576 - w)), max(0, min(round(y - h / 2), 576 - h))
    return [x, y, x + w, y + h]


def evidence(im, boxes):
    # Convert broad model proposals into reproducible detail windows. Keep the source distinct.
    a = np.array(im.convert("L"))
    g = cv.cornerMinEigenVal(a, blockSize=7)
    score = cv.boxFilter(g, -1, (132, 132), normalize=True, borderType=cv.BORDER_CONSTANT)
    score[:80, :] = score[496:, :] = 0
    score[:, :80] = score[:, 496:] = 0
    out = []
    for b in boxes:
        if b:
            x, y, X, Y = b
            roi = box_at((x + X) / 2, (y + Y) / 2, min(184, max(100, X - x)), min(184, max(100, Y - y)))
            source = "Qwen-window"
        else:
            _, _, _, (cx, cy) = cv.minMaxLoc(score)
            roi = box_at(cx, cy, 160, 160)
            source = "corner-fallback"
        x, y, X, Y = roi
        score[max(y - 50, 0) : Y + 50, max(x - 50, 0) : X + 50] = 0
        out.append(dict(xyxy=roi, source=source))
    return out


DIR = re.compile(
    r"(?:东北|西北|东南|西南|[东西南北上下左右])(?:方向|侧|方|角|边|端|部|面|岸|段|向)?|中间|中央|两侧|一侧|对面|旁边|附近|之间|沿着|朝向|斜穿|横穿|纵贯|相邻|[旁沿向内外]"
)


def field(im):
    a = cv.resize(
        np.asarray(im.convert("L")), None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA
    ).astype("float32")
    a = cv.GaussianBlur(a, (7, 7), 1.8)
    g = np.dstack([cv.Sobel(a, cv.CV_32F, 1, 0), cv.Sobel(a, cv.CV_32F, 0, 1)])
    return g / np.sqrt(np.sum(g * g, axis=2, keepdims=True) + 144)


def match(ref, patch):
    if float(np.std(patch)) < 0.005:
        return 0.0, [0, 0]
    _, s, _, (i, j) = cv.minMaxLoc(cv.matchTemplate(ref, patch, cv.TM_CCORR_NORMED))
    return round(float(s), 6), [2 * i, 2 * j]


def cv_scores(q, refs, ev):
    a = field(q)
    ret = {}
    for k, img in refs.items():
        r = field(img)
        glob, (dx, dy) = match(r, a)
        parts = []
        for e in ev:
            x, y, X, Y = [z // 2 for z in e["xyxy"]]
            crop = a[y:Y, x:X]
            s, b = match(r, crop)
            l, u = max(0, x + dx // 2 - 6), max(0, y + dy // 2 - 6)
            v, ij = match(r[u : Y + dy // 2 + 6, l : X + dx // 2 + 6], crop)
            i, j = 2 * l + ij[0], 2 * u + ij[1]
            parts.append(
                dict(single=s, position=b, aligned=v, ref_box=[i, j, i + 2 * (X - x), j + 2 * (Y - y)])
            )
        ret[k] = dict(global_corr=glob, shift=[dx, dy], regions=parts)
    return ret


def area(v):
    return (v[2] - v[0]) * (v[3] - v[1])


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def control(boxes):
    a, b = boxes
    w = a[2] - a[0]
    h = a[3] - a[1]
    pool = [[i, j, i + w, j + h] for i in range(0, 577 - w, 8) for j in range(0, 577 - h, 8)]
    pool = [r for r in pool if overlap(a, r) == overlap(b, r) == 0]
    assert pool
    # Nearest available non-evidence area, fixed before looking at scores.
    best = min(pool, key=lambda c: (c[0] - a[0]) ** 2 + (c[1] - a[1]) ** 2)
    assert area(best) == area(a)
    return best


def windows(im, objects):
    good = [
        o
        for o in objects
        if o["valid"] and min(o["box"][2] - o["box"][0], o["box"][3] - o["box"][1]) >= 28
    ]
    selected = good[:1]
    if len(good) == 2 and overlap(*[o["box"] for o in good]) < 0.6 * min(area(o["box"]) for o in good):
        selected = good
    ev = evidence(im, ([o["box"] for o in selected] + [None, None])[:2])
    for e, o in zip(ev, selected):
        e.update(label=o["label"], object=o["box"])
    return ev, control([e["xyxy"] for e in ev]), good[0] if good else None


def single(im, refs, obj):
    # Exactly one automatically named, bounded target. No full-image alignment, no other targets, no fallback.
    if not obj:
        return None
    patch = field(im.crop(obj["box"]))
    out = {}
    for k in K:
        v, p = match(field(refs[k]), patch)
        out[k] = {"score": v, "position": p}
    return {"label": obj["label"], "box": obj["box"], "matches": out}


def texts(text, short):
    marks = {i for a in DIR.finditer(text) for i in range(a.start(), a.end())}
    other = [i for i, c in enumerate(text) if i not in marks and c not in "，。；：、 ."]
    out = {"B": text, "mask_primary": text, "mask_control": text, "C_text": short}
    if not marks or len(other) < len(marks):
        return out
    # Remove exactly as many non-direction characters, preferring function words, not arbitrary prefixes.
    bland = "的了一处条有可见图中为是着在个几两块组多呈与和片状较色浅深"
    non = set(sorted(other, key=lambda i: (text[i] not in bland, i))[: len(marks)])
    drop = lambda idx: "".join(v for i, v in enumerate(text) if i not in idx)
    out["drop_direction"] = drop(marks)
    out["drop_control"] = drop(non)
    assert len(out["drop_direction"]) == len(out["drop_control"]) < len(text)
    return out


def paired(im, first, ctrl, mode):
    q = im.copy()
    if mode in ("mask_primary", "mask_control"):
        q.paste((127, 127, 127), first if mode == "mask_primary" else ctrl)
    return q
