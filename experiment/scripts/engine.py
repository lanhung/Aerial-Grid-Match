"""Inference module: no scoring keys, coordinates, truth or site grouping."""

from qapi import *
import cv2 as cv, numpy as np, re, math

cv.setNumThreads(1)
KEYS = "ABCD"
VARIANTS = [
    "B",
    "mask_primary",
    "mask_control",
    "drop_direction",
    "drop_control",
    "C_text",
]


def box_at(x, y, w, h):
    x, y = (
        max(0, min(round(x - w / 2), 576 - w)),
        max(0, min(round(y - h / 2), 576 - h)),
    )
    return [x, y, x + w, y + h]


def evidence(im, boxes):
    # Convert broad model proposals into reproducible detail windows. Keep the source distinct.
    a = np.array(im.convert("L"))
    g = cv.cornerMinEigenVal(a, blockSize=7)
    score = cv.boxFilter(
        g, -1, (132, 132), normalize=True, borderType=cv.BORDER_CONSTANT
    )
    score[:80, :] = score[496:, :] = 0
    score[:, :80] = score[:, 496:] = 0
    out = []
    for b in boxes:
        if b:
            x, y, X, Y = b
            roi = box_at(
                (x + X) / 2,
                (y + Y) / 2,
                min(184, max(100, X - x)),
                min(184, max(100, Y - y)),
            )
            source = "Qwen-window"
        else:
            _, _, _, (cx, cy) = cv.minMaxLoc(score)
            roi = box_at(cx, cy, 160, 160)
            source = "corner-fallback"
        x, y, X, Y = roi
        score[max(y - 50, 0) : Y + 50, max(x - 50, 0) : X + 50] = 0
        out.append(dict(xyxy=roi, source=source))
    return out


def control_box(b):
    x, y, X, Y = b
    w, h = X - x, Y - y
    c = box_at(576 - (x + X) / 2, 576 - (y + Y) / 2, w, h)
    if min(X, c[2]) > max(x, c[0]) and min(Y, c[3]) > max(y, c[1]):
        c = box_at(0 if x + X > 576 else 576, 0 if y + Y > 576 else 576, w, h)
    assert (c[2] - c[0]) * (c[3] - c[1]) == w * h
    assert min(X, c[2]) <= max(x, c[0]) or min(Y, c[3]) <= max(y, c[1])
    return c


DIR = re.compile(
    r"(?:东北|西北|东南|西南|[东西南北上下左右])(?:方向|侧|方|角|边|端|部|面|岸|段|向)?|中间|中央|两侧|一侧|对面|旁边|附近|之间|沿着|朝向|斜穿|横穿|纵贯|相邻|[旁沿向内外]"
)


def text_pair(s):
    m = list(DIR.finditer(s))
    if not m:
        return None
    mask = set(i for a in m for i in range(a.start(), a.end()))
    other = [i for i, ch in enumerate(s) if i not in mask and ch not in "，。；：、 "]
    if len(mask) > len(other):
        return None

    # Counterfactual of same removal length at non-directional character positions.
    def drop(j):
        return "".join(ch for i, ch in enumerate(s) if i not in j)

    return drop(mask), drop(set(other[: len(mask)]))


def variant(q, txt, short, b, mode):
    if mode in ("mask_primary", "mask_control"):
        rect = b if mode == "mask_primary" else control_box(b)
        q = q.copy()
        q.paste((127, 127, 127), rect)
    if mode in ("drop_direction", "drop_control"):
        t = text_pair(txt)
        if t is None:
            return None
        txt = t[int(mode == "drop_control")]
    if mode == "C_text":
        txt = short
    return q, txt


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
                dict(
                    single=s,
                    position=b,
                    aligned=v,
                    ref_box=[i, j, i + 2 * (X - x), j + 2 * (Y - y)],
                )
            )
        ret[k] = dict(global_corr=glob, shift=[dx, dy], regions=parts)
    return ret


def binary(q, refs, txt, ev, order):
    crop = q.crop(ev[0]["xyxy"])
    im = board(
        [(q, "Q"), (crop, "R")] + [(refs[k], str(i + 1)) for i, k in enumerate(order)],
        3,
        112,
    )
    out = {}
    for i, k in enumerate(order):
        prompt = f"左上Q是待查图，R是Q的局部，其余1至4是不同候选。北向上，跨年，Q比参照覆盖范围小。说明：{txt} 道路、河道、建筑形状和相对方位是否支持Q落在候选{i + 1}内？只答Y或N。"
        r = api(im, prompt, "YN")
        r["delta"] = r["logp"]["Y"] - r["logp"]["N"]
        out[k] = r
    return out


def evaluate(x, loc, mode="B", swap=True, prior=None):
    q = photo(x["query"])
    refs = {k: photo(p) for k, p in x["candidates"].items()}
    ev = evidence(q, loc["boxes"])
    z = variant(q, x["text"], x["C_text"], ev[0]["xyxy"], mode)
    eid = x["event_id"]
    if z is None:
        return dict(event_id=eid, mode=mode, skip="no_matched_text_control")
    q, txt = z
    cvv = cv_scores(q, refs, ev)
    a = binary(q, refs, txt, ev, KEYS)
    b = binary(q, refs, txt, ev, KEYS[::-1]) if swap else None
    return dict(
        event_id=eid,
        mode=mode,
        evidence=ev,
        cv=cvv,
        caption=txt,
        forward=a,
        reverse=b,
        order=["ABCD", "DCBA"] if swap else ["ABCD"],
    )


def llr(item, k, direction="both"):
    f = item["forward"][k]["delta"]
    r = item.get("reverse")
    if not r or direction == "forward":
        return f
    return r[k]["delta"] if direction == "reverse" else (f + r[k]["delta"]) / 2


def values(item, method="fusion", direction="both"):
    d = {}
    for k in KEYS:
        c = item["cv"][k]
        rs = c["regions"]
        vis = llr(item, k, direction)
        spatial = 0.68 * c["global_corr"] + 0.32 * sum(b["aligned"] for b in rs) / 2
        if method == "single":
            d[k] = rs[0]["single"]
        elif method == "global":
            d[k] = c["global_corr"]
        elif method == "binary":
            d[k] = vis
        elif method == "visual":
            d[k] = spatial
        elif method == "fusion":
            d[k] = spatial + 0.055 * math.tanh(vis / 2)
        else:
            raise ValueError(method)
    return d
