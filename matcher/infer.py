"""Local native Qwen2.5-VL 7B, one whole-board control and eight Y/N contrasts per variant."""

import torch
from PIL import Image

from .regions import MODES, K, cv_scores, paired, single, texts, windows

letters = "ABCDX"
wholetext = "Q为待查航片，A至D为四幅候选。不同年份，北向上，Q覆盖范围较小。说明：{} 对比河流、路网、建筑轮廓，Q最可能位于哪幅候选图？如均不匹配选X。只返回一个大写字母。"
testtext = "左上Q是待查图，R是Q的局部，其余1至4是不同候选。北向上，跨年，Q比参照覆盖范围小。说明：{} 道路、河道、建筑形状和相对方位是否支持Q落在候选{}内？只答Y或N。"


def token(g, x):
    v = g.proc.tokenizer.encode(x, add_special_tokens=False)
    assert len(v) == 1
    return v[0]


def logits(g, hidden, alphabet):
    # Exact output rows in FP32. Logit differences equal log probability differences.
    rows = g.model.lm_head.weight[[token(g, k) for k in alphabet]].float()
    return hidden[:, -1, :].float() @ rows.T


def direct(g, ims, txt, alphabet):
    batch = g.enc(ims, txt)
    return logits(g, g.model.model(**batch, use_cache=False).last_hidden_state, alphabet)


def contrast(g, ims, txt):
    prompts = [testtext.format(t, 1) for t in txt]
    b = g.enc(ims, prompts)
    # Copy the common prefix including the board to four independent KV branches.
    probes = g.proc.tokenizer(
        [g.chat(testtext.format(txt[0], i)) for i in range(1, 5)], return_tensors="pt", padding=False
    ).input_ids
    changed = (probes != probes[:1]).any(0).nonzero().flatten()
    assert len(changed) == 1
    n = probes.shape[-1] - changed.item()
    assert (b.input_ids[:, -n:] == probes[0, -n:].cuda()).all()
    suffix = probes[:, -n:].cuda().repeat(len(txt), 1)
    pre = g.model.model(
        input_ids=b.input_ids[:, :-n],
        attention_mask=b.attention_mask[:, :-n],
        pixel_values=b.pixel_values,
        image_grid_thw=b.image_grid_thw,
        use_cache=True,
    )
    kv = pre.past_key_values
    kv.batch_repeat_interleave(4)
    end = g.model.model(
        input_ids=suffix,
        attention_mask=b.attention_mask.repeat_interleave(4, 0),
        past_key_values=kv,
        cache_position=torch.arange(b.input_ids.shape[1] - n, b.input_ids.shape[1], device="cuda"),
        use_cache=True,
    )
    yn = logits(g, end.last_hidden_state, "YN")
    return (yn[:, 0] - yn[:, 1]).reshape(len(txt), 4)


def sanity(g):
    ims = [Image.new("RGB", (336, 224), v) for v in ["gray", "blue"]]
    txt = ["可见支路，东侧分布浅顶建筑。", "狭长河湾在农田以东。道路有支路。"]
    a = contrast(g, ims, txt)
    b = direct(
        g,
        [im for im in ims for i in K],
        [testtext.format(t, i) for t in txt for i in range(1, 5)],
        "YN",
    )
    delta = (a - (b[:, 0] - b[:, 1]).reshape(2, 4)).abs().max().item()
    g.say("KV vs direct on fixtures: max absolute delta", round(delta, 6))
    return delta


def simple(g, ims, txt):
    b = direct(
        g,
        [im for im in ims for _ in K],
        [testtext.format(t, i) for t in txt for i in range(1, 5)],
        "YN",
    )
    return (b[:, 0] - b[:, 1]).reshape(len(txt), 4)


def one(g, x, ground, base, fn):
    q = g.img(base / x["query"])
    refs = {k: g.img(base / x["refs"][k]) for k in K}
    ev, ctrl, obj = windows(q, ground["objects"])
    row = {
        "id": x["id"],
        "query": x["query"],
        "text": x["text"],
        "targets": ground["objects"],
        "ev": ev,
        "control": ctrl,
        "single": single(q, refs, obj),
    }
    # Direct whole-frame decision uses all reference images with the same VLM.
    orders = [K[i:] + K[:i] for i in range(4)]
    wi = [g.board([(q, "Q")] + [(refs[k], l) for l, k in zip(K, order)]) for order in orders]
    logits = direct(g, wi, [wholetext.format(x["text"])] * 4, letters).log_softmax(1).cpu().tolist()
    row["whole"] = [
        {"order": order, "log_probs": dict(zip(order + "X", vec))} for order, vec in zip(orders, logits)
    ]
    texts1 = texts(x["text"], x["short"])
    row["variants"] = {}
    feeds = []
    prompts = []
    names = []
    for mode in MODES:
        if mode not in texts1:
            continue
        im = paired(q, ev[0]["xyxy"], ctrl, mode)
        item = {"caption": texts1[mode]}
        if mode in ("B", "mask_primary", "mask_control"):
            item["cv"] = cv_scores(im, refs, ev)
        row["variants"][mode] = item
        for order in [K, K[::-1]]:
            wi = g.board(
                [(im, "Q"), (im.crop(ev[0]["xyxy"]), "R")]
                + [(refs[k], str(i + 1)) for i, k in enumerate(order)],
                3,
                112,
            )
            feeds.append(wi)
            prompts.append(texts1[mode])
            names.append((mode, order))
    frames = []
    for j in range(0, len(feeds), 12 if fn == contrast else 3):
        frames += (
            fn(
                g,
                feeds[j : j + (12 if fn == contrast else 3)],
                prompts[j : j + (12 if fn == contrast else 3)],
            )
            .cpu()
            .tolist()
        )
    for (mode, order), vec in zip(names, frames, strict=True):
        row["variants"][mode][order] = dict(zip(order, vec))
    return row
