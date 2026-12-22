import base64, json, time, io, os, hashlib, requests
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont

D = Path(__file__).resolve().parents[1]
DATA = D / "runtime/dev"
API = "http://127.0.0.1:" + str(int(os.getenv("AGM_PORT", "18769")))
sess = requests.Session()
sess.trust_env = False


def inputs():
    return [
        json.loads(x)
        for x in (DATA / "inputs.jsonl").read_text(encoding="utf8").splitlines()
    ]


def photo(p):
    with Image.open(DATA / p) as im:
        return ImageOps.autocontrast(im.convert("RGB"), cutoff=1)


def board(items, ncol, side=168):
    h = side * ((len(items) + ncol - 1) // ncol)
    b = Image.new("RGB", (side * ncol, h), "#ffffff")
    for i, (img, label) in enumerate(items):
        x = i % ncol * side
        y = i // ncol * side
        b.paste(
            img.resize((side - 2, side - 2), Image.Resampling.LANCZOS), (x + 1, y + 1)
        )
        if label:
            dd = ImageDraw.Draw(b)
            dd.rectangle((x, y, x + 21, y + 21), "black")
            dd.text(
                (x + 3, y), label, font=ImageFont.load_default(size=18), fill="white"
            )
    return b


def api(im, prompt, letters="", n=1):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=94)
    raw = buf.getvalue()
    uri = "data:image/jpeg;base64," + base64.b64encode(raw).decode()
    body = dict(
        model="qwen25vl",
        messages=[
            dict(
                role="user",
                content=[
                    dict(type="image_url", image_url=dict(url=uri)),
                    dict(type="text", text=prompt),
                ],
            )
        ],
        max_tokens=n,
        temperature=0,
        seed=20261222,
        cache_prompt=False,
    )
    if letters:
        body.update(
            logprobs=True,
            top_logprobs=40,
            grammar="root ::= " + " | ".join('"' + ch + '"' for ch in letters),
        )
    now = time.perf_counter()
    r = sess.post(API + "/v1/chat/completions", json=body, timeout=130)
    if not r.ok:
        raise RuntimeError((r.status_code, r.text[:480]))
    out = r.json()
    c = out["choices"][0]
    info = dict(
        response=c["message"]["content"].strip(),
        sec=round(time.perf_counter() - now, 4),
        tokens=out["usage"]["prompt_tokens"],
        input_hash=hashlib.sha256(raw + b"\0" + prompt.encode()).hexdigest(),
    )
    if letters:
        t = c["logprobs"]["content"][0]["top_logprobs"]
        info["logp"] = {
            a["token"]: a["logprob"] for a in t if a["token"] in set(letters)
        }
        if set(info["logp"]) != set(letters):
            raise ValueError((info, str(t)[:500]))
    return info


def whole(q, refs, text):
    im = board([(q, "Q")] + [(refs[k], k) for k in "ABCD"], 3)
    return api(
        im,
        "Q为待查航片，A至D为四幅候选。不同年份，北向上，Q覆盖范围较小。说明："
        + text
        + " 对比河流、路网、建筑轮廓，Q最可能位于哪幅候选图？如均不匹配选X。只返回一个大写字母。",
        "ABCDX",
    )


if __name__ == "__main__":
    x = inputs()[0]
    q = photo(x["query"])
    refs = {k: photo(p) for k, p in x["candidates"].items()}
    print(whole(q, refs, x["text"]))
    print(
        api(
            board([(q, ""), (refs["A"], "")], 2),
            "左图是否在右图范围内？只答Y或N。",
            "YN",
        )
    )
