"""Local demonstration. User-supplied photographs and model files remain local."""

import argparse
import base64
import hashlib
import html
import io
import json
import os
import re
import tempfile
from pathlib import Path

from .fusion import assess, verdict


def select(src):
    p = Path(src).resolve(strict=True)
    if not p.is_dir():
        raise ValueError("expected an input directory")
    paths = {}
    for name in ["query", "A", "B", "C", "D"]:
        found = [
            p / (name + "." + ext)
            for ext in ("jpg", "jpeg", "png")
            if (p / (name + "." + ext)).exists()
        ]
        if len(found) != 1:
            raise ValueError("provide one file for " + name)
        paths["Q" if name == "query" else name] = found[0]
    cap = p / "说明.txt"
    if cap.is_symlink() or cap.stat().st_size > 2400:
        raise ValueError("check caption file size")
    return paths, cap.read_text(encoding="utf-8-sig").strip()


def demo_html(d, y):
    from PIL import Image, ImageDraw

    esc = html.escape

    def preview(k):
        im = Image.open(d / (k + ".image")).convert("RGB")
        draw = ImageDraw.Draw(im)
        if k == "Q" or k == y["choice"]:
            for i, v in enumerate(y["evidence"]):
                draw.rectangle(
                    v["xyxy" if k == "Q" else "reference_box"],
                    outline=["#ffe441", "#39e4fa"][i],
                    width=5,
                )
        im.thumbnail((576, 576))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        img = base64.b64encode(buf.getvalue()).decode()
        return f'<figure class="{"active" if k == y["choice"] else ""}"><img alt="{k}" src="data:image/jpeg;base64,{img}"><figcaption>{k if k != "Q" else "待审图"}</figcaption></figure>'

    ev = "".join(
        "<li>"
        + esc(str(i + 1) + "　" + v["label"] + "　｜　" + v["sentence"])
        + "　局部对齐分 "
        + format(v["score"], ".3f")
        + "</li>"
        for i, v in enumerate(y["evidence"])
    )
    decision = {"REVIEW": "证据不足，保持未决", "ALERT": "模拟告警", "WITHIN_GRID": "模拟许可内"}[
        y["simulated_status"]
    ]
    status = "未决" if y["choice"] == "?" else y["choice"]
    s = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>单件证据核对</title>
 <style>*{box-sizing:border-box}body{max-width:1100px;margin:auto;padding:26px;background:#f5f7f5;color:#17354a;font:16px/1.7 "Microsoft YaHei",sans-serif}small{color:#087568;font-weight:bold}h1{font-size:27px}main{display:grid;grid-template-columns:1fr 1fr;gap:18px}section{display:grid;grid-template-columns:1fr 1fr;gap:6px}figure{position:relative;margin:0;padding:4px;background:white}figure.active{outline:4px solid #007668}img{width:100%;display:block}figcaption{position:absolute;top:10px;left:10px;background:#112e42;color:white;padding:1px 8px}footer{margin:22px 0;color:#526573;font-size:14px}@media(max-width:680px){main{display:block}section{margin-top:14px}}</style>"""
    s += (
        "<small>AERIAL GRID MATCH　/　AGM-23.2　/　单件模拟审查</small><h1>定位结果 "
        + esc(status)
        + "　·　"
        + decision
        + "</h1><p>"
        + esc(y["description"])
        + "</p>"
    )
    s += (
        "<main>"
        + preview("Q")
        + "<section>"
        + "".join(preview(k) for k in "ABCD")
        + "</section></main>"
    )
    s += "<p>模拟规则 " + esc(y["rule"]) + "　·　候选范围 " + esc(y["candidates"]) + "</p>"
    if ev:
        s += (
            "<p>图中黄色和青色框按下列顺序对应。框的位置由模型和图像匹配自动提出。</p><ol>"
            + ev
            + "</ol>"
        )
    if y["reasons"]:
        s += "<p>未决原因　" + esc(", ".join(y["reasons"])) + "</p>"
    return (
        s
        + "<footer>结果仅用于模拟实验。未决时保留四格。任何模拟判定均不构成真实业务放行许可。</footer></html>"
    )


def prepare(src, arm, d):
    from PIL import Image

    paths, txt = select(src)
    clauses = [p.strip() + "。" for p in txt.split("。") if p.strip()]
    if len(clauses) != 2 or len(txt) > 220 or re.search(r"(\d{5,}|EPSG|[XY]\s*=)", txt, re.I):
        raise ValueError("use two short sentences with Chinese periods, no coordinate fields")
    dig = {}
    for k, p in paths.items():
        n = 576 if k == "Q" else 800
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 12000000:
            raise ValueError("invalid input")
        data = p.read_bytes()
        im = Image.open(io.BytesIO(data))
        if im.format not in ("JPEG", "PNG") or im.size != (n, n) or im.getexif().get(274, 1) != 1:
            raise ValueError("invalid size or orientation " + k)
        im.verify()
        dig[k] = hashlib.sha256(data).hexdigest()
        (d / (k + ".image")).write_bytes(data)
    if len(set(dig.values())) != 5:
        raise ValueError("duplicate input file")
    item = dict(
        id="one",
        text="".join(clauses),
        clauses=clauses,
        query="Q.image",
        refs={k: k + ".image" for k in "ABCD"},
        rule=arm,
        digest=dig,
    )
    return item


def run(data, root, model_dir, compare):
    from PIL import Image

    from . import features
    from . import qwen as g

    with g.torch.inference_mode():
        g.load(model_dir)
        im = g.img(root / data["query"]).resize((448, 448), Image.Resampling.LANCZOS)
        txt = g.ask(data["clauses"], [im, im])
        pp = [
            dict(file=data["query"], i=i, sentence=t, response=z)
            for i, (z, t) in enumerate(zip(txt, data["clauses"], strict=True))
        ]
        obj = g.gen([data], [im])[0]
        ground = {"text": obj, "objects": g.extract(obj)}
        x = features.one(data, root, {data["query"]: ground}, {data["query"]: pp}, {})
        y = assess(x, ablation="without_logit")
        y.update(
            rule=data["rule"],
            simulated_status=verdict(y, data["rule"]),
            description=data["text"],
            profile="AGM-23.2/without_logit",
            input_sha256=data["digest"],
            scope="Research simulation only",
        )
        z = {"decision": y, "features": x, "model_output": {"objects": obj, "points": pp}}
        if compare:
            from . import infer, methods
            from .replay import CUTS

            data["short"] = data["clauses"][0]
            branch = infer.contrast if infer.sanity(g) < 0.35 else infer.simple
            rec = infer.one(g, data, ground, root, branch)
            mode = rec["variants"]["B"]
            x2 = dict(x, signals={o: mode[o] for o in ("ABCD", "DCBA")})
            z["bf16"] = {
                "raw": rec,
                "branch": branch.__name__,
                "with_logits": assess(x2),
                "methods": {
                    k: v
                    for k, v in methods.outputs(rec, data["rule"], {"A": "?", "B": "?"}, CUTS).items()
                    if k != "coordinate_A"
                },
            }
        return z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="Directory with query.jpg, A.jpg to D.jpg and 说明.txt"
    )
    parser.add_argument("output", type=Path, help="New directory for the private HTML report and JSON")
    parser.add_argument(
        "--model", required=True, type=Path, help="Local Qwen2.5-VL-7B-Instruct directory"
    )
    parser.add_argument("--arm", required=True, choices=["SIM-P1", "SIM-S1"])
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also evaluate the BF16 baselines, interventions and score fusion",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output directory")
    if not args.model.is_dir():
        parser.error("Local model directory missing")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        data = prepare(args.input, args.arm, d)
        result = run(data, d, args.model.resolve(), args.compare)
        page = demo_html(d, result["decision"])
        args.output.mkdir(mode=0o700, parents=True)
        (args.output / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
        )
        (args.output / "review.html").write_text(page, encoding="utf8")
        print("Choice", result["decision"]["choice"], "Report", args.output / "review.html")


if __name__ == "__main__":
    os.umask(0o077)
    main()
