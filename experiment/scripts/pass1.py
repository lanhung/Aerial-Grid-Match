"""Independent whole-image control and local evidence proposals. Only anonymized inputs."""

from qapi import *
import re, sys


def locate(q, text):
    s = q.resize((448, 448), Image.Resampling.LANCZOS)
    prompt = (
        "这幅北向上的航片宽高均为448像素。说明："
        + text
        + " 依次定位第一句和第二句中最显著的地物。用左上角为原点，给出两个局部框，坐标在0到447像素内。只输出[[x1,y1,x2,y2],[x1,y1,x2,y2]]。"
    )
    a = api(s, prompt, n=66)
    vals = [int(x) for x in re.findall(r"\d+", a["response"])]
    boxes = []
    if len(vals) == 8:
        for i in (0, 4):
            b = [int(round(z * 576 / 448)) for z in vals[i : i + 4]]
            if (
                min(b) >= 0
                and max(b) <= 576
                and min(b[2] - b[0], b[3] - b[1]) >= 28
                and (b[2] - b[0]) * (b[3] - b[1]) < 576**2 * 0.72
            ):
                boxes.append(b)
            else:
                boxes.append(None)
    a["boxes"] = boxes or [None, None]
    return a


def main():
    out = D / "results/pass1.jsonl"
    done = (
        [json.loads(s) for s in out.read_text(encoding="utf8").splitlines()]
        if out.exists()
        else []
    )
    seen = {r["event_id"] for r in done}
    cache = {r["query"]: r["ground"] for r in done}
    with out.open("a", encoding="utf8") as f:
        for i, x in enumerate(inputs()):
            if x["event_id"] in seen:
                continue
            q = photo(x["query"])
            refs = {k: photo(p) for k, p in x["candidates"].items()}
            a = whole(q, refs, x["text"])
            if x["query"] not in cache:
                cache[x["query"]] = locate(q, x["text"])
            g = cache[x["query"]]
            d = dict(event_id=x["event_id"], query=x["query"], whole=a, ground=g)
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            f.flush()
            print(
                i + 1,
                a["response"],
                g["response"][:76].replace("\n", " "),
                g["boxes"],
                flush=True,
            )


if __name__ == "__main__":
    main()
