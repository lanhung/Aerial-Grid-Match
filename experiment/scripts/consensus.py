"""Extra machine checks, not human or statistically independent evidence. No answer files."""

from qapi import DATA, D, inputs
from decision import raw, decide
from freeze import lines
from vision import feat, kp, vote
import json, math, time, concurrent.futures, statistics


def audit(x, r, cuts):
    t = time.perf_counter()
    q = feat((DATA / x["query"]).read_bytes())
    rs = {k: feat((DATA / p).read_bytes()) for k, p in x["candidates"].items()}

    def one(idx, name):
        v = vote({k: kp(q[idx], t[idx], idx == 1) for k, t in rs.items()}, name)
        return dict(
            choice=v["winner"],
            all={
                k: {f: r[f] for f in ("n", "score", "coverage", "shift")}
                for k, r in v["values"].items()
            },
            points=v["values"][v["winner"]]["points"] if v["winner"] else [],
        )

    a = one(0, "rootsift")
    f = decide(raw(r, "fusion"), cuts)
    b = f["choice"] if f["choice"] != "?" else None

    def within(k, v, ref):
        return bool(
            k
            and v["choice"] == k
            and ref
            and v["all"][k]["shift"]
            and math.dist(v["all"][k]["shift"], ref) <= 16
        )

    def bshift(k):
        return r["cv"][k]["shift"] if k and k == b else None

    c = None
    support = []
    if within(b, a, bshift(b)):
        support = ["RootSIFT", "fusion"]
        k = b
    else:
        c = one(1, "orb")
        k = None
        if within(b, c, bshift(b)):
            support = ["fusion", "ORB"]
            k = b
        elif a["choice"] and within(a["choice"], c, a["all"][a["choice"]]["shift"]):
            support = ["RootSIFT", "ORB"]
            k = a["choice"]
    regions = []
    for j, ev in enumerate(r["evidence"]):
        l, t0, u, v = ev["xyxy"]
        count = (
            sum(l <= i < u and t0 <= h < v for i, h in a["points"])
            if k and k == a["choice"]
            else 0
        )
        corr = {z: d["regions"][j]["aligned"] for z, d in r["cv"].items()}
        selected = corr.get(k)
        regions.append(
            dict(
                point_hits=count,
                local_corr=selected,
                source=ev["source"],
                supported=bool(
                    k
                    and selected >= 0.25
                    and selected - max(cor for z, cor in corr.items() if z != k) >= 0.05
                    and count >= 2
                    and ev["source"] == "Qwen-window"
                ),
            )
        )
    return dict(
        event_id=x["event_id"],
        first=a,
        second=b,
        third=c,
        agreed_choice=k,
        votes=support,
        needs_more_evidence=not all(p["supported"] for p in regions),
        regions=regions,
        human_review=False,
        seconds=round(time.perf_counter() - t, 4),
    )


if __name__ == "__main__":
    cuts = json.loads((D / "results/config.json").read_text("utf8"))["parameters"][
        "fusion"
    ]
    blind = {r["event_id"]: r for r in lines("pairs.jsonl") if r["mode"] == "B"}

    def process(x):
        return audit(x, blind[x["event_id"]], cuts)

    with (
        concurrent.futures.ThreadPoolExecutor(3) as pool,
        (D / "results/consensus.jsonl").open("w", encoding="utf8") as f,
    ):
        for n, r in enumerate(pool.map(process, inputs())):
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            f.flush()
            if n % 10 == 0:
                print(n + 1, flush=True)
