"""Rotate whole-frame candidate positions. Remap back before averaging log probabilities."""

from qapi import *
import math, collections


def read(p):
    return (
        [json.loads(l) for l in p.read_text(encoding="utf8").splitlines()]
        if p.exists()
        else []
    )


def run():
    key = "ABCD"
    first = {r["event_id"]: r["whole"] for r in read(D / "results/pass1.jsonl")}
    fpath = D / "results/rotation.jsonl"
    done = {r["event_id"] for r in read(fpath)}
    with fpath.open("a", encoding="utf8") as out:
        for n, x in enumerate(inputs()):
            eid = x["event_id"]
            if eid in done:
                continue
            q = photo(x["query"])
            imgs = {k: photo(p) for k, p in x["candidates"].items()}
            runs = []
            vote = []
            for i in range(4):
                order = key[i:] + key[:i]
                m = dict(zip(key, order))
                m["X"] = "X"
                z = (
                    whole(q, {a: imgs[m[a]] for a in key}, x["text"])
                    if i
                    else first[eid]
                )
                runs.append(
                    dict(
                        order=order,
                        result=z,
                        mapped={m[k]: v for k, v in z["logp"].items()},
                    )
                )
                vote.append(m[z["response"]])
            avg = {k: sum(r["mapped"][k] for r in runs) / 4 for k in key + "X"}
            r = dict(
                event_id=eid,
                runs=runs,
                choices=vote,
                consistent=len(set(vote)) == 1,
                aggregate=avg,
                choice=max(avg, key=avg.get),
            )
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            print(n + 1, "mapped", "".join(vote), r["choice"], flush=True)


if __name__ == "__main__":
    run()
