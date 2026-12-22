from decision import *
from qapi import D, inputs
import hashlib, json


def lines(n):
    return [
        json.loads(l)
        for l in (D / "results" / n).read_text(encoding="utf8").splitlines()
        if l.strip()
    ]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    key = json.loads((D / "data/cells.json").read_text("utf8"))
    fit = {k: r["true"] for k, r in key.items() if r["fold"] == "calibration"}
    b = {x["event_id"]: x for x in lines("pairs.jsonl") if x["mode"] == "B"}
    assert len(fit) == 71 and len(b) == 89 and set(b) == set(key)
    training = [(b[k], v) for k, v in fit.items()]
    cfg = {
        m: calibration(training, m)
        for m in ["fusion", "single", "global", "binary", "visual"]
    }
    weights = json.loads((D / "runtime/weights.json").read_text("utf8"))
    models = {f["rfilename"]: f["lfs"]["sha256"] for f in weights["files"]}
    files = [
        "scripts/" + n
        for n in [
            "engine.py",
            "decision.py",
            "pass1.py",
            "pass2.py",
            "freeze.py",
            "qapi.py",
            "order_check.py",
        ]
    ] + [
        "proposal/paired_events.json",
        "runtime/dev/inputs.jsonl",
        "results/pass1.jsonl",
    ]
    record = dict(
        status="DEVELOPMENT_ONLY",
        rules=DEFAULT_RULES,
        parameters=cfg,
        code_inputs={n: digest(D / n) for n in files},
        models=models,
        revision=weights["revision"],
        engine="llama.cpp b7050 / CUDA 12.4 / 24 GPU layers / Windows",
        calibration_sites=64,
        validation_sites=16,
        official_test_records=0,
        dev_archive="bb578018c19f182d9857f87ffad740bea6dd6b5f8ec96bc5be4bdcd5412037b2",
    )
    dst = D / "results/config.json"
    if dst.exists():
        old = json.loads(dst.read_text("utf8"))
        assert old["parameters"] == cfg and old["rules"] == DEFAULT_RULES
        print("Retained existing threshold file", digest(dst))
        return
    dst.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf8",
    )
    print(json.dumps(cfg))
    print("Calibration only", digest(dst))


if __name__ == "__main__":
    main()
