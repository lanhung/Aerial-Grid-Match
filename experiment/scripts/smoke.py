import sys, json, tempfile, os
from pathlib import Path
from qapi import inputs, D, DATA
from decision import *
from engine import variant, text_pair, control_box
from review import run, guard

for agreed, weak, coord, n, want in [
    ("A", False, False, 2, "WITHIN_GRID"),
    ("A", True, False, 2, "REVIEW"),
    ("B", False, False, 2, "REVIEW"),
    ("A", False, True, 2, "REVIEW"),
    ("A", False, False, 1, "REVIEW"),
]:
    active = dict(choice="A", simulation={"SIM-S1": {"status": "WITHIN_GRID"}})
    guard(
        active,
        dict(
            agreed_choice=agreed,
            needs_more_evidence=weak,
            regions=[dict(supported=not weak)] * 2,
        ),
        coord,
        n,
    )
    assert (
        active["simulation"]["SIM-S1"]["status"] == want
        and active["raw_simulation"]["SIM-S1"]["status"] == "WITHIN_GRID"
    )
print("PASS: extra evidence, agreement, caption and coordinate gates")
d = {"choice": "A", "flags": []}
for rule, val in [
    ("SIM-P1", "ALERT"),
    ("SIM-S1", "WITHIN_GRID"),
    ("missing", "REVIEW"),
]:
    assert policy(d, rule, "sim01", "north_up_four_grid")["status"] == val
assert policy(d, "SIM-P1", "unknown", "north_up_four_grid")["status"] == "REVIEW"
assert policy(d, "SIM-S1", "sim01", "missing")["status"] == "REVIEW"
assert (
    policy({"choice": "?", "flags": []}, "SIM-S1", "sim01", "north_up_four_grid")[
        "status"
    ]
    == "REVIEW"
)
assert (
    policy(
        {"choice": "A", "flags": ["order_conflict"]},
        "SIM-P1",
        "sim01",
        "north_up_four_grid",
    )["status"]
    == "REVIEW"
)
rows = [
    json.loads(l)
    for l in (D / "results/review.jsonl").read_text(encoding="utf8").splitlines()
]
assert len(rows) == 89 and len([r for r in rows if r["set_id"] == "main"]) == 80
for x in rows:
    b = x["output"]["queries"][0]["xyxy"]
    control_box(b)
    t = text_pair(x["output"]["caption"])
    if t:
        assert len(t[0]) == len(t[1])
    assert x["output"]["choice"] != "?" or len(x["output"]["candidates"]) == 4
    if x["set_id"] == "main" and x["output"]["choice"] != "?":
        assert [p["status"] for p in x["output"]["simulation"].values()] == [
            "ALERT",
            "WITHIN_GRID",
        ]
    assert all(
        c["original_sentence"] == x["output"]["caption"][slice(*c["span"])]
        for c in x["clues"]
    )
print(
    "PASS: decisions, missing metadata, conflicts, evidence spans and paired controls"
)
x = inputs()[0]
ps = [DATA / x["query"]] + [DATA / x["candidates"][k] for k in KEYS]
try:
    run([ps[0]] * 5, x["text"])
except ValueError:
    pass
else:
    raise AssertionError("duplicates should be rejected")
if "--inference" in sys.argv:
    with tempfile.TemporaryDirectory(dir=D / "runtime") as tmp:
        from PIL import Image

        png = Path(tmp) / "query.png"
        with Image.open(ps[0]) as im:
            im.save(png)
        f = run([png] + ps[1:], x["text"], target=Path(tmp) / "case")
        z = json.loads((f.parent / "result.json").read_text("utf8"))
        assert (
            z["review"]["selected"]["status"] == "REVIEW"
            and len(z["pairs"]["reverse"]) == 4
        )
        assert (
            len(z["machine_check"]["regions"]) == 2
            and len(z["review"]["extra"]["support"]) == 2
        )
        assert len(f.read_bytes()) > 15000 and "/*STORE*/null" not in f.read_text(
            encoding="utf8"
        )
        print(
            "PASS: local cold start, 5 real images, two orderings, missing-rule REVIEW, HTML and JSON"
        )
