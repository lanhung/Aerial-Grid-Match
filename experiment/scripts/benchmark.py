"""Post-unseal metric calculator. No production data or accept/reject certification is embedded."""

from pathlib import Path
import csv, json, hashlib, statistics, math, collections, argparse

METHODS = ("prototype", "coordinate", "single", "whole")
REF = "site_id,true_cell,reference,protocol_id,reference_record"
PRED = "site_id,method,decision,choice,candidates,config_id"
REVIEW = "site_id,method,independent_record,reproduced,seconds"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rows(file, header):
    with file.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == header.split(","), "Wrong columns " + file.name)
        out = list(reader)
        for row in out:
            require(
                None not in row and all(v and v.strip() == v for v in row.values()),
                "Empty or invalid fields " + file.name,
            )
        return out


def evaluate(ref, pred, review):
    require(
        len(ref) == 200 and len({x["site_id"] for x in ref}) == 200,
        "Need 200 distinct main sites",
    )
    require(
        collections.Counter(x["reference"] for x in ref)
        == {"LEAK": 100, "WITHIN": 100},
        "Need 100 + 100 adjudicated references",
    )
    require(
        len({x["protocol_id"] for x in ref}) == 1
        and len({x["reference_record"] for x in ref}) == 200,
        "Reference protocol or records missing",
    )
    require(
        all(
            x["true_cell"] in list("ABCD")
            and x["reference_record"].lower() not in ("pending", "draft", "none")
            for x in ref
        ),
        "Unadjudicated reference",
    )
    truth = {r["site_id"]: r for r in ref}
    cols = {(x["method"], x["site_id"]): x for x in pred}
    require(
        len(cols) == len(pred) == 800
        and set(cols) == {(m, i) for m in METHODS for i in truth},
        "Need predictions for the same 200 sites by all 4 methods",
    )
    for r in pred:
        cells = r["candidates"]
        require(
            bool(cells) and set(cells) <= set("ABCD") and len(cells) == len(set(cells)),
            "Invalid candidate set",
        )
        require(r["decision"] in ("ALERT", "WITHIN_GRID", "REVIEW"), "Invalid decision")
        require(
            (r["choice"] == "?" and r["decision"] == "REVIEW")
            or (len(r["choice"]) == 1 and r["choice"] in cells),
            "Invalid selected cell",
        )
        require(
            r["decision"] == "REVIEW" or len(cells) == 1,
            "Resolved cases require one cell under this protocol",
        )
    checked = {}
    for r in review:
        k = (r["method"], r["site_id"])
        require(
            k in cols and k not in checked and cols[k]["decision"] == "ALERT",
            "Invalid or repeated independent alert record",
        )
        require(
            r["reproduced"] in ("0", "1")
            and math.isfinite(float(r["seconds"]))
            and float(r["seconds"]) > 0,
            "Invalid independent review",
        )
        checked[k] = r
    result = {
        "protocol_id": ref[0]["protocol_id"],
        "status": "DRAFT_METRICS_NOT_CERTIFICATION",
        "methods": {},
    }
    for m in METHODS:
        items = [(truth[i], cols[m, i]) for i in truth]
        require(len({r["config_id"] for _, r in items}) == 1, "Config changed for " + m)
        tbl = {
            key: {
                d: sum(y["reference"] == key and r["decision"] == d for y, r in items)
                for d in ["ALERT", "WITHIN_GRID", "REVIEW"]
            }
            for key in ["LEAK", "WITHIN"]
        }
        pos, neg = tbl["LEAK"], tbl["WITHIN"]
        alerts = pos["ALERT"] + neg["ALERT"]
        verified = [v for (method, i), v in checked.items() if method == m]
        full = bool(verified) and len(verified) == alerts
        resolved = [(y, r) for y, r in items if r["choice"] != "?"]
        metric = dict(
            config_id=items[0][1]["config_id"],
            confusion=tbl,
            sites=200,
            localization_correct=sum(y["true_cell"] == r["choice"] for y, r in items),
            localization_wrong=sum(y["true_cell"] != r["choice"] for y, r in resolved),
            localization_unresolved=200 - len(resolved),
            true_cell_retained_rate=sum(
                y["true_cell"] in r["candidates"] for y, r in items
            )
            / 200,
            mean_cells=statistics.mean(len(r["candidates"]) for _, r in items),
            explicit_miss_rate=pos["WITHIN_GRID"] / 100,
            nonalert_including_review=(100 - pos["ALERT"]) / 100,
            false_alarm_rate=neg["ALERT"] / 100,
            review_trigger_rate=(pos["REVIEW"] + neg["REVIEW"]) / 200,
            alert_count=alerts,
            independent_alert_records=len(verified),
            human_transfer_rate=None,
            human_reproduction_rate=sum(int(v["reproduced"]) for v in verified) / alerts
            if full
            else None,
            human_median_alert_seconds=statistics.median(
                float(v["seconds"]) for v in verified
            )
            if full
            else None,
        )
        result["methods"][m] = metric
    return result


def selftest():
    ref = [
        dict(
            site_id=str(i),
            true_cell="A",
            reference="LEAK" if i < 100 else "WITHIN",
            protocol_id="synthetic",
            reference_record="r" + str(i),
        )
        for i in range(200)
    ]
    pred = [
        dict(
            method=m,
            site_id=str(i),
            decision="REVIEW" if i == 0 else "ALERT" if i < 101 else "WITHIN_GRID",
            choice="?" if i == 0 else "A",
            candidates="ABCD" if i == 0 else "A",
            config_id="synthetic",
        )
        for m in METHODS
        for i in range(200)
    ]
    d = evaluate(ref, pred, [])["methods"]["prototype"]
    require(
        d["false_alarm_rate"] == 0.01
        and d["review_trigger_rate"] == 0.005
        and d["nonalert_including_review"] == 0.01
        and d["explicit_miss_rate"] == 0
        and d["human_reproduction_rate"] is None,
        "Rates",
    )
    test = [
        dict(
            site_id=str(i),
            method="whole",
            independent_record="synthetic",
            reproduced=str(i % 2),
            seconds="4",
        )
        for i in range(1, 101)
    ]
    require(
        evaluate(ref, pred, test)["methods"]["whole"]["human_reproduction_rate"] == 0.5,
        "Independent metrics",
    )
    for x, y, z in [
        (ref[:-1] + ref[:1], pred, []),
        ([dict(i, reference="SIM-P1") for i in ref], pred, []),
        (ref, pred[:-1], []),
        (ref, pred, test + test[:1]),
        (ref, [dict(pred[0], candidates="AA")] + pred[1:], []),
    ]:
        try:
            evaluate(x, y, z)
        except ValueError:
            continue
        raise RuntimeError("Bad data accepted")
    print("PASS: synthetic unit tests only, no formal data loaded")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--references", type=Path)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--reviews", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--predictions-sha256")
    p.add_argument("--references-sha256")
    a = p.parse_args()
    if a.selftest:
        selftest()
    else:
        require(
            a.references and a.predictions and a.out,
            "Supply separate locked references and predictions plus a new output path",
        )
        for path, expected in [
            (a.references, a.references_sha256),
            (a.predictions, a.predictions_sha256),
        ]:
            require(
                hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                "Missing or different SHA-256 for " + path.name,
            )
        result = evaluate(
            rows(a.references, REF),
            rows(a.predictions, PRED),
            rows(a.reviews, REVIEW) if a.reviews else [],
        )
        result.update(
            references_sha256=a.references_sha256,
            predictions_sha256=a.predictions_sha256,
            reviews_sha256=hashlib.sha256(a.reviews.read_bytes()).hexdigest()
            if a.reviews
            else None,
        )
        with a.out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
