"""Score archived predictions in a disposable directory with no inference and no Internet connection."""

from pathlib import Path
from restore_inputs import public_dev, sha, D
import csv, json, shutil, sys, os, subprocess, tempfile


def load(p):
    if p.suffix == ".json":
        return json.loads(p.read_text("utf8"))
    if p.suffix == ".jsonl":
        return [json.loads(s) for s in p.read_text("utf8").splitlines()]
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def compare(a, b, path=(), deltas=None):
    # libm tanh may differ across operating systems. Only unrounded raw scores may vary.
    if type(a) is not type(b):
        raise ValueError("Type changed " + repr(path))
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("Fields changed " + repr(path))
        for k in a:
            compare(a[k], b[k], path + (k,), deltas)
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError("Length changed " + repr(path))
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + (i,), deltas)
    elif a != b:
        raw = path[1:] in [("output", "score"), ("output", "margin")] or (
            len(path) == 4
            and path[1:3] == ("output", "scores")
            and path[-1] in list("ABCD")
        )
        if raw and type(a) is float and abs(a - b) <= 1e-15:
            deltas.append(abs(a - b))
        else:
            raise ValueError("Value changed " + repr(path))


def main():
    if sys.flags.optimize:
        raise RuntimeError("Please run Python without -O")
    mf = D / "DATA_SHA256SUMS"
    if mf.exists():
        items = mf.read_text("utf8").splitlines()
        for row in items:
            h, n = row.split("  ", 1)
            p = D / n
            if not p.resolve().is_relative_to(D) or sha(p) != h:
                raise ValueError("Package file modified: " + n)
        print("PASS: package manifest", len(items))
    z = public_dev()
    with tempfile.TemporaryDirectory(prefix="rescore_", dir=D / "runtime") as td:
        wd = Path(td)
        for sub in ("data", "runtime/dev", "results", "proposal", "scripts"):
            (wd / sub).mkdir(parents=True)
        files = [
            "data/cells.json",
            "runtime/dev/inputs.jsonl",
            "runtime/weights.json",
            "proposal/paired_events.json",
            "results/config.json",
        ]
        files += [
            "results/" + b + ".jsonl"
            for b in ["pass1", "pairs", "rotation", "recheck", "consensus"]
        ]
        files += [
            "scripts/" + p.name
            for p in (D / "scripts").glob("*")
            if p.is_file() and p.suffix in (".py", ".ps1")
        ]
        for name in files:
            shutil.copyfile(D / name, wd / name)
        try:
            os.link(z, wd / "data/dev.zip")
        except OSError:
            shutil.copyfile(z, wd / "data/dev.zip")
        env = {
            **os.environ,
            "PYTHONUTF8": "1",
            "PYTHONOPTIMIZE": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for args in (["freeze.py"], ["score.py", "--final"], ["qc.py"]):
            r = subprocess.run(
                [sys.executable, "-X", "utf8", "scripts/" + args[0], *args[1:]],
                cwd=wd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf8",
            )
            if r.returncode:
                raise RuntimeError(r.stdout)
        checks = [
            "summary.json",
            "review.jsonl",
            "dossier.jsonl",
            "metrics.csv",
            "comparison.csv",
            "ablation.csv",
            "paired_changes.csv",
            "evidence.csv",
            "triage.csv",
        ]
        for n in checks:
            expected = load(D / "results" / n)
            got = load(wd / "results" / n)
            if n in ("dossier.jsonl", "review.jsonl"):
                deltas = []
                compare(expected, got, deltas=deltas)
                if deltas:
                    print(
                        n,
                        "raw score rounding differences:",
                        len(deltas),
                        "max:",
                        max(deltas),
                    )
            elif expected != got:
                raise ValueError("Recalculation differs: " + n)
        rep = load(wd / "results/summary.json")
        print(
            "PASS: public development ZIP, locked parameters and",
            len(checks),
            "score outputs",
        )
        print("Validation", rep["metrics"]["validation"]["fusion"])
        print(
            "Machine reruns",
            rep["qc"]["repeat_decision"],
            "of",
            rep["qc"]["repeat"],
            "| formal tests",
            rep["checks"]["independent_test"],
        )


if __name__ == "__main__":
    main()
