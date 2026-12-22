"""Rerun the public development experiment into a NEW tree. Windows + local GGUF required."""

import argparse, contextlib, os, json, shutil, subprocess, sys
from pathlib import Path
import qapi
from review import model
from restore_inputs import D, public_dev, sha


def prepare(out):
    z = public_dev()
    out.mkdir(parents=True, exist_ok=False)
    for d in ("scripts", "results", "proposal", "data", "runtime/dev"):
        (out / d).mkdir(parents=True)
    for p in (D / "scripts").iterdir():
        if p.is_file() and p.suffix in (".py", ".html", ".ps1"):
            shutil.copyfile(p, out / "scripts" / p.name)
    for n in [
        "proposal/paired_events.json",
        "runtime/dev/inputs.jsonl",
        "runtime/weights.json",
    ]:
        shutil.copyfile(D / n, out / n)
    # A nonsecret copy of the lock is used for input verification only.
    shutil.copyfile(D / "results/config.json", out / "runtime/source_config.json")
    shutil.copyfile(D / "results/config.json", out / "results/config.json")
    shutil.copyfile(z, out / "data/dev.zip")
    run(out, "restore_inputs.py")
    (out / "results/config.json").unlink()
    return out


def run(out, name, *args):
    subprocess.run(
        [sys.executable, "-X", "utf8", "scripts/" + name, *args],
        cwd=out,
        env={**os.environ, "PYTHONUTF8": "1", "AGM_PORT": qapi.API.rsplit(":", 1)[-1]},
        check=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("new_directory", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    out = a.new_directory.resolve()
    if out == D or any(
        r in out.parents
        for r in [
            D / "scripts",
            D / "results",
            D / "data",
            D / "runtime",
            D / "proposal",
        ]
    ):
        raise ValueError("Choose a new experiment directory")
    if not a.prepare_only:
        if os.name != "nt":
            raise RuntimeError("Requires Windows CUDA environment")
        for n, h in json.loads((D / "results/config.json").read_text("utf8"))[
            "models"
        ].items():
            if sha(D / "runtime" / n) != h:
                raise ValueError("Incorrect model: " + n)
    prepare(out)
    if a.prepare_only:
        print("Inputs prepared and verified. Dry run only, no inference.")
        return
    with model():
        run(out, "pass1.py")
        run(out, "pass2.py", "--mode", "B")
        shutil.copyfile(D / "data/cells.json", out / "data/cells.json")
        run(out, "freeze.py")
        run(out, "order_check.py")
        run(out, "pass2.py", "--mode", "ablations")
        run(out, "recheck.py")
    run(out, "consensus.py")
    run(out, "score.py", "--final")
    run(out, "qc.py")
    run(out, "dashboard.py")
    run(out, "replay.py")
    print("New experiment:", out)


if __name__ == "__main__":
    main()
