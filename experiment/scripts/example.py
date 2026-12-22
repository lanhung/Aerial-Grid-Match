"""Build one example with the same path as the new-input tool, using no answer data."""

from review import run
from qapi import D, inputs, DATA
import sys, json
from pathlib import Path

row = inputs()[0]
target = Path(sys.argv[1]) if len(sys.argv) > 1 else D / "example"
if target.exists():
    raise FileExistsError(target)
out = run(
    [DATA / row["query"]] + [DATA / row["candidates"][k] for k in "ABCD"],
    row["text"],
    "SIM-P1",
    target=target,
)
record = json.loads((target / "result.json").read_text("utf8"))
assert len(record["machine_check"]["regions"]) == 2
print(
    "Public development example",
    row["event_id"],
    record["review"]["selected"]["status"],
    record["review"]["output"]["quality_flags"],
)
print(out)
