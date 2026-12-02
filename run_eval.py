"""Evaluate one checkpoint on the held-out split."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from posttrain.data import load
from posttrain.evaluate import evaluate

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("label")
p.add_argument("--test", default="data/test.jsonl")
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--device", default="cpu")
p.add_argument("--limit", type=int, default=0)
a = p.parse_args()

records = load(Path(a.test))
if a.limit:
    records = records[: a.limit]
r = evaluate(a.model, records, a.label, Path("out"), device=a.device, batch_size=a.batch_size)
print(json.dumps(r, indent=2))
