from pathlib import Path
import json,csv
import numpy as np
from experiment import ROOT,metrics
d=ROOT/"refined_sms"
s=json.loads((d/"selection.json").read_text())
assert s["chosen"]==max(s["candidates"],key=lambda n:s["candidates"][n]["validation"]["macro_f1"])
for name in ("SublinearTFIDF","BinaryTFIDF"):
 for seed in (42,123,2026):
  h=json.loads((d/name/f"history{seed}.json").read_text())
  assert len(h)==40 and all(np.isfinite(r["loss"]) for r in h)
rows=list(csv.DictReader((d/"predictions.csv").open(encoding="utf-8-sig")))
m=metrics([int(r["label"]) for r in rows],[float(r["positive_probability"]) for r in rows])
assert m["confusion"]==json.loads((d/"evaluation.json").read_text())["test"]["confusion"]
assert len(rows)==775 and len(set(r["index"] for r in rows))==775
print("Candidate selection, histories, and final predictions verified")
