"""Choose the SMS operating threshold on validation data, then evaluate once."""
import json
import numpy as np
from experiment import ROOT,metrics,save
from refine_sms import OUT,labels

data=json.loads((ROOT/"results/sms/data.json").read_text(encoding="utf-8"))
selection=json.loads((OUT/"selection.json").read_text())
chosen=selection["chosen"]
if chosen=="NgramEnsemble":
    vp=np.mean([np.load(ROOT/f"improved/sms/NgramEmbedding/predictions{s}.npz")["validation"] for s in (42,123,2026)],axis=0)
else:
    vp=np.load(OUT/chosen/"validation.npy")
y=labels().numpy()
def score(target,probability,threshold):
    # metrics uses a fixed cutoff of .5, so shift scores without altering labels.
    return metrics(target,probability-threshold+.5)
grid=np.arange(.1,.901,.05)
rows=[dict(threshold=float(t),**score(y[data["parts"][1]],vp,t)) for t in grid]
best=max(rows,key=lambda r:(r["macro_f1"],-abs(r["threshold"]-.5)))
threshold=best["threshold"]
save(OUT/"operating_point.json",dict(threshold=threshold,validation=best,grid=rows,
    rule="validation macro F1 maximum on fixed .10:.05:.90 grid; ties closest to .5"))
# Test scores are loaded only after the threshold has been fixed above.
import csv
predictions=list(csv.DictReader((OUT/"predictions.csv").open(encoding="utf-8-sig")))
probability=np.array([float(r["positive_probability"]) for r in predictions])
actual=np.array([int(r["label"]) for r in predictions])
result=dict(threshold=threshold,test=score(actual,probability,threshold))
save(OUT/"calibrated_evaluation.json",result)
print(result)
