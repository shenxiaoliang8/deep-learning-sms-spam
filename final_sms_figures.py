"""Generate final SMS figures and paired uncertainty estimates."""
import csv,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment import ROOT,metrics,save
D=ROOT/"refined_sms"
rows=list(csv.DictReader((D/"predictions.csv").open(encoding="utf-8-sig")))
baseline=list(csv.DictReader((ROOT/"results/sms/TextCNN/predictions.csv").open(encoding="utf-8-sig")))
assert [r["index"] for r in rows]==[r["index"] for r in baseline]
y=np.array([int(r["label"]) for r in rows])
prob=np.array([float(r["positive_probability"]) for r in rows])
old=np.array([float(r["positive_probability"]) for r in baseline])
rng=np.random.default_rng(2026)
values,delta=[],[]
for _ in range(3000):
    ids=rng.integers(0,len(y),len(y))
    score=metrics(y[ids],prob[ids])["macro_f1"]
    values.append(score)
    delta.append(score-metrics(y[ids],old[ids])["macro_f1"])
save(D/"uncertainty.json",dict(macro_f1_ci=np.quantile(values,[.025,.975]).tolist(),
                              delta_from_original_ci=np.quantile(delta,[.025,.975]).tolist(),
                              bootstrap_repeats=3000))
selection=json.loads((D/"selection.json").read_text())
fig,axes=plt.subplots(1,2,figsize=(9,3))
names=list(selection["candidates"])
scores=[selection["candidates"][n]["validation"]["macro_f1"] for n in names]
axes[0].bar(range(3),scores,color=["#91a2b6","#91a2b6","#3b748b"])
axes[0].set(xticks=range(3),xticklabels=["TF-IDF","Binary TF-IDF","Ngram ensemble"],ylim=(.97,1),ylabel="Validation macro F1")
for n in ("SublinearTFIDF","BinaryTFIDF"):
    h=json.loads((D/n/"history42.json").read_text())
    axes[1].plot([r["epoch"] for r in h],[r["validation_macro_f1"] for r in h],label=n)
axes[1].legend(fontsize=8)
axes[1].set(xlabel="Epoch",ylabel="Validation macro F1")
fig.tight_layout()
fig.savefig(D/"selection.png",dpi=180)
plt.close(fig)
threshold=json.loads((D/"operating_point.json").read_text())
fig,ax=plt.subplots(figsize=(7,2.7))
ax.plot([r["threshold"] for r in threshold["grid"]],[r["macro_f1"] for r in threshold["grid"]],marker="o")
ax.set(xlabel="Decision threshold",ylabel="Validation macro F1")
fig.tight_layout()
fig.savefig(D/"threshold.png",dpi=180)
plt.close(fig)
