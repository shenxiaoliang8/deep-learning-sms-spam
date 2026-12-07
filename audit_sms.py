"""Audit template overlap and evaluate one predeclared character-noise stress test."""
import csv,json,re
import numpy as np
import torch
from experiment import ROOT,metrics,save
from predict_final_sms import predict
from refine_sms import OUT
data=json.loads((ROOT/"results/sms/data.json").read_text(encoding="utf-8"))
rows=list(csv.DictReader((OUT/"predictions.csv").open(encoding="utf-8-sig")))
threshold=json.loads((OUT/"operating_point.json").read_text())["threshold"]
def template(text):
    text=re.sub(r"https?://\S+|www\.\S+"," URL ",text.lower())
    text=re.sub(r"\d+"," NUM ",text)
    return " ".join(re.findall(r"[a-z]+",text))
training={template(data["texts"][i]) for i in data["parts"][0]}
novel=[r for r in rows if template(r["text"]) not in training]
score=lambda y,p:metrics(y,np.array(p)-threshold+.5)
novel_score=score([int(r["label"]) for r in novel],[float(r["positive_probability"]) for r in novel])
rng=np.random.default_rng(2026)
noisy=[]
for row in rows:
    chars=list(row["text"])
    for i,c in enumerate(chars):
        if c.isalpha() and rng.random()<.05:
            chars[i]=rng.choice(list("abcdefghijklmnopqrstuvwxyz"))
    noisy.append("".join(chars))
prob=predict(noisy)
y=[int(r["label"]) for r in rows]
save(OUT/"audit.json",dict(template_overlap=len(rows)-len(novel),template_novel_count=len(novel),
    template_novel=novel_score,character_noise=score(y,prob),
    noise_rule="independently replace 5% alphabetic characters with random lowercase ASCII, seed 2026",
    limitation="synthetic noise may change meaning; this is sensitivity analysis, not a real-world benchmark"))
print('audit ready')
