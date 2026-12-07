"""Independently audit the packaged dataset, selection, metrics, and deployed ensemble."""
import csv
import json
import zipfile
from collections import Counter

import numpy as np
import torch

from experiment import ROOT
from improve import grams
from predict_final_sms import predict

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def independent_metrics(y, probability, threshold):
    prediction=np.asarray(probability)>=threshold
    y=np.asarray(y)
    cm=np.zeros((2,2),dtype=int)
    np.add.at(cm,(y,prediction.astype(int)),1)
    class_scores=[]
    for label in (0,1):
        tp=cm[label,label]
        class_scores.append(2*tp/max(cm[label,:].sum()+cm[:,label].sum(),1))
    return cm.tolist(),float(np.mean(class_scores))

def main():
    data=load(ROOT/"results/sms/data.json")
    with zipfile.ZipFile(ROOT/"data/sms.zip") as archive:
        assert archive.testzip() is None
        texts=[]
        target=[]
        seen=set()
        for line in archive.read("SMSSpamCollection").decode("utf-8").splitlines():
            if not line.strip():
                continue
            label,text=line.split("\t",1)
            key=" ".join(text.lower().split())
            if key not in seen:
                texts.append(text)
                target.append(int(label=="spam"))
                seen.add(key)
    assert data["texts"]==texts and len(texts)==5159
    parts=[set(ids) for ids in data["parts"]]
    assert [len(p) for p in parts]==[3610,774,775]
    assert not(parts[0]&parts[1] or parts[0]&parts[2] or parts[1]&parts[2])
    assert set.union(*parts)==set(range(len(texts)))
    counter=Counter(g for i in data["parts"][0] for g in grams(texts[i]))
    vocabulary={g:i+1 for i,(g,_) in enumerate(counter.most_common(30000))}
    assert vocabulary==load(ROOT/"improved/sms/vocabulary.json")
    feature_data=load(ROOT/"refined_sms/features.json")
    assert vocabulary==feature_data["vocabulary"]
    df=Counter(g for i in data["parts"][0] for g in set(grams(texts[i])))
    expected=np.zeros(len(vocabulary)+1,dtype=np.float32)
    for g,i in vocabulary.items():
        expected[i]=np.log((len(parts[0])+1)/(df[g]+1))+1
    np.testing.assert_allclose(expected,feature_data["idf"],rtol=1e-6)
    selection=load(ROOT/"refined_sms/selection.json")
    assert selection["chosen"]==max(selection["candidates"],key=lambda n:selection["candidates"][n]["validation"]["macro_f1"])
    rows=list(csv.DictReader((ROOT/"refined_sms/predictions.csv").open(encoding="utf-8-sig")))
    assert [int(r["index"]) for r in rows]==data["parts"][2]
    assert [r["text"] for r in rows]==[texts[i] for i in data["parts"][2]]
    assert [int(r["label"]) for r in rows]==[target[i] for i in data["parts"][2]]
    # Execute the actual deployed model instead of trusting stored probabilities.
    actual=predict([texts[i] for i in data["parts"][2]])
    saved=np.array([float(r["positive_probability"]) for r in rows])
    np.testing.assert_allclose(actual,saved,rtol=1e-4,atol=2e-6)
    threshold=load(ROOT/"refined_sms/operating_point.json")["threshold"]
    cm,f1=independent_metrics([target[i] for i in data["parts"][2]],actual,threshold)
    reported=load(ROOT/"refined_sms/calibrated_evaluation.json")
    assert cm==reported["test"]["confusion"]
    assert abs(f1-reported["test"]["macro_f1"])<1e-12
    edge=predict(["","你好","x"*5000,"FREE call now 12345"])
    assert np.isfinite(edge).all() and ((edge>=0)&(edge<=1)).all()
    print(json.dumps(dict(samples=len(texts),test_count=len(rows),
        maximum_probability_error=float(np.max(np.abs(actual-saved))),
        confusion=cm,macro_f1=f1,status="passed"),indent=2))

if __name__=="__main__":
    torch.set_num_threads(4)
    main()
