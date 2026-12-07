"""Inference for the final validation-selected SMS ensemble."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from experiment import ROOT,DEVICE
from improve import NgramNet,grams
from refine_sms import WeightedLinear,encode,SEEDS,OUT


def predict(texts):
    torch.set_float32_matmul_precision("high")
    chosen=json.loads((OUT/"selection.json").read_text())["chosen"]
    predictions=[]
    if chosen=="NgramEnsemble":
        vocabulary=json.loads((ROOT/"improved/sms/vocabulary.json").read_text(encoding="utf-8"))
        x=torch.zeros((len(texts),512),dtype=torch.long,device=DEVICE)
        for i,text in enumerate(texts):
            ids=[vocabulary[g] for g in grams(text) if g in vocabulary][:512]
            x[i,:len(ids)]=torch.tensor(ids,device=DEVICE)
        for seed in SEEDS:
            model=NgramNet(len(vocabulary)+1).to(DEVICE)
            model.load_state_dict(torch.load(ROOT/f"improved/sms/NgramEmbedding/seed{seed}.pt",
                                            map_location=DEVICE,weights_only=True))
            model.eval()
            with torch.inference_mode():
                predictions.append(model(x).softmax(1)[:,1].cpu().numpy())
    else:
        features=json.loads((OUT/"features.json").read_text())
        x,w,_=encode(texts,features["vocabulary"],np.array(features["idf"]),chosen=="BinaryTFIDF")
        x,w=x.to(DEVICE),w.to(DEVICE)
        for seed in SEEDS:
            model=WeightedLinear(len(features["vocabulary"])+1).to(DEVICE)
            model.load_state_dict(torch.load(OUT/chosen/f"seed{seed}.pt",map_location=DEVICE,weights_only=True))
            model.eval()
            with torch.inference_mode():
                predictions.append(model(x,w).softmax(1)[:,1].cpu().numpy())
    return np.mean(predictions,axis=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("file",help="UTF-8 text file containing one SMS")
    args=parser.parse_args()
    value=float(predict([Path(args.file).read_text(encoding="utf-8")])[0])
    threshold=json.loads((OUT/"operating_point.json").read_text())["threshold"]
    print(json.dumps(dict(spam_probability=value,threshold=threshold,
                          prediction="spam" if value>=threshold else "ham"),indent=2))
