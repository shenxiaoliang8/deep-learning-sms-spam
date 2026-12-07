"""Repeat the original TextCNN at three seeds under its original settings."""
import json,re
import numpy as np
import torch
from experiment import ROOT,SMSNet
from improve import fit
if __name__=="__main__":
    torch.set_num_threads(4)
    data=json.loads((ROOT/"results/sms/data.json").read_text(encoding="utf-8"))
    vocabulary=data["vocabulary_map"]
    x=torch.zeros((len(data["texts"]),96),dtype=torch.long)
    for i,text in enumerate(data["texts"]):
        ids=[vocabulary.get(t,1) for t in re.findall(r"[a-z]+|\d+|[^\w\s]",text.lower())[:96]]
        x[i,:len(ids)]=torch.tensor(ids)
    y=torch.load(ROOT/"improved/sms/input.pt",weights_only=True)["y"]
    fit("sms","TextCNNMatched",x,y,data["parts"],lambda:SMSNet(data["vocabulary"],True),15,.001,weight_decay=.0001)

