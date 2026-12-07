"""Validation-selected improvements; preserve original partitions and outputs."""
import argparse,csv,json,re,time,zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image,ImageOps
from torchvision.models import resnet18
from experiment import ROOT,DEVICE,metrics,save

SEEDS=(42,123,2026)
OUT=ROOT/"improved"


class NgramNet(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.embedding=nn.EmbeddingBag(size,64,mode="mean",padding_idx=0)
        self.classifier=nn.Linear(64,2)

    def forward(self,x):
        return self.classifier(self.embedding(x))


def grams(text):
    text=" ".join(text.lower().split())
    words=re.findall(r"[a-z]+|\d+|[^\w\s]",text)
    return (["w:"+w for w in words]+["b:"+a+" "+b for a,b in zip(words,words[1:])]
            +["c:"+text[i:i+3] for i in range(len(text)-2)])


def fit(task,name,x,y,parts,factory,epochs,lr,weight_decay=.001):
    directory=OUT/task/name
    directory.mkdir(parents=True,exist_ok=True)
    saved=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=factory().to(DEVICE)
        optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
        train_ids,val_ids,test_ids=[torch.tensor(p,device=DEVICE) for p in parts]
        xx,yy=x.to(DEVICE),y.to(DEVICE)
        best=-1
        history=[]
        start=time.perf_counter()
        for epoch in range(1,epochs+1):
            model.train()
            shuffled=train_ids[torch.randperm(len(train_ids),device=DEVICE)]
            total=0
            for ids in shuffled.split(64):
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.cross_entropy(model(xx[ids]),yy[ids])
                loss.backward()
                optimizer.step()
                total+=loss.item()*len(ids)
            model.eval()
            with torch.inference_mode():
                probs=model(xx[val_ids]).softmax(1)[:,1].cpu().numpy()
            score=metrics(y[parts[1]].tolist(),probs)["macro_f1"]
            history.append(dict(epoch=epoch,loss=total/len(train_ids),validation_macro_f1=score))
            if score>best:
                best=score
                best_epoch=epoch
                torch.save(model.state_dict(),directory/f"seed{seed}.pt")
        model.load_state_dict(torch.load(directory/f"seed{seed}.pt",map_location=DEVICE,weights_only=True))
        model.eval()
        with torch.inference_mode():
            vp=model(xx[val_ids]).softmax(1)[:,1].cpu().numpy()
            tp=model(xx[test_ids]).softmax(1)[:,1].cpu().numpy()
        result=dict(seed=seed,best_epoch=best_epoch,validation=metrics(y[parts[1]].tolist(),vp),
                    test=metrics(y[parts[2]].tolist(),tp),seconds=time.perf_counter()-start,
                    parameters=sum(p.numel() for p in model.parameters()))
        save(directory/f"seed{seed}.json",result)
        save(directory/f"history{seed}.json",history)
        np.savez(directory/f"predictions{seed}.npz",validation=vp,test=tp)
        print(task,name,result,flush=True)
        saved.append(result)
    result=dict(task=task,model=name,epochs=epochs,learning_rate=lr,seeds=saved,
                mean_validation_macro_f1=float(np.mean([r["validation"]["macro_f1"] for r in saved])),
                mean_test_macro_f1=float(np.mean([r["test"]["macro_f1"] for r in saved])),
                std_test_macro_f1=float(np.std([r["test"]["macro_f1"] for r in saved],ddof=1)))
    save(directory/"summary.json",result)


def sms(word_only=False):
    data=json.loads((ROOT/"results/sms/data.json").read_text(encoding="utf-8"))
    texts=data["texts"]
    with zipfile.ZipFile(ROOT/"data/sms.zip") as z:
        lookup={}
        for line in z.read("SMSSpamCollection").decode("utf-8").splitlines():
            if line.strip():
                label,text=line.split("\t",1)
                lookup.setdefault(" ".join(text.lower().split()),int(label=="spam"))
    y=torch.tensor([lookup[" ".join(t.lower().split())] for t in texts])
    extract = (lambda text: [g for g in grams(text) if g.startswith("w:")]) if word_only else grams
    counter=Counter(g for i in data["parts"][0] for g in extract(texts[i]))
    vocabulary={g:i+1 for i,(g,n) in enumerate(counter.most_common(30000))}
    x=torch.zeros((len(texts),512),dtype=torch.long)
    for i,text in enumerate(texts):
        ids=[vocabulary[g] for g in extract(text) if g in vocabulary][:512]
        x[i,:len(ids)]=torch.tensor(ids,dtype=torch.long)
    save(OUT/("sms/word_vocabulary.json" if word_only else "sms/vocabulary.json"),vocabulary)
    torch.save(dict(x=x,y=y),OUT/("sms/word_input.pt" if word_only else "sms/input.pt"))
    fit("sms","WordEmbedding" if word_only else "NgramEmbedding",x,y,data["parts"],lambda:NgramNet(len(vocabulary)+1),25,.003)


def birds():
    data=json.loads((ROOT/"results/birds/data.json").read_text(encoding="utf-8"))
    cache=torch.load(ROOT/"data/birds_cache.pt",weights_only=True)
    backbone=resnet18(weights=None)
    backbone.load_state_dict(torch.load(ROOT/"models/resnet18-f37072fd.pth",weights_only=True))
    backbone.fc=nn.Identity()
    backbone.to(DEVICE).eval()
    features=[]
    # Reconstruct 224px inputs from originals, preserving the prior sample IDs.
    mean=torch.tensor([.485,.456,.406],device=DEVICE)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=DEVICE)[None,:,None,None]
    with zipfile.ZipFile(ROOT/"data/birds_small.zip") as z,torch.inference_mode():
        for start in range(0,len(data["filenames"]),32):
            images=[]
            for name in data["filenames"][start:start+32]:
                with z.open(name) as f:
                    im=ImageOps.fit(Image.open(f).convert("RGB"),(224,224))
                    images.append(np.asarray(im).copy())
            x=torch.tensor(np.stack(images),device=DEVICE).permute(0,3,1,2).float()/255
            features.append(backbone((x-mean)/std).cpu())
    x=torch.cat(features)
    torch.save(x,OUT/"birds/features.pt")
    fit("birds","ResNet18Frozen",x,cache["y"],data["parts"],lambda:nn.Linear(512,2),40,.001)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("sms","sms_ablation","birds"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    (OUT/args.task).mkdir(parents=True,exist_ok=True)
    if args.task == "sms_ablation":
        sms(word_only=True)
    else:
        globals()[args.task]()
