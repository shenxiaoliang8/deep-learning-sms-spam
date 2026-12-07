"""Reproduce the two course projects. No pretrained model is required."""
import argparse
import csv
import hashlib
import json
import random
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def metrics(y, p):
    y, pred = np.asarray(y), np.asarray(p) >= .5
    cm = [[int(((y == a) & (pred == b)).sum()) for b in range(2)] for a in range(2)]
    tn, fp, fn, tp = np.asarray(cm).ravel()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1_pos = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / max(2 * tn + fp + fn, 1)
    return dict(accuracy=float((pred == y).mean()), precision=precision, recall=recall,
                f1=f1_pos, macro_f1=(f1_pos+f1_neg)/2, confusion=cm)


def split_groups(labels, groups, seed=42):
    rng = random.Random(seed)
    partition = [[], [], []]
    for label in (0, 1):
        keys = sorted({g for g, y in zip(groups, labels) if y == label})
        rng.shuffle(keys)
        n = len(keys)
        mapping = {g: (0 if i < int(.7*n) else 1 if i < int(.85*n) else 2)
                   for i, g in enumerate(keys)}
        for i, (g, y) in enumerate(zip(groups, labels)):
            if y == label:
                partition[mapping[g]].append(i)
    return partition


class ImageCNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        layers = []
        channels = 3
        for out in (width, width*2, width*4):
            layers += [nn.Conv2d(channels, out, 3, padding=1), nn.BatchNorm2d(out),
                       nn.ReLU(), nn.MaxPool2d(2)]
            channels = out
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(.3), nn.Linear(channels, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


class SMSNet(nn.Module):
    def __init__(self, vocabulary, convolution):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, 64, padding_idx=0)
        self.convolution = convolution
        if convolution:
            self.convs = nn.ModuleList([nn.Conv1d(64, 64, k) for k in (3, 4, 5)])
        self.fc = nn.Sequential(nn.Dropout(.4), nn.Linear(192 if convolution else 64, 2))

    def forward(self, x):
        e = self.embedding(x)
        if self.convolution:
            e = torch.cat([torch.relu(c(e.transpose(1, 2))).amax(-1) for c in self.convs], 1)
        else:
            mask = x.ne(0).unsqueeze(-1)
            e = (e * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.fc(e)


def train(task, name, model, x, y, parts, epochs, weighted=False, augment=False):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = model.to(DEVICE)
    directory = ROOT / "results" / task / name
    directory.mkdir(parents=True, exist_ok=True)
    parts = [torch.tensor(ids, dtype=torch.long) for ids in parts]
    dataset = [TensorDataset(x[ids], y[ids]) for ids in parts]
    loaders = [DataLoader(d, batch_size=64, shuffle=i == 0) for i, d in enumerate(dataset)]
    counts = torch.bincount(y[parts[0]], minlength=2).float()
    weights = (counts.sum()/(2*counts)).to(DEVICE) if weighted else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    history, best = [], -1.
    started = time.perf_counter()

    def evaluate(loader):
        actual, probability = [], []
        model.eval()
        with torch.inference_mode():
            for a, b in loader:
                a = a.to(DEVICE)
                if task == "birds":
                    a = a.float()/255
                p = model(a).softmax(1)[:, 1]
                actual.extend(b.tolist())
                probability.extend(p.cpu().tolist())
        return actual, probability

    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0., 0
        for a, b in loaders[0]:
            a, b = a.to(DEVICE), b.to(DEVICE)
            if task == "birds":
                a = a.float()/255
                if augment:
                    flips = torch.rand(len(a), device=DEVICE) < .5
                    a[flips] = a[flips].flip(-1)
                    a = (a * (.8 + .4*torch.rand(len(a),1,1,1,device=DEVICE))).clamp(0,1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(a), b)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(b)
            count += len(b)
        vy, vp = evaluate(loaders[1])
        val = metrics(vy, vp)
        history.append(dict(epoch=epoch, loss=total/count, **val))
        if val["macro_f1"] > best:
            best = val["macro_f1"]
            torch.save(model.state_dict(), directory/"best.pt")
            best_epoch = epoch
        print(task, name, epoch, round(total/count,4), round(val["macro_f1"],4), flush=True)
    train_seconds = time.perf_counter()-started
    model.load_state_dict(torch.load(directory/"best.pt", weights_only=True, map_location=DEVICE))
    # The test partition is accessed only after selecting a checkpoint on validation.
    actual, probability = evaluate(loaders[2])
    result = dict(task=task, model=name, seed=42, epochs=epochs, best_epoch=best_epoch,
                  validation_macro_f1=best, test=metrics(actual, probability),
                  parameters=sum(p.numel() for p in model.parameters()), seconds=train_seconds,
                  counts=[torch.bincount(y[p],minlength=2).tolist() for p in parts],
                  weighted=weighted, augment=augment)
    save(directory/"metrics.json",result)
    save(directory/"history.json",history)
    with (directory/"predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["index","label","positive_probability"])
        writer.writerows(zip(parts[2].tolist(),actual,probability))
    return result


def sms():
    with zipfile.ZipFile(ROOT/"data/sms.zip") as archive:
        lines=archive.read("SMSSpamCollection").decode("utf-8").splitlines()
    rows, seen, conflicts = [], {}, 0
    for line in lines:
        if not line.strip():
            continue
        label,text=line.split("\t",1)
        key=" ".join(text.lower().split())
        target=int(label=="spam")
        if key in seen:
            if seen[key] != target:
                conflicts += 1
            continue
        seen[key]=target
        rows.append((target,text,key))
    labels=[r[0] for r in rows]
    parts=split_groups(labels,[r[2] for r in rows])
    tokenize=lambda t: re.findall(r"[a-z]+|\d+|[^\w\s]", t.lower())
    counter=Counter(token for i in parts[0] for token in tokenize(rows[i][1]))
    vocab={token:i+2 for i,(token,_) in enumerate(counter.most_common(10000))}
    x=torch.zeros((len(rows),96),dtype=torch.long)
    for i,(_,text,_) in enumerate(rows):
        ids=[vocab.get(t,1) for t in tokenize(text)[:96]]
        x[i,:len(ids)]=torch.tensor(ids)
    y=torch.tensor(labels)
    save(ROOT/"results/sms/data.json",dict(raw_lines=len(lines),unique=len(rows),conflicts=conflicts,
        vocabulary=len(vocab)+2,parts=parts,texts=[r[1] for r in rows],
        vocabulary_map=vocab,source="https://archive.ics.uci.edu/dataset/228/sms+spam+collection"))
    for name,cnn,weighted in (("MeanEmbedding",False,False),("TextCNN",True,False),("TextCNNWeighted",True,True)):
        torch.manual_seed(42)
        train("sms",name,SMSNet(len(vocab)+2,cnn),x,y,parts,15,weighted=weighted)


def birds():
    archive=zipfile.ZipFile(ROOT/"data/birds_small.zip")
    records, seen = [], set()
    for info in archive.infolist():
        name=info.filename
        if not name.lower().endswith((".jpg",".png",".jpeg",".bmp",".webp")):
            continue
        # Infer the class from directory names, never from a model prediction.
        dirs=[p.lower() for p in Path(name).parts[:-1]]
        label=1 if any(p in ("drone","drones") for p in dirs) else 0 if any(p in ("bird","birds") for p in dirs) else None
        if label is None:
            continue
        try:
            with archive.open(info) as stream:
                im=Image.open(stream).convert("RGB")
                im=ImageOps.fit(im,(96,96))
                arr=np.asarray(im).copy()
        except (OSError,ValueError):
            continue
        digest=hashlib.sha256(arr.tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        # Low-frequency appearance hash groups visually similar neighbouring frames.
        small=np.asarray(Image.fromarray(arr).resize((8,8)).convert("L"))
        ahash=np.packbits(small>=small.mean()).tobytes().hex()
        records.append((label,name,arr,ahash))
    if len(records)<100:
        raise ValueError("Unexpected archive layout: "+str(archive.namelist()[:30]))
    # Group near-duplicates via connected components of 64-bit appearance hashes.
    hashes=[int(r[3],16) for r in records]
    parent=list(range(len(records)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for i in range(len(records)):
        for j in range(i):
            if records[i][0]==records[j][0] and (hashes[i]^hashes[j]).bit_count()<=4:
                parent[find(i)]=find(j)
    groups=[str(records[i][0])+"_"+str(find(i)) for i in range(len(records))]
    labels=[r[0] for r in records]
    parts=split_groups(labels,groups)
    x=torch.tensor(np.stack([r[2] for r in records])).permute(0,3,1,2)
    y=torch.tensor(labels)
    torch.save(dict(x=x,y=y,parts=parts),ROOT/"data/birds_cache.pt")
    save(ROOT/"results/birds/data.json",dict(unique=len(records),groups=len(set(groups)),parts=parts,
        filenames=[r[1] for r in records],group_ids=groups,
        source="https://www.kaggle.com/datasets/harshwalia/birds-vs-drone-dataset"))
    for name,width,aug in (("CNN16",16,False),("CNN32",32,False),("CNN32Aug",32,True)):
        torch.manual_seed(42)
        train("birds",name,ImageCNN(width),x,y,parts,18,weighted=True,augment=aug)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["sms","birds"])
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    globals()[args.task]()
