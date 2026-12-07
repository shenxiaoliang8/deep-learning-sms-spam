"""Controlled SMS refinement using fixed partitions and validation-only selection."""
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiment import ROOT, DEVICE, metrics, save
from improve import grams

OUT = ROOT / "refined_sms"
SEEDS = (42, 123, 2026)


class WeightedLinear(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.coefficients = nn.EmbeddingBag(size, 2, mode="sum", padding_idx=0)
        self.bias = nn.Parameter(torch.zeros(2))
        nn.init.zeros_(self.coefficients.weight)

    def forward(self, indices, weights):
        return self.coefficients(indices, per_sample_weights=weights) + self.bias


def encode(texts, vocabulary, idf, binary=False):
    indices = torch.zeros((len(texts), 1024), dtype=torch.long)
    weights = torch.zeros((len(texts), 1024))
    truncated = 0
    for row, text in enumerate(texts):
        counts = Counter(vocabulary[g] for g in grams(text) if g in vocabulary)
        entries = sorted(counts)
        truncated += len(entries) > 1024
        entries = entries[:1024]
        if entries:
            values = np.array([(1 if binary else 1 + np.log(counts[i])) * idf[i]
                               for i in entries], dtype=np.float32)
            values /= max(np.linalg.norm(values), 1e-12)
            indices[row, :len(entries)] = torch.tensor(entries)
            weights[row, :len(entries)] = torch.from_numpy(values)
    return indices, weights, truncated


def labels():
    return torch.load(ROOT / "improved/sms/input.pt", weights_only=True)["y"]


def run():
    OUT.mkdir(exist_ok=True)
    data = json.loads((ROOT / "results/sms/data.json").read_text(encoding="utf-8"))
    train, validation, test = data["parts"]
    counter = Counter(g for i in train for g in grams(data["texts"][i]))
    vocabulary = {g: i + 1 for i, (g, _) in enumerate(counter.most_common(30000))}
    df = Counter(g for i in train for g in set(grams(data["texts"][i])))
    idf = np.zeros(len(vocabulary) + 1, dtype=np.float32)
    for g, i in vocabulary.items():
        idf[i] = np.log((len(train) + 1) / (df[g] + 1)) + 1
    save(OUT / "features.json", dict(vocabulary=vocabulary, idf=idf.tolist()))
    target = labels().to(DEVICE)
    validation_ids = torch.tensor(validation, device=DEVICE)
    train_ids = torch.tensor(train, device=DEVICE)
    candidates = {}
    # Predeclared contrast: count-sensitive TF-IDF versus binary TF-IDF.
    for name, binary in (("SublinearTFIDF", False), ("BinaryTFIDF", True)):
        directory = OUT / name
        directory.mkdir(exist_ok=True)
        x, w, truncated = encode(data["texts"], vocabulary, idf, binary)
        x, w = x.to(DEVICE), w.to(DEVICE)
        validation_predictions = []
        seeds = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = WeightedLinear(len(vocabulary) + 1).to(DEVICE)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01)
            best = -1
            history = []
            start = time.perf_counter()
            for epoch in range(1, 41):
                model.train()
                order = train_ids[torch.randperm(len(train), device=DEVICE)]
                total = 0.
                for ids in order.split(64):
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(model(x[ids], w[ids]), target[ids])
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(ids)
                model.eval()
                with torch.inference_mode():
                    vp = model(x[validation_ids], w[validation_ids]).softmax(1)[:, 1].cpu().numpy()
                score = metrics(target[validation_ids].cpu().numpy(), vp)["macro_f1"]
                history.append(dict(epoch=epoch, loss=total / len(train), validation_macro_f1=score))
                if score > best:
                    best = score
                    best_epoch = epoch
                    torch.save(model.state_dict(), directory / f"seed{seed}.pt")
            model.load_state_dict(torch.load(directory / f"seed{seed}.pt", weights_only=True))
            with torch.inference_mode():
                vp = model(x[validation_ids], w[validation_ids]).softmax(1)[:, 1].cpu().numpy()
            validation_predictions.append(vp)
            seeds.append(dict(seed=seed, best_epoch=best_epoch, validation_macro_f1=best,
                              seconds=time.perf_counter() - start))
            save(directory / f"history{seed}.json", history)
            print(name, seeds[-1], flush=True)
        vp = np.mean(validation_predictions, axis=0)
        candidates[name] = dict(validation=metrics(target[validation_ids].cpu().numpy(), vp),
                                seeds=seeds, binary=binary, truncated=truncated)
        np.save(directory / "validation.npy", vp)
    previous = ROOT / "improved/sms/NgramEmbedding"
    previous_val = np.mean([np.load(previous / f"predictions{s}.npz")["validation"] for s in SEEDS], axis=0)
    candidates["NgramEnsemble"] = dict(validation=metrics(labels()[validation].numpy(), previous_val))
    # Selection is finalized before loading any candidate test predictions.
    chosen = max(candidates, key=lambda name: candidates[name]["validation"]["macro_f1"])
    save(OUT / "selection.json", dict(chosen=chosen, candidates=candidates,
                                     rule="highest validation macro F1; threshold 0.5; arithmetic mean of three seeds"))
    evaluate_selected(chosen, candidates, data, vocabulary, idf)


def evaluate_selected(chosen, candidates, data, vocabulary, idf):
    test = data["parts"][2]
    target = labels()[test].numpy()
    previous = ROOT / "improved/sms/NgramEmbedding"
    old = np.mean([np.load(previous / f"predictions{s}.npz")["test"] for s in SEEDS], axis=0)
    if chosen == "NgramEnsemble":
        probability = old
    else:
        x, w, _ = encode(data["texts"], vocabulary, idf, candidates[chosen]["binary"])
        x, w = x[test].to(DEVICE), w[test].to(DEVICE)
        values = []
        for seed in SEEDS:
            model = WeightedLinear(len(vocabulary) + 1).to(DEVICE)
            model.load_state_dict(torch.load(OUT / chosen / f"seed{seed}.pt", weights_only=True))
            model.eval()
            with torch.inference_mode():
                values.append(model(x, w).softmax(1)[:, 1].cpu().numpy())
        probability = np.mean(values, axis=0)
    rng = np.random.default_rng(2026)
    differences = []
    for _ in range(3000):
        ids = rng.integers(0, len(test), len(test))
        differences.append(metrics(target[ids], probability[ids])["macro_f1"] -
                           metrics(target[ids], old[ids])["macro_f1"])
    result = dict(chosen=chosen, test=metrics(target, probability),
                  previous_ensemble=metrics(target, old),
                  paired_bootstrap_delta_ci=np.quantile(differences, [.025, .975]).tolist())
    save(OUT / "evaluation.json", result)
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "label", "positive_probability", "previous_ensemble_probability", "text"])
        writer.writerows((i, int(y), float(p), float(q), data["texts"][i])
                         for i, y, p, q in zip(test, target, probability, old))
    print(result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
