"""Fixed training recipes, all reduced to one portable form.

Every model here, including the original checkpoint, ends up as a Classifier:
standardise, then a short stack of dense layers with ReLU between them, then
softmax. Logistic regression is the one-layer case. The browser only has to
implement that one shape (web/catmeme.js), whichever recipe wins.
"""

import base64
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import config
from train import MLP

# Chosen up front, not tuned: no early stopping, because choosing the best epoch
# on the data being reported inflates the score.
EPOCHS = 40


@dataclass
class Classifier:
    classes: list
    mean: np.ndarray
    std: np.ndarray
    layers: list          # [(weight (out, in), bias (out,)), ...]

    def predict_proba(self, X):
        h = (np.atleast_2d(X) - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)
        h = np.exp(h - h.max(axis=1, keepdims=True))
        return h / h.sum(axis=1, keepdims=True)

    def save(self, path, **about):
        """Write the one JSON file both run.py and the browser load."""
        def pack(a):
            return base64.b64encode(np.asarray(a, "<f4").tobytes()).decode()
        Path(path).write_text(json.dumps({
            "format": 1,
            "classes": self.classes,
            "other": config.OTHER_CLASS,
            "decision": {"smoothWindow": config.SMOOTH_WINDOW,
                         "confThreshold": config.CONF_THRESHOLD,
                         "holdFrames": config.HOLD_FRAMES},
            "mean": pack(self.mean), "std": pack(self.std),
            "layers": [{"in": w.shape[1], "out": w.shape[0], "weight": pack(w), "bias": pack(b)}
                       for w, b in self.layers],
            "about": about,
        }, indent=1) + "\n", encoding="utf-8", newline="\n")


def _fold_mlp(net):
    """Merge each BatchNorm into the Linear before it (exact at inference)."""
    layers, mods = [], list(net)
    for i, m in enumerate(mods):
        if not isinstance(m, nn.Linear):
            continue
        w, b = m.weight.detach().double().numpy(), m.bias.detach().double().numpy()
        bn = mods[i + 1] if i + 1 < len(mods) else None
        if isinstance(bn, nn.BatchNorm1d):
            g = (bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)).numpy()
            w = w * g[:, None]
            b = (b - bn.running_mean.double().numpy()) * g + bn.bias.detach().double().numpy()
        layers.append((w, b))
    return layers


def load_checkpoint(path=config.MODEL_PATH):
    # weights_only=False: the original file stores numpy arrays. Local file, ours.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = MLP(ckpt["n_in"], len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return Classifier(ckpt["classes"], np.asarray(ckpt["mean"], np.float64),
                      np.asarray(ckpt["std"], np.float64), _fold_mlp(model.eval().net))


def load_model(path):
    if not str(path).endswith(".json"):
        return load_checkpoint(path)
    d = json.loads(Path(path).read_text(encoding="utf-8"))

    def unpack(s):
        return np.frombuffer(base64.b64decode(s), "<f4").astype(np.float64)
    return Classifier(d["classes"], unpack(d["mean"]), unpack(d["std"]),
                      [(unpack(l["weight"]).reshape(l["out"], l["in"]), unpack(l["bias"]))
                       for l in d["layers"]])


def _balanced(y, n):
    counts = np.bincount(y, minlength=n)
    return len(y) / (n * np.maximum(counts, 1))


def _fit_mlp(Z, y, n_classes, seed):
    """Same architecture, loss and optimiser as train.py, for a fixed EPOCHS."""
    torch.manual_seed(seed)
    model = MLP(Z.shape[1], n_classes)
    X, t = torch.from_numpy(Z.astype(np.float32)), torch.from_numpy(y).long()
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.from_numpy(_balanced(y, n_classes).astype(np.float32)), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(X)).split(64):
            if len(batch) < 2:
                continue
            opt.zero_grad()
            loss_fn(model(X[batch] + 0.01 * torch.randn(len(batch), X.shape[1])), t[batch]).backward()
            opt.step()
        sched.step()
    return _fold_mlp(model.eval().net)


def _fit_logreg(Z, y, n_classes, seed):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Z, y)
    assert len(m.classes_) == n_classes
    return [(m.coef_, m.intercept_)]


RECIPES = {"mlp": _fit_mlp, "logreg": _fit_logreg}


def fit(recipe, X, y, classes, seed=0):
    X = X.astype(np.float64)
    mean, std = X.mean(0), X.std(0) + 1e-6
    return Classifier(list(classes), mean, std, RECIPES[recipe]((X - mean) / std, y, len(classes), seed))
