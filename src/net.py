# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# neural network for tables: embeddings for categories + numbers -> two hidden layers -> quantiles
# training is on torch (gpu if we have it). weights are saved as numpy, so the api doesnt need torch

import numpy as np

from src.features import CAT_COLS, SEED


def silu(x):
    return x / (1 + np.exp(-np.clip(x, -50, 50)))


class TableNet:
    def __init__(self, quantiles, epochs=25, seeds=2):
        self.quantiles = quantiles
        self.epochs = epochs
        self.seeds = seeds

    def prepare(self, X):
        # category -> number, 0 = unknown category. empty numbers -> median
        cats = np.stack([X[c].cat.codes.to_numpy() + 1 for c in CAT_COLS], axis=1).astype("int64")
        nums = ((X[self.num_cols].fillna(self.median) - self.mean) / self.std).to_numpy("float32")
        return cats, nums

    def fit(self, X, y):
        import torch
        from torch import nn

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.num_cols = [c for c in X.columns if c not in CAT_COLS]
        self.median = X[self.num_cols].median()
        self.mean, self.std = X[self.num_cols].mean(), X[self.num_cols].std() + 1e-6
        self.y_mean, self.y_std = float(y.mean()), float(y.std())
        cats, nums = self.prepare(X)
        cats, nums = torch.tensor(cats).to(device), torch.tensor(nums).to(device)
        target = torch.tensor(((y - self.y_mean) / self.y_std).to_numpy("float32")).to(device)[:, None]
        q = torch.tensor(self.quantiles).to(device)
        sizes = [len(X[c].cat.categories) + 1 for c in CAT_COLS]
        self.nets = []
        for seed in range(self.seeds):
            torch.manual_seed(SEED + seed)
            emb = nn.ModuleList([nn.Embedding(n, min(24, (n + 2) // 2)) for n in sizes]).to(device)
            width = sum(e.embedding_dim for e in emb) + nums.shape[1]
            body = nn.Sequential(nn.Linear(width, 256), nn.SiLU(), nn.Dropout(0.15), nn.Linear(256, 128), nn.SiLU(),
                                 nn.Dropout(0.1), nn.Linear(128, len(self.quantiles))).to(device)
            params = list(emb.parameters()) + list(body.parameters())
            opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)
            steps = (len(target) // 512 + 1) * self.epochs
            plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
            for _ in range(self.epochs):
                for idx in torch.randperm(len(target)).to(device).split(512):
                    x = torch.cat([e(cats[idx, i]) for i, e in enumerate(emb)] + [nums[idx]], dim=1)
                    err = target[idx] - body(x)
                    loss = torch.maximum(q * err, (q - 1) * err).mean()  # pinball loss
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    plan.step()
            layers = [m for m in body if isinstance(m, nn.Linear)]
            self.nets.append({"emb": [e.weight.detach().cpu().numpy() for e in emb],
                              "w": [m.weight.detach().cpu().numpy() for m in layers],
                              "b": [m.bias.detach().cpu().numpy() for m in layers]})
        return self

    def predict(self, X):
        cats, nums = self.prepare(X)
        out = 0
        for net in self.nets:
            x = np.concatenate([e[cats[:, i]] for i, e in enumerate(net["emb"])] + [nums], axis=1)
            for k, (w, b) in enumerate(zip(net["w"], net["b"])):
                x = x @ w.T + b
                if k < len(net["w"]) - 1:
                    x = silu(x)
            out = out + x / len(self.nets)
        return out * self.y_std + self.y_mean
