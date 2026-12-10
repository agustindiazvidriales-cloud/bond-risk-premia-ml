"""Neural networks for bond risk premia, trained as batched ensembles.

All members of the hyperparameter grid x random seeds are stacked along a
leading "member" dimension and trained simultaneously with one optimiser.
Members never share parameters, so this is mathematically identical to
training them one by one, but it is an order of magnitude faster on a CPU.

Three architectures from Bianchi, Buchner & Tamoni (2021) are covered:
  * plain MLP on forward rates (Table 1),
  * "hybrid" network: macro variables go through a deep MLP and forward rates
    enter the output layer linearly ("fwd rates direct", Figure 3a),
  * "group ensemble": one single-node sub-network per FRED-MD group plus a
    3-node forward-rate network, combined in the output layer (Figure 3c).
Sub-networks are implemented with a binary mask on the first layer.
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("BRP_THREADS", "2")))


class BatchedMLP(torch.nn.Module):
    def __init__(self, K, d_in, hidden, d_out, mask1=None, skip_idx=None, dropout=None, gen=None):
        super().__init__()
        self.K, self.hidden = K, list(hidden)
        dims = [d_in] + self.hidden
        self.W = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        for a, b in zip(dims[:-1], dims[1:]):
            w = torch.randn(K, a, b, generator=gen) * np.sqrt(2.0 / a)  # He initialisation
            self.W.append(torch.nn.Parameter(w))
            self.b.append(torch.nn.Parameter(torch.zeros(K, b)))
        self.skip_idx = None if skip_idx is None else torch.as_tensor(skip_idx, dtype=torch.long)
        d_last = dims[-1] + (0 if skip_idx is None else len(skip_idx))
        self.Wo = torch.nn.Parameter(torch.randn(K, d_last, d_out, generator=gen) * np.sqrt(1.0 / d_last))
        self.bo = torch.nn.Parameter(torch.zeros(K, d_out))
        self.register_buffer("mask1", None if mask1 is None else torch.as_tensor(mask1, dtype=torch.float32))
        p = torch.zeros(K) if dropout is None else torch.as_tensor(dropout, dtype=torch.float32)
        self.register_buffer("p", p.view(K, 1, 1))

    def forward(self, x):  # x: (N, d_in) -> (K, N, d_out)
        h = x.unsqueeze(0).expand(self.K, -1, -1)
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            if i == 0 and self.mask1 is not None:
                w = w * self.mask1
            h = torch.relu(torch.bmm(h, w) + b.unsqueeze(1))
            if self.training:
                keep = 1.0 - self.p
                h = h * torch.bernoulli(keep.expand_as(h)) / keep
        if self.skip_idx is not None:
            h = torch.cat([h, x[:, self.skip_idx].unsqueeze(0).expand(self.K, -1, -1)], dim=2)
        return torch.bmm(h, self.Wo) + self.bo.unsqueeze(1)

    def l2(self):  # (K,) squared norm of all weight matrices
        tot = (self.Wo ** 2).sum(dim=(1, 2))
        for i, w in enumerate(self.W):
            if i == 0 and self.mask1 is not None:
                w = w * self.mask1
            tot = tot + (w ** 2).sum(dim=(1, 2))
        return tot


class NNEnsemble:
    """Grid search over (L2 penalty, dropout) with several seeds per cell.

    The configuration with the lowest validation MSE of its seed-averaged
    forecast is retained; the final forecast is the average across its seeds.
    """

    needs_validation = True

    def __init__(self, name, arch, hidden, l2_grid=(1e-4, 1e-3, 1e-2), dropout_grid=(0.0, 0.2),
                 n_seeds=8, lr=0.01, max_epochs=600, patience=40):
        self.name, self.arch, self.hidden = name, arch, list(hidden)
        self.l2_grid, self.dropout_grid = l2_grid, dropout_grid
        self.n_seeds, self.lr, self.max_epochs, self.patience = n_seeds, lr, max_epochs, patience
        self.importance_ = None

    # -- architecture -------------------------------------------------------
    def _structure(self, meta, d_in):
        fwd, mac, groups = meta["fwd_idx"], meta["macro_idx"], meta["groups"]
        if self.arch == "mlp":
            return dict(hidden=self.hidden, mask1=None, skip_idx=None)
        if self.arch == "hybrid":  # macro MLP + forward rates linear in the output layer
            mask = np.zeros((d_in, self.hidden[0]))
            mask[mac, :] = 1.0
            return dict(hidden=self.hidden, mask1=mask, skip_idx=fwd)
        if self.arch == "group":  # one node per macro group + 3-node forward-rate net
            gids = sorted(set(groups))
            h1 = len(gids) + 3
            mask = np.zeros((d_in, h1))
            for j, g in enumerate(gids):
                cols = [mac[i] for i in range(len(mac)) if groups[i] == g]
                mask[cols, j] = 1.0
            mask[fwd, len(gids):] = 1.0
            return dict(hidden=[h1], mask1=mask, skip_idx=None)
        raise ValueError(self.arch)

    # -- training -------------------------------------------------------------
    def fit(self, Xtr, Ytr, Xva, Yva, meta):
        seed = meta.get("seed", 0)
        gen = torch.Generator().manual_seed(int(seed))
        torch.manual_seed(int(seed))
        grid = list(itertools.product(self.l2_grid, self.dropout_grid))
        K = len(grid) * self.n_seeds
        lam = torch.tensor([g[0] for g in grid for _ in range(self.n_seeds)], dtype=torch.float32)
        drop = [g[1] for g in grid for _ in range(self.n_seeds)]
        st = self._structure(meta, Xtr.shape[1])
        net = BatchedMLP(K, Xtr.shape[1], st["hidden"], Ytr.shape[1], st["mask1"], st["skip_idx"], drop, gen)
        xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ytr, dtype=torch.float32)
        xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(Yva, dtype=torch.float32)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        best = torch.full((K,), float("inf"))
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        stall = torch.zeros(K)
        for _ in range(self.max_epochs):
            net.train()
            opt.zero_grad()
            mse = ((net(xt) - yt) ** 2).mean(dim=(1, 2))
            loss = (mse + lam * net.l2()).sum()
            loss.backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                vl = ((net(xv) - yv) ** 2).mean(dim=(1, 2))
            improved = vl < best - 1e-7
            if improved.any():
                best = torch.where(improved, vl, best)
                sd = net.state_dict()
                for k, v in sd.items():
                    if v.dim() > 0 and v.shape[0] == K and k not in ("p",):
                        idx = improved.view(-1, *([1] * (v.dim() - 1)))
                        best_state[k] = torch.where(idx, v.detach(), best_state[k])
            stall = torch.where(improved, torch.zeros_like(stall), stall + 1)
            if (stall >= self.patience).all():
                break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            pv = net(xv)  # (K, Nv, d_out)
        scores = []
        for c in range(len(grid)):
            sl = slice(c * self.n_seeds, (c + 1) * self.n_seeds)
            scores.append(((pv[sl].mean(0) - yv) ** 2).mean().item())
        c = int(np.argmin(scores))
        self.config_ = dict(l2=grid[c][0], dropout=grid[c][1], val_mse=scores[c])
        self.members_ = slice(c * self.n_seeds, (c + 1) * self.n_seeds)
        self.net_ = net
        self.importance_ = self._sensitivity(xt)
        return self

    def predict(self, X):
        with torch.no_grad():
            out = self.net_(torch.tensor(X, dtype=torch.float32))[self.members_].mean(0)
        return out.numpy()

    def _sensitivity(self, x):
        """Mean absolute gradient of the (maturity-averaged) forecast w.r.t. each input."""
        x = x.clone().requires_grad_(True)
        out = self.net_(x)[self.members_].mean(0).mean(1).sum()
        (g,) = torch.autograd.grad(out, x)
        return g.abs().mean(0).numpy()
