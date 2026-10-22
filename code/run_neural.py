"""NCF, DeepFM and LightGCN for rating prediction (PyTorch, GPU), same folds and metrics.

Paper Table 3: embedding 64, Adam, lr 0.001; NCF MLP [128, 64, 32, 16]; DeepFM = FM + 3-layer
DNN; LightGCN 3 layers. Not stated in the paper, so chosen by us (and reported):
  - inputs are user id + item id only (the paper names no side features)
  - loss = MSE on the explicit rating (the paper reports RMSE for these models)
  - batch 1024, up to 60 epochs, early stopping (patience 3) on RMSE of a 10% validation
    split carved out of the *training* fold; the test fold is never used for stopping
  - LightGCN predicts mu + b_u + b_i + <e_u, e_i> from the layer-averaged embeddings

Usage: python run_neural.py --data 100k [--models NCF DeepFM LightGCN] [--full-catalog]
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import cf_common as C

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EMB, LR, BATCH, MAX_EPOCHS, PATIENCE = 64, 1e-3, 1024, 60, 3


class NCF(nn.Module):
    """NeuMF: GMF branch + MLP branch [128, 64, 32, 16], fused by a linear layer."""
    def __init__(self, nu, ni, mu):
        super().__init__()
        self.ug, self.ig = nn.Embedding(nu, EMB), nn.Embedding(ni, EMB)
        self.um, self.im = nn.Embedding(nu, EMB), nn.Embedding(ni, EMB)
        layers, d = [], 2 * EMB
        for h in [128, 64, 32, 16]:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(EMB + 16, 1)
        nn.init.constant_(self.out.bias, mu)
        for e in (self.ug, self.ig, self.um, self.im):
            nn.init.normal_(e.weight, std=0.01)

    def forward(self, u, i):
        g = self.ug(u) * self.ig(i)
        m = self.mlp(torch.cat([self.um(u), self.im(i)], 1))
        return self.out(torch.cat([g, m], 1)).squeeze(1)


class DeepFM(nn.Module):
    """FM (bias + first order + pairwise) + 3-layer DNN on the shared field embeddings."""
    def __init__(self, nu, ni, mu):
        super().__init__()
        self.v_u, self.v_i = nn.Embedding(nu, EMB), nn.Embedding(ni, EMB)
        self.w_u, self.w_i = nn.Embedding(nu, 1), nn.Embedding(ni, 1)
        self.bias = nn.Parameter(torch.tensor([mu]))
        self.dnn = nn.Sequential(nn.Linear(2 * EMB, 128), nn.ReLU(), nn.Linear(128, 64),
                                 nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        for e in (self.v_u, self.v_i):
            nn.init.normal_(e.weight, std=0.01)
        for e in (self.w_u, self.w_i):
            nn.init.zeros_(e.weight)

    def forward(self, u, i):
        vu, vi = self.v_u(u), self.v_i(i)
        fm = self.bias + self.w_u(u).squeeze(1) + self.w_i(i).squeeze(1) + (vu * vi).sum(1)
        return fm + self.dnn(torch.cat([vu, vi], 1)).squeeze(1)


class LightGCN(nn.Module):
    """3-layer LightGCN on the user-item graph of the training fold, rating head."""
    def __init__(self, nu, ni, mu, tr_u, tr_i, layers=3):
        super().__init__()
        self.nu, self.ni, self.layers = nu, ni, layers
        self.emb = nn.Embedding(nu + ni, EMB)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.bu, self.bi = nn.Embedding(nu, 1), nn.Embedding(ni, 1)
        nn.init.zeros_(self.bu.weight); nn.init.zeros_(self.bi.weight)
        self.mu = mu
        # symmetric normalised adjacency D^-1/2 A D^-1/2 of the bipartite graph
        r = np.r_[tr_u, tr_i + nu]; c = np.r_[tr_i + nu, tr_u]
        deg = np.bincount(r, minlength=nu + ni).astype(np.float32)
        val = 1.0 / np.sqrt(deg[r] * deg[c])
        self.A = torch.sparse_coo_tensor(np.vstack([r, c]), val, (nu + ni, nu + ni),
                                         dtype=torch.float32).coalesce().to(DEV)

    def propagate(self):
        x = self.emb.weight
        out = [x]
        for _ in range(self.layers):
            x = torch.sparse.mm(self.A, x)
            out.append(x)
        x = torch.stack(out).mean(0)
        return x[:self.nu], x[self.nu:]

    def forward(self, u, i, cache=None):
        eu, ei = cache if cache is not None else self.propagate()
        return (self.mu + self.bu(u).squeeze(1) + self.bi(i).squeeze(1)
                + (eu[u] * ei[i]).sum(1))


def build(name, nu, ni, mu, tr_u, tr_i):
    if name == "NCF":
        return NCF(nu, ni, mu)
    if name == "DeepFM":
        return DeepFM(nu, ni, mu)
    return LightGCN(nu, ni, mu, tr_u, tr_i)


@torch.no_grad()
def predict(model, u, i, bs=65536):
    model.eval()
    cache = model.propagate() if isinstance(model, LightGCN) else None
    out = []
    for s in range(0, len(u), bs):
        uu, ii = u[s:s + bs], i[s:s + bs]
        out.append(model(uu, ii, cache) if cache is not None else model(uu, ii))
    return torch.cat(out).float().cpu().numpy()


def fit(name, nu, ni, tr, seed):
    """tr: (u, i, r) numpy arrays of the training fold. Returns the fitted model."""
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    is_val = rng.random(len(tr[0])) < 0.1
    fit_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    mu = float(tr[2][fit_idx].mean())
    model = build(name, nu, ni, mu, tr[0][fit_idx], tr[1][fit_idx]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    U, I, R = (torch.as_tensor(x, device=DEV) for x in tr)
    R = R.float()
    best, best_state, bad = np.inf, None, 0
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = torch.as_tensor(rng.permutation(fit_idx), device=DEV)
        for s in range(0, len(perm), BATCH):
            b = perm[s:s + BATCH]
            loss = nn.functional.mse_loss(model(U[b], I[b]), R[b])
            opt.zero_grad(); loss.backward(); opt.step()
        vi = torch.as_tensor(val_idx, device=DEV)
        v = predict(model, U[vi], I[vi])
        rmse = float(np.sqrt(np.mean((np.clip(v, 1, 5) - tr[2][val_idx]) ** 2)))
        if rmse < best - 1e-4:
            best, bad, best_ep = rmse, 0, ep
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best_ep + 1, best


def full_catalog(model, nu, ni, tr_u, tr_i, te_u, te_i, te_r, k=C.K, thr=C.REL_THRESHOLD):
    """Protocol B on GPU: score all items per user, mask training items, take top-k."""
    seen = torch.zeros(nu, ni, dtype=torch.bool, device=DEV)
    seen[torch.as_tensor(tr_u, device=DEV), torch.as_tensor(tr_i, device=DEV)] = True
    test = {}
    for u, i, r in zip(te_u, te_i, te_r):
        test.setdefault(u, {})[i] = r
    allI = torch.arange(ni, device=DEV)
    P, R, N = [], [], []
    for u, items in test.items():
        trues = np.array(list(items.values()))
        n_rel = int(np.sum(trues >= thr))
        if n_rel == 0:
            continue
        s = torch.as_tensor(predict(model, torch.full((ni,), u, device=DEV), allI), device=DEV)
        s[seen[u]] = -np.inf
        top = torch.topk(s, k).indices.cpu().numpy()
        p, rc, n = C.topk_from_ranked([items.get(j, 0.0) for j in top], n_rel, trues, k, thr)
        P.append(p); R.append(rc); N.append(n)
    return {f"full_{a}": b for a, b in C.aggregate(P, R, N).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["100k", "1m", "25m"])
    ap.add_argument("--models", nargs="+", default=["NCF", "DeepFM", "LightGCN"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
    ap.add_argument("--full-catalog", action="store_true")
    a = ap.parse_args()

    df = C.load_ratings(a.data)
    folds = C.fold_ids(len(df))
    uc, _ = pd.factorize(df.user); ic, _ = pd.factorize(df.item)
    nu, ni, r_all = uc.max() + 1, ic.max() + 1, df.rating.to_numpy(np.float32)
    lo, hi = C.rating_scale(a.data)
    out = os.path.join(C.RESULTS, f"neural_{a.data}_folds.csv")
    for name in a.models:
        for f in a.folds:
            trm, tem = folds != f, folds == f
            t0 = time.perf_counter()
            model, n_ep, val_rmse = fit(name, nu, ni, (uc[trm], ic[trm], r_all[trm]), C.SEED)
            t_fit = time.perf_counter() - t0
            te_u, te_i, r = uc[tem], ic[tem], r_all[tem].astype(np.float64)
            est = np.clip(predict(model, torch.as_tensor(te_u, device=DEV),
                                  torch.as_tensor(te_i, device=DEV)).astype(np.float64), lo, hi)
            row = {"data": a.data, "model": name, "source": "pytorch", "knn_mode": "",
                   "fold": f, "RMSE": float(np.sqrt(np.mean((est - r) ** 2))),
                   "MAE": float(np.mean(np.abs(est - r))), "FCP": C.fcp_np(te_u, r, est)}
            row.update(C.topk_testset_np(te_u, r, est))
            if a.full_catalog:
                row.update(full_catalog(model, nu, ni, uc[trm], ic[trm], te_u, te_i, r))
            row.update({"epochs": n_ep, "val_rmse": val_rmse, "fit_s": t_fit})
            print(f"{a.data} {name} fold{f} RMSE={row['RMSE']:.4f} epochs={n_ep} "
                  f"fit={t_fit:.0f}s", flush=True)
            new = pd.DataFrame([row])
            if os.path.exists(out):
                new = pd.concat([pd.read_csv(out), new], ignore_index=True)
            new.to_csv(out, index=False)
            del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
