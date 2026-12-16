"""Neural collaborative filtering (He et al., 2017) in PyTorch.

NeuMF fuses a generalised matrix factorisation branch (element-wise product of
embeddings) with an MLP branch (concatenated embeddings through hidden layers)
and is trained as a binary classifier: rated films are positives, randomly
sampled unrated films are negatives.

PyTorch is an optional dependency: ``pip install -e ".[neural]"``.
A CUDA GPU is used automatically when available.
"""

from __future__ import annotations

import numpy as np

from .base import Recommender

try:  # pragma: no cover - import guard
    import torch
    from torch import nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError('NeuMF needs PyTorch: pip install -e ".[neural]"')


if TORCH_AVAILABLE:

    class _NeuMFNet(nn.Module):
        def __init__(self, n_users, n_items, gmf_dim, mlp_layers, dropout):
            super().__init__()
            mlp_dim = mlp_layers[0] // 2
            self.u_gmf = nn.Embedding(n_users, gmf_dim)
            self.i_gmf = nn.Embedding(n_items, gmf_dim)
            self.u_mlp = nn.Embedding(n_users, mlp_dim)
            self.i_mlp = nn.Embedding(n_items, mlp_dim)
            layers, d = [], mlp_layers[0]
            for h in mlp_layers[1:]:
                layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
                d = h
            self.mlp = nn.Sequential(*layers)
            self.out = nn.Linear(gmf_dim + d, 1)
            for e in (self.u_gmf, self.i_gmf, self.u_mlp, self.i_mlp):
                nn.init.normal_(e.weight, std=0.01)

        def forward(self, u, i):
            g = self.u_gmf(u) * self.i_gmf(i)
            m = self.mlp(torch.cat([self.u_mlp(u), self.i_mlp(i)], dim=-1))
            return self.out(torch.cat([g, m], dim=-1)).squeeze(-1)


class NeuMF(Recommender):
    name = "NeuMF"
    supports_rating = False

    def __init__(
        self,
        gmf_dim: int = 32,
        mlp_layers: tuple[int, ...] = (64, 32, 16),
        n_epochs: int = 15,
        n_negatives: int = 4,
        batch_size: int = 1024,
        lr: float = 2e-3,
        weight_decay: float = 1e-6,
        dropout: float = 0.1,
        device: str | None = None,
        seed: int = 0,
        verbose: bool = False,
    ) -> None:
        super().__init__()
        _require_torch()
        self.gmf_dim, self.mlp_layers = gmf_dim, tuple(mlp_layers)
        self.n_epochs, self.n_negatives, self.batch_size = n_epochs, n_negatives, batch_size
        self.lr, self.weight_decay, self.dropout = lr, weight_decay, dropout
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed, self.verbose = seed, verbose
        self.history_: list[float] = []

    def _fit(self, train):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = torch.device(self.device)
        self.net_ = _NeuMFNet(train.n_users, train.n_items, self.gmf_dim, self.mlp_layers, self.dropout).to(
            dev
        )
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        seen = train.csr
        pos_u, pos_i = train.users, train.items
        n_pos = len(pos_u)
        self.history_ = []
        for epoch in range(self.n_epochs):
            neg_u = np.repeat(pos_u, self.n_negatives)
            neg_i = rng.integers(0, train.n_items, len(neg_u))
            # resample negatives that happen to be positives (one pass is enough at this density)
            clash = np.asarray(seen[neg_u, neg_i]).ravel() > 0
            neg_i[clash] = rng.integers(0, train.n_items, clash.sum())
            u = np.concatenate([pos_u, neg_u])
            i = np.concatenate([pos_i, neg_i])
            y = np.concatenate([np.ones(n_pos), np.zeros(len(neg_u))]).astype(np.float32)
            perm = rng.permutation(len(u))
            u_t = torch.as_tensor(u[perm], device=dev)
            i_t = torch.as_tensor(i[perm], device=dev)
            y_t = torch.as_tensor(y[perm], device=dev)
            self.net_.train()
            total = 0.0
            for s in range(0, len(perm), self.batch_size):
                sl = slice(s, s + self.batch_size)
                opt.zero_grad()
                loss = loss_fn(self.net_(u_t[sl], i_t[sl]), y_t[sl])
                loss.backward()
                opt.step()
                total += loss.item() * (min(s + self.batch_size, len(perm)) - s)
            self.history_.append(total / len(perm))
            if self.verbose:
                print(f"epoch {epoch + 1}/{self.n_epochs}  bce {self.history_[-1]:.4f}")
        self.net_.eval()

    @torch.no_grad() if TORCH_AVAILABLE else (lambda f: f)
    def score_users(self, users):
        dev = torch.device(self.device)
        n_items = self.train.n_items
        items = torch.arange(n_items, device=dev)
        out = np.empty((len(users), n_items), dtype=np.float32)
        for row, u in enumerate(users):
            uu = torch.full((n_items,), int(u), device=dev, dtype=torch.long)
            out[row] = self.net_(uu, items).cpu().numpy()
        return out
