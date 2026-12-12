"""Gradient Boosting Regressor written from scratch with NumPy only.

* Squared-error loss, shallow regression trees fitted to residuals
* Histogram (quantile-binned) split search -> fast on 30k+ rows
* L2-regularised leaf values, row & column sub-sampling, early-stopping curve
"""
from __future__ import annotations
import numpy as np


class _Tree:
    """A single regression tree stored as flat arrays (fast vectorised predict)."""

    def __init__(self):
        self.feature, self.thr, self.left, self.right, self.value = [], [], [], [], []

    def _new(self, value):
        self.feature.append(-1); self.thr.append(0.0)
        self.left.append(-1); self.right.append(-1); self.value.append(float(value))
        return len(self.value) - 1

    def finalize(self):
        self.feature = np.asarray(self.feature, dtype=np.int64)
        self.thr = np.asarray(self.thr, dtype=np.float64)
        self.left = np.asarray(self.left, dtype=np.int64)
        self.right = np.asarray(self.right, dtype=np.int64)
        self.value = np.asarray(self.value, dtype=np.float64)

    def predict(self, X, max_depth):
        n = X.shape[0]
        node = np.zeros(n, dtype=np.int64)
        rows = np.arange(n)
        for _ in range(max_depth + 1):
            f = self.feature[node]
            leaf = f < 0
            if leaf.all():
                break
            x = X[rows, np.where(leaf, 0, f)]
            nxt = np.where(x < self.thr[node], self.left[node], self.right[node])
            node = np.where(leaf, node, nxt)
        return self.value[node]


class GradientBoostingRegressor:
    def __init__(self, n_estimators=160, learning_rate=0.08, max_depth=5,
                 min_samples_leaf=12, subsample=0.8, colsample=0.8,
                 n_bins=64, l2=1.0, seed=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.colsample = colsample
        self.n_bins = n_bins
        self.l2 = l2
        self.seed = seed

    # ---------- binning ----------
    def _make_bins(self, X):
        self.edges_ = []
        for j in range(X.shape[1]):
            qs = np.quantile(X[:, j], np.linspace(0, 1, self.n_bins + 1)[1:-1])
            self.edges_.append(np.unique(qs))

    def _bin(self, X):
        Xb = np.empty(X.shape, dtype=np.int32)
        for j, e in enumerate(self.edges_):
            Xb[:, j] = np.searchsorted(e, X[:, j], side="right")
        return Xb

    # ---------- tree building ----------
    def _build(self, tree, Xb, g, idx, depth, feats):
        n = idx.size
        G = g[idx].sum()
        node = tree._new(G / (n + self.l2))
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return node
        parent = G * G / (n + self.l2)
        best_gain, best_f, best_b = 1e-9, -1, -1
        gi = g[idx]
        for j in feats:
            nb = len(self.edges_[j]) + 1
            if nb < 2:
                continue
            b = Xb[idx, j]
            cnt = np.bincount(b, minlength=nb).astype(np.float64)
            sm = np.bincount(b, weights=gi, minlength=nb)
            cl = np.cumsum(cnt)[:-1]; sl = np.cumsum(sm)[:-1]
            cr = n - cl; sr = G - sl
            ok = (cl >= self.min_samples_leaf) & (cr >= self.min_samples_leaf)
            if not ok.any():
                continue
            gain = sl * sl / (cl + self.l2) + sr * sr / (cr + self.l2) - parent
            gain[~ok] = -np.inf
            k = int(np.argmax(gain))
            if gain[k] > best_gain:
                best_gain, best_f, best_b = gain[k], j, k
        if best_f < 0:
            return node
        self.importance_[best_f] += best_gain
        go_left = Xb[idx, best_f] <= best_b
        tree.feature[node] = best_f
        tree.thr[node] = float(self.edges_[best_f][best_b])  # x < thr -> left
        tree.left[node] = self._build(tree, Xb, g, idx[go_left], depth + 1, feats)
        tree.right[node] = self._build(tree, Xb, g, idx[~go_left], depth + 1, feats)
        return node

    # ---------- public API ----------
    def fit(self, X, y, eval_set=None):
        X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
        if np.isnan(X).any():
            raise ValueError("X contains NaN - impute before fitting")
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self._make_bins(X)
        Xb = self._bin(X)
        self.importance_ = np.zeros(d)
        self.init_ = float(y.mean())
        pred = np.full(n, self.init_)
        self.trees_, self.history_ = [], []
        if eval_set is not None:
            Xv, yv = np.asarray(eval_set[0], float), np.asarray(eval_set[1], float)
            pv = np.full(len(yv), self.init_)
        for _ in range(self.n_estimators):
            resid = y - pred
            rows = np.sort(rng.choice(n, max(2, int(n * self.subsample)), replace=False))
            feats = np.sort(rng.choice(d, max(1, int(round(d * self.colsample))), replace=False))
            tree = _Tree()
            self._build(tree, Xb, resid, rows, 0, feats)
            tree.finalize()
            self.trees_.append(tree)
            pred += self.learning_rate * tree.predict(X, self.max_depth)
            if eval_set is not None:
                pv += self.learning_rate * tree.predict(Xv, self.max_depth)
                self.history_.append(float(np.mean(np.abs(yv - pv))))
        s = self.importance_.sum()
        self.feature_importances_ = self.importance_ / s if s > 0 else self.importance_
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.full(X.shape[0], self.init_)
        for t in self.trees_:
            out += self.learning_rate * t.predict(X, self.max_depth)
        return out
