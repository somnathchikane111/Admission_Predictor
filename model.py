"""Admission-chance model.

Pipeline
--------
1.  Cut-off table      : one closing cut-off per (college-branch, category, seat-section);
                          several years -> exponentially weighted expected cut-off.
2.  Uncertainty        : year-to-year drift learned from data when >=2 years are loaded,
                          otherwise a user-controlled default.
3.  Cut-off estimator  : from-scratch gradient boosting predicts the cut-off of seats that
                          were NOT published (e.g. a category missing for a branch). It is
                          validated on a hold-out split and reported honestly.
4.  Chance             : logistic probability of (marks >= closing cut-off).
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from .gbm import GradientBoostingRegressor

VERDICTS = ["Safe", "Likely", "Borderline", "Reach", "Unlikely"]
_V_EDGES = [-1, 0.10, 0.35, 0.60, 0.85, 1.01]          # P bins -> Unlikely..Safe
FEATURES = ["bs_open", "bs_all", "c_open", "b_open", "b_all", "b_cnt", "c_all", "n_all", "cat_mean", "res_code", "quota_code",
            "suffix_code", "rel_code", "section_code", "stage", "is_gov", "is_auto", "is_minority",
            "is_univ"]
LOGISTIC_K = 0.55          # logistic scale = K * sigma  (std of logistic = pi/sqrt(3) * scale)


def _year_rank(years):
    def k(y):
        m = re.findall(r"\d+", str(y))
        return (0, int(m[0])) if m else (1, str(y))
    return {y: i for i, y in enumerate(sorted(set(years), key=k))}


def chance(marks, cutoff, sigma):
    z = (np.asarray(marks, float) - np.asarray(cutoff, float)) / (LOGISTIC_K * np.asarray(sigma, float))
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def verdict_of(p):
    return pd.cut(pd.Series(p), _V_EDGES, labels=VERDICTS[::-1]).astype(str).to_numpy()


def eligible_keys(key: str, include_open: bool = True):
    ks = [key]
    if include_open:
        if key.startswith("L") and key != "LOPEN" and re.match(r"^L(OPEN|SEBC|OBC|SC|ST|VJ|NT\d)$", key):
            ks.append("LOPEN")
        if key != "GOPEN":
            ks.append("GOPEN")
    return list(dict.fromkeys(ks))


class CutoffModel:
    def __init__(self, df: pd.DataFrame, sigma: float = 2.5, decay: float = 0.6, seed: int = 0):
        self.raw = df
        self.sigma_default = float(sigma)
        self.decay = decay
        self.seed = seed
        self.metrics = None
        self.gbm = None
        self._build_table()
        self._train()

    # ------------------------------------------------------------------ table
    def _build_table(self):
        d = self.raw
        yr = _year_rank(d["year"])
        d = d.assign(yr=d["year"].map(yr))
        self.years = sorted(yr, key=yr.get)
        self.latest_year = self.years[-1]
        keycols = ["bid", "category", "section"]
        # closing cut-off of a seat = lowest marks over stages within a year
        g = (d.sort_values("marks").groupby(keycols + ["yr"], as_index=False)
              .agg(marks=("marks", "min"), merit=("merit", "max")))
        wide = g.pivot_table(index=keycols, columns="yr", values="marks", aggfunc="min")
        L = len(self.years)
        wide = wide.reindex(columns=range(L))
        M = wide.to_numpy(float)
        live = ~np.isnan(M[:, -1])
        w = self.decay ** np.arange(L - 1, -1, -1)
        num = np.nansum(M * w, axis=1); den = np.nansum(np.where(np.isnan(M), 0, w), axis=1)
        exp_c = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        tab = wide.reset_index()[keycols].copy()
        tab["latest_cutoff"] = M[:, -1]; tab["expected_cutoff"] = exp_c
        tab["n_years"] = (~np.isnan(M)).sum(axis=1)
        tab = tab[live].reset_index(drop=True)
        # static attributes from the latest year
        last = d[d["yr"] == L - 1].sort_values(["stage"])
        static = last.drop_duplicates(keycols)[keycols + ["college_code", "college_name", "branch_code",
                "branch_name", "status", "home_univ", "stage", "quota", "res", "suffix", "key", "rel"]]
        merit = g[g["yr"] == L - 1].set_index(keycols)["merit"]
        tab = tab.merge(static, on=keycols, how="left")
        tab["merit"] = tab.set_index(keycols).index.map(merit)
        tab["bname"] = tab["branch_name"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
        tab["bsec"] = tab["bid"] + "|" + tab["section"]
        self.table = tab
        # uncertainty (year-to-year drift of closing cut-offs)
        deltas = []
        for j in range(L - 1):
            dd = M[:, j + 1] - M[:, j]
            deltas.append(dd[~np.isnan(dd)])
        deltas = np.concatenate(deltas) if deltas else np.array([])
        if deltas.size >= 200:
            mad = np.median(np.abs(deltas - np.median(deltas)))
            self.sigma = float(np.clip(1.4826 * mad, 0.3, 8.0))
            self.sigma_source = f"learned from {deltas.size:,} year-to-year cut-off changes"
        else:
            self.sigma = self.sigma_default
            self.sigma_source = "default assumption (load 2+ years of data to learn it)"

    # --------------------------------------------------------------- features
    @staticmethod
    def _flags(df):
        s = df["status"].str.lower()
        return {"is_gov": s.str.contains("government").astype(float).to_numpy(),
                "is_auto": s.str.contains("autonomous").astype(float).to_numpy(),
                "is_minority": s.str.contains("minority").astype(float).to_numpy(),
                "is_univ": s.str.contains("university").astype(float).to_numpy()}

    def _encoders(self, T):
        self.enc = {
            "res": {v: i for i, v in enumerate(sorted(T["res"].unique()))},
            "quota": {v: i for i, v in enumerate(sorted(T["quota"].unique()))},
            "suffix": {v: i for i, v in enumerate(sorted(T["suffix"].unique()))},
            "rel": {"all": 0, "home": 1, "other": 2},
            "section": {v: i for i, v in enumerate(sorted(T["section"].unique()))},
        }

    @staticmethod
    def _stats(T):
        y = T["latest_cutoff"]
        op = T[(T["quota"].isin(["G", "L"])) & (T["res"] == "OPEN")]
        agg = lambda df, c: (df.groupby(c)["latest_cutoff"].sum(), df.groupby(c)["latest_cutoff"].count())
        return {"branch": agg(T, "bid"), "open": agg(op, "bid"), "college": agg(T, "college_code"),
                "c_open": agg(op, "college_code"), "bsec_open": agg(op, "bsec"), "bsec_all": agg(T, "bsec"),
                "bname": agg(T, "bname"), "cat": agg(T, "category"), "glob": float(y.mean())}

    @staticmethod
    def _mean(df, col, sc, y=None, member=None):
        s = df[col].map(sc[0]).fillna(0.0).to_numpy(float)
        c = df[col].map(sc[1]).fillna(0).to_numpy(float)
        if y is not None:
            m = np.ones(len(df), bool) if member is None else member
            s = s - np.where(m, y, 0.0); c = c - np.where(m, 1.0, 0.0)
        with np.errstate(all="ignore"):
            return np.where(c > 0, s / c, np.nan), c

    def _feat(self, df, st, loo):
        y = df["latest_cutoff"].to_numpy(float) if loo else None
        is_open = ((df["quota"].isin(["G", "L"])) & (df["res"] == "OPEN")).to_numpy()
        b_all, b_cnt = self._mean(df, "bid", st["branch"], y)
        b_open, _ = self._mean(df, "bid", st["open"], y, is_open)
        c_all, _ = self._mean(df, "college_code", st["college"], y)
        c_open, _ = self._mean(df, "college_code", st["c_open"], y, is_open)
        bs_open, _ = self._mean(df, "bsec", st["bsec_open"], y, is_open)
        bs_all, _ = self._mean(df, "bsec", st["bsec_all"], y)
        n_all, _ = self._mean(df, "bname", st["bname"], y)
        cat, _ = self._mean(df, "category", st["cat"], y)
        g = st["glob"]
        fill = lambda a, *fb: _chain(a, *fb)
        n_all = fill(n_all, g); c_all = fill(c_all, n_all); b_all = fill(b_all, c_all)
        b_open = fill(b_open, b_all); cat = fill(cat, g)
        c_open = fill(c_open, c_all); bs_all = fill(bs_all, b_all); bs_open = fill(bs_open, bs_all, b_open)
        e = self.enc
        f = self._flags(df)
        X = np.column_stack([
            bs_open, bs_all, c_open, b_open, b_all, b_cnt, c_all, n_all, cat,
            df["res"].map(e["res"]).fillna(-1), df["quota"].map(e["quota"]).fillna(-1),
            df["suffix"].map(e["suffix"]).fillna(-1), df["rel"].map(e["rel"]).fillna(0),
            df["section"].map(e["section"]).fillna(-1), df["stage"].astype(float),
            f["is_gov"], f["is_auto"], f["is_minority"], f["is_univ"]]).astype(float)
        return X, b_all

    # ----------------------------------------------------------------- train
    def _train(self):
        T = self.table.reset_index(drop=True)
        self._encoders(T)
        y = T["latest_cutoff"].to_numpy(float)
        rng = np.random.default_rng(self.seed)
        n = len(T)
        if n >= 400:
            perm = rng.permutation(n); nv = int(0.2 * n); va, tr = perm[:nv], perm[nv:]
            Ttr, Tva = T.iloc[tr], T.iloc[va]
            st = self._stats(Ttr)
            Xtr, _ = self._feat(Ttr, st, loo=True)
            Xva, base = self._feat(Tva, st, loo=False)
            m = GradientBoostingRegressor(seed=self.seed).fit(Xtr, y[tr], eval_set=(Xva, y[va]))
            p = np.clip(m.predict(Xva), 0, 100)
            err = y[va] - p
            ss = ((y[va] - y[va].mean()) ** 2).sum()
            self.metrics = {"n_train": int(len(tr)), "n_val": int(nv),
                            "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
                            "r2": float(1 - (err ** 2).sum() / ss) if ss > 0 else float("nan"),
                            "baseline_mae": float(np.mean(np.abs(y[va] - base))),
                            "history": m.history_}
            self.val_df = pd.DataFrame({"actual": y[va], "predicted": p, "category": Tva["category"].to_numpy(),
                                        "branch": Tva["branch_name"].to_numpy()})
        self.stats = self._stats(T)
        X, _ = self._feat(T, self.stats, loo=True)
        self.gbm = GradientBoostingRegressor(seed=self.seed).fit(X, y)
        self.importance = pd.Series(self.gbm.feature_importances_, index=FEATURES).sort_values(ascending=False)

    # -------------------------------------------------------------- estimates
    def _estimate_rows(self, keys, bids):
        T = self.table
        t = T[T["bid"].isin(bids)]
        combos = (t.groupby(["bid", "section", "rel"])["suffix"]
                    .agg(lambda s: s.value_counts().index[0]).reset_index())
        combos = combos[combos["suffix"] != ""]
        static = t.drop_duplicates("bid")[["bid", "college_code", "college_name", "branch_code",
                                            "branch_name", "status", "home_univ", "bname"]]
        rows = []
        for k in keys:
            c = combos.copy(); c["key"] = k; c["category"] = k + c["suffix"]
            rows.append(c)
        if not rows:
            return pd.DataFrame()
        E = pd.concat(rows, ignore_index=True)
        have = set(zip(T["bid"], T["category"], T["section"]))
        E = E[[(b, c, s) not in have for b, c, s in zip(E["bid"], E["category"], E["section"])]]
        if E.empty:
            return E
        E = E.merge(static, on="bid", how="left")
        E["bsec"] = E["bid"] + "|" + E["section"]
        E["quota"] = E["key"].str[0]; E["res"] = E["key"].str[1:]; E["stage"] = 1
        E["latest_cutoff"] = np.nan
        X, _ = self._feat(E, self.stats, loo=False)
        E["expected_cutoff"] = np.clip(self.gbm.predict(X), 0, 100)
        E["latest_cutoff"] = E["expected_cutoff"]; E["merit"] = np.nan; E["n_years"] = 0
        return E

    # --------------------------------------------------------- recommendation
    @property
    def universities(self):
        u = sorted(x for x in self.table["home_univ"].unique()
                   if x and x.lower() not in ("autonomous institute", "deemed to be university"))
        return u

    @property
    def category_keys(self):
        return sorted(self.table["key"].unique(), key=lambda k: (k not in ("GOPEN", "LOPEN"), k))

    def recommend(self, key, marks, home_univ=None, include_open=True, include_estimated=False,
                  sigma=None):
        sigma = float(sigma if sigma is not None else self.sigma)
        keys = eligible_keys(key, include_open)
        T = self.table
        A = T[T["key"].isin(keys)].copy()
        A["estimated"] = False
        if include_estimated:
            gl = [k for k in keys if re.match(r"^[GL](OPEN|SEBC|OBC|SC|ST|VJ|NT\d)$", k)]
            if gl:
                E = self._estimate_rows(gl, A["bid"].unique().tolist() or T["bid"].unique().tolist())
                if len(E):
                    E["estimated"] = True
                    A = pd.concat([A, E[A.columns.intersection(E.columns)]], ignore_index=True)
        if home_univ:
            hu = A["home_univ"].eq(home_univ)
            ok = (A["rel"] == "all") | ((A["rel"] == "home") & hu) | ((A["rel"] == "other") & ~hu)
            A = A[ok]
        rmse = (self.metrics or {}).get("rmse", 0.0)
        sg = np.where(A["estimated"], np.sqrt(sigma ** 2 + rmse ** 2), sigma)
        A["cutoff"] = A["expected_cutoff"].to_numpy(float)
        A["chance"] = chance(marks, A["cutoff"], sg)
        A["margin"] = float(marks) - A["cutoff"]
        A["verdict"] = verdict_of(A["chance"]) if len(A) else []
        A["seat_type"] = np.select([A["rel"] == "home", A["rel"] == "other"],
                                   ["Home-university seat", "Other-than-home seat"], "State-level seat")
        A = A.sort_values(["chance", "cutoff"], ascending=[False, False])
        best = A.drop_duplicates("bid").copy()
        cnt = A.groupby("bid").size()
        best["seats_considered"] = best["bid"].map(cnt).astype(int)
        order = {v: i for i, v in enumerate(VERDICTS)}
        best["_o"] = best["verdict"].map(order)
        best = best.sort_values(["_o", "cutoff"], ascending=[True, False]).drop(columns="_o")
        return best.reset_index(drop=True), A.reset_index(drop=True)


def _chain(a, *fallbacks):
    out = np.asarray(a, float).copy()
    for fb in fallbacks:
        fb = np.broadcast_to(np.asarray(fb, float), out.shape)
        m = np.isnan(out)
        out[m] = fb[m]
    return out
