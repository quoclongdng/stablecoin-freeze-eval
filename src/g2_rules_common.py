"""Shared helpers for the value-aligned decision rules (g2_rules*.py): data preparation, the temporal fit/validation split,
model fitting, the logistic pipeline, top-of-queue selection and bootstrap percentiles.
Constants mirror g2_run.py (folds, embargo, cap, seed, features, hyperparameters)."""
import math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
import params as P

G2_DIR = f"{P.DATA}/g2"
SEED = P.SEED
STARTS = ["2024-12-05", "2025-07-04", "2025-12-01", "2026-05-04"]
END = "2026-11-23"
EMB = 30
CAP = 1e6
B_BOOT = 2000

FLOOR1 = ["deg_all", "deg30", "age", "ntx_all", "ntx30", "compl", "recency", "ntok_max"]
GA = ["bal_usdt", "bal_usdc", "bal_pyusd", "dnet7", "dnet30", "dnet30_usdt", "share_in7", "share_in30"]
GB = ["in1", "out1", "in7", "out7", "in30", "out30", "in90", "out90", "maxin30",
      "nin7", "nout7", "nin30", "nout30", "nin90", "nout90", "inu30", "outu30", "inu90", "outu90"]
GC = ["scp7", "scp30", "scp90", "act7", "act30", "act90", "rec_in", "burst"]
GD = ["x_ncp", "x_ntx", "x_ntx30", "x_in", "x_in30", "x_out", "x_out30", "x_rec"]
FULL = FLOOR1 + GA + GB + GC + GD

BASE_HP = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=SEED, early_stopping=False)


def prep(df):
    rec = ["rec_in", "x_rec"]
    for col in df.columns:
        if col in FULL and col not in rec and col not in ("compl", "burst", "share_in7", "share_in30"):
            df[col] = df[col].fillna(0.0)
    df["compl"] = df["active_days"].fillna(0) / (df["age"] + 1)
    df["burst"] = df["max_daily_n"] / (df["ntx_all"] / df["active_days"]).replace(0, np.nan)
    bt = df[["bal_usdt", "bal_usdc", "bal_pyusd"]].clip(lower=0).sum(axis=1)
    df["share_in7"] = df["in7"] / np.maximum(bt, 1.0)
    df["share_in30"] = df["in30"] / np.maximum(bt, 1.0)
    df["D"] = pd.to_datetime(df["D"])
    return df


def split_temporal_val(tr, val_frac=0.15):
    """Strict temporal train/val split: last ~15% of purged train window by date."""
    tr = tr.sort_values(["D", "address"]).reset_index(drop=True)
    n_fit = int(len(tr) * (1.0 - val_frac))
    cutoff_date = tr["D"].iloc[n_fit]
    fit_mask = (tr["D"] < cutoff_date).values
    val_mask = ~fit_mask
    # Fallback if cutoff_date puts too few rows in val or fit
    if val_mask.sum() < 50 or fit_mask.sum() < 50:
        fit_mask = np.arange(len(tr)) < n_fit
        val_mask = ~fit_mask
    return tr.iloc[fit_mask].reset_index(drop=True), tr.iloc[val_mask].reset_index(drop=True), str(cutoff_date.date())


def fit_gbdt_g2_exact(tr, feats):
    """Same fit as g2_run.py: rounds chosen on the last 15% of the window, then refit on the full window."""
    tr = tr.sort_values(["D", "address"]).reset_index(drop=True)
    y = tr["y"].values
    n_fit = int(len(tr) * 0.85)
    m = HistGradientBoostingClassifier(max_iter=500, **BASE_HP).fit(tr[feats].values[:n_fit], y[:n_fit])
    Xv, yv = tr[feats].values[n_fit:], y[n_fit:]
    losses = [log_loss(yv, p[:, 1], labels=[0, 1]) for p in m.staged_predict_proba(Xv)]
    best = int(np.argmin(losses)) + 1
    m = HistGradientBoostingClassifier(max_iter=best, **BASE_HP).fit(tr[feats].values, y)
    return m, best


def fit_gbdt_early_stop(tr_fit, tr_val, feats, hp, sw_fit=None, sw_val=None):
    """Fit HistGBDT on tr_fit with early stopping on tr_val log-loss."""
    Xf, yf = tr_fit[feats].values, tr_fit["y"].values
    Xv, yv = tr_val[feats].values, tr_val["y"].values
    m = HistGradientBoostingClassifier(max_iter=500, **hp)
    if sw_fit is not None:
        m.fit(Xf, yf, sample_weight=sw_fit)
    else:
        m.fit(Xf, yf)
    losses = []
    for p in m.staged_predict_proba(Xv):
        losses.append(log_loss(yv, p[:, 1], labels=[0, 1], sample_weight=sw_val))
    best = int(np.argmin(losses)) + 1
    m_best = HistGradientBoostingClassifier(max_iter=best, **hp)
    if sw_fit is not None:
        m_best.fit(Xf, yf, sample_weight=sw_fit)
    else:
        m_best.fit(Xf, yf)
    return m_best, best, float(losses[best - 1])


class SignedLogLogistic:
    """Logistic Regression (L2) with median impute + signed log1p + StandardScaler fit on train only."""
    def __init__(self, C=1.0, random_state=SEED):
        self.C = C
        self.random_state = random_state
        self.medians_ = None
        self.scaler_ = None
        self.clf_ = None

    def _transform(self, X, fit=False):
        X = np.asarray(X, dtype=np.float64).copy()
        if fit:
            self.medians_ = np.nanmedian(X, axis=0)
            self.medians_ = np.where(np.isnan(self.medians_), 0.0, self.medians_)
        nan_mask = np.isnan(X)
        if nan_mask.any():
            inds = np.where(nan_mask)
            X[inds] = np.take(self.medians_, inds[1])
        X = np.sign(X) * np.log1p(np.abs(X))
        if fit:
            self.scaler_ = StandardScaler()
            X = self.scaler_.fit_transform(X)
        else:
            X = self.scaler_.transform(X)
        return X

    def fit(self, X, y):
        Xt = self._transform(X, fit=True)
        self.clf_ = LogisticRegression(C=self.C, max_iter=1000, random_state=self.random_state)
        self.clf_.fit(Xt, y)
        return self

    def predict_proba(self, X):
        Xt = self._transform(X, fit=False)
        return self.clf_.predict_proba(Xt)


def ceil_score(y, usd):
    return y * (1.0 + usd / 1e9)


def top_idx_pct(score, tie, b, w=None):
    order = np.lexsort((tie, -score))
    if w is None:
        return order[:math.ceil(b * len(score))]
    cw = np.cumsum(w[order])
    return order[(cw - w[order]) < b * w.sum()]


def top_idx_topk(score, tie, K, w):
    order = np.lexsort((tie, -score))
    cw = np.cumsum(w[order])
    return order[(cw - w[order]) < K]


def ci95(arr):
    x = np.asarray(arr, dtype=float)
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
