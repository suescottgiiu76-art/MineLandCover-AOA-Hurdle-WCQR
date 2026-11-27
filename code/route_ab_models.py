from __future__ import annotations

import os
import threading
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn
from catboost import CatBoostRegressor
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier, XGBRegressor

REGIONS = ("Africa", "Latin_America_Caribbean", "Oceania", "Southeast_Asia")
SEEDS = (11, 23, 37, 41, 53, 67, 79, 83, 97, 105, 109, 127, 139, 149, 163, 173, 181, 191, 211, 223)
GAMMAS = (0.0, 0.1, 0.35, 1.0, 3.0)
GRID_A = np.array([.05, .15, .25, .35, .45, .55, .65, .75, .85, .95])
GRID_B = np.array([.05, .25, .5, .75, .95])
EXTENDED = ("pct_open_pit", "pct_waste_dumping_site", "pct_bare_soil", "pct_general_disturbed_land",
            "pct_water_body", "pct_facility", "P12_mm", "P36_annual_mm", "P_anom_mm", "DEF12_mm", "T12_C")
torch.set_num_threads(1)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def load_cohorts(data_dir):
    d = pd.read_csv(data_dir / "Four_Regions_A5_Climate_Enhanced_8885.csv", low_memory=False)
    annual = pd.read_parquet(data_dir / "Annual_Source_Reclamation_8885.parquet")
    d = d.merge(annual, left_on="v3_polygon_id", right_on="polygon_id", validate="one_to_one")
    assert len(d) == len(annual) == 8885 and d.record_id.is_unique and d.geo_row_index.is_unique
    area = d.mine_area_km2.to_numpy(float)
    past = d[[f"reclamation_area_km2_{year}" for year in range(2013, 2023)]].to_numpy(float)
    assert set(d.region) == set(REGIONS) and (area > 0).all() and np.isfinite(past).all() and (past >= 0).all()
    assert (d.target_year == d.snapshot_year + 1).all()
    assert d.groupby("block100_id").region.nunique().max() == 1 and d.block100_id.nunique() == 1311
    ids = d[["region", "site_id", "v3_polygon_id", "snapshot_year", "target_year"]]
    membership = pd.read_csv(data_dir / "phase_B_LOCO_frozen_membership.csv")
    folds = pd.read_csv(data_dir / "inner_spatial_100km_folds.csv")
    fold_maps = {}
    for region in REGIONS:
        comparison = membership[membership.outer_fold.eq("LOCO__"+region)].merge(ids, validate="one_to_one")
        assert len(comparison) == len(d) and np.array_equal(comparison.role.eq("TEST"), comparison.region.eq(region))
        sel = folds[folds.outer_test_region.eq(region)]
        mapped = d.geo_row_index.map(sel.set_index("row_index").inner_spatial_fold)
        assert mapped.notna().equals(d.region.ne(region))
        assert d.assign(fold=mapped).groupby("block100_id").fold.nunique().max() == 1
        assert set(mapped.dropna()) == set(range(5))
        fold_maps[region] = dict(zip(d.record_id, mapped.fillna(-1).astype(int)))
    idx = np.arange(len(d))
    snapshot = d.snapshot_year.to_numpy(int)
    lags = np.column_stack([past[idx, snapshot - 2013 - offset] / area for offset in range(5)])
    y = d.target_next_reclamation_intensity.to_numpy(float)
    assert np.allclose(y, past[idx, snapshot + 1 - 2013] / area, rtol=0, atol=1e-12)
    snapshot_columns = d[["record_id", "region", "block100_id", "target_year"]].copy()
    snapshot_columns["y"] = y
    snapshot_columns["h5"] = lags.mean(axis=1)
    h5 = snapshot_columns.assign(error=lambda x: abs(x.y - x.h5)).groupby("region").error.mean()
    assert round(h5.mean(), 6) == 0.011865
    hist = np.column_stack([d.past5_damage_last_km2.to_numpy(float) / area,
                            d.past5_damage_mean_km2.to_numpy(float) / area])
    static = np.column_stack([np.log1p(area), d.pct_vegetation.to_numpy(float)])
    snap_core = np.column_stack([lag_features(lags), np.log1p(100 * hist), static])
    snap_ext = np.column_stack([snap_core, d[list(EXTENDED)].to_numpy(float)])
    snap_norm = np.column_stack([hist, lags[:, 0], lags.mean(axis=1)])
    panels, panel_lags, panel_core, panel_norm = [], [], [], []
    for year in range(2018, 2023):
        ix = year - 2013
        pl = past[:, ix-5:ix][:, ::-1] / area[:, None]
        part = snapshot_columns.assign(target_year=year, y=past[:, ix] / area, h5=pl.mean(axis=1))
        panels.append(part)
        panel_lags.append(pl)
        panel_core.append(np.column_stack([lag_features(pl), np.log1p(area)]))
        panel_norm.append(np.column_stack([pl[:, 0], pl.mean(axis=1)]))
    p = pd.concat(panels, ignore_index=True)
    assert len(p) == 44425 and not p.duplicated(["record_id", "target_year"]).any()
    return {
        "snapshot": (snapshot_columns, lags, {"core": snap_core, "extended": snap_ext}, snap_norm),
        "panel": (p, np.concatenate(panel_lags), {"core": np.concatenate(panel_core)}, np.concatenate(panel_norm)),
    }, fold_maps, h5.to_dict()


def lag_features(lags):
    return np.column_stack([np.log1p(100 * lags), np.log1p(100 * lags.mean(axis=1)),
                            np.log1p(100 * lags[:, :3].mean(axis=1)), np.log1p(100 * lags.max(axis=1)),
                            (lags > 0).mean(axis=1)])


def standardize(x, training):
    median = np.nanmedian(x[training], axis=0)
    assert np.isfinite(median).all(), "all-missing feature in source fit"
    clean = np.where(np.isfinite(x), x, median)
    sd = clean[training].std(axis=0)
    sd[sd < 1e-8] = 1.
    return np.ascontiguousarray((clean - clean[training].mean(axis=0)) / sd, dtype=np.float32)


def inverse_hurdle(p, pos_q, grid, tau):
    u = 1 - (1 - tau) / np.maximum(p, 1e-12)
    u = np.clip(u, 0, 1)
    # Linear interpolation on conditional grid with zero lower anchor and flat upper tail.
    grid = np.r_[0, grid, 1]
    q = np.column_stack([np.zeros(len(p)), pos_q, pos_q[:, -1]])
    j = np.clip(np.searchsorted(grid, u, side="right") - 1, 0, len(grid)-2)
    a = np.arange(len(p))
    out = q[a, j] + (q[a, j+1] - q[a, j]) * (u - grid[j]) / (grid[j+1] - grid[j])
    return np.expm1(np.maximum(out, 0)) / 100.


def aoa_ratio(xtr, xe):
    tree = cKDTree(xtr)
    ref = tree.query(xtr, k=2)[0][:, 1]
    positive = ref[ref > 0]
    normalizer = np.quantile(positive, .75) if len(positive) else 1.
    return tree.query(xe)[0] / max(normalizer, 1e-9)


def gate(point, h5, ratio, gamma, force_zero):
    alpha = np.exp(-gamma * np.maximum(ratio - 1, 0)**2)
    pred = np.expm1(np.log1p(100*h5) + alpha * (np.log1p(100*point) - np.log1p(100*h5))) / 100
    return np.where(force_zero, 0., np.maximum(pred, 0))


def density_ratio(x, tr, te, queries):
    # No target y is passed. Each year in the panel gets an independent target-X fit.
    n, m = len(tr), len(te)
    lr = LogisticRegression(C=.5, max_iter=300)
    lr.fit(np.vstack([x[tr], x[te]]), np.r_[np.zeros(n), np.ones(m)])
    p = np.clip(lr.predict_proba(x[queries])[:, 1], 1e-6, 1-1e-6)
    return np.clip((p / (1-p)) * (n / m), .2, 5.)


def tree_predictions(xtr, ytr, xe, seed, threads, trials=False, means=True):
    params = dict(n_estimators=4 if trials else 100, max_depth=4, learning_rate=.055,
                  subsample=.86, colsample_bytree=.85, tree_method="hist", device="cuda",
                  max_bin=96, random_state=seed, verbosity=0, n_jobs=threads)
    labels = (ytr > 0)
    ylog = np.log1p(100*ytr)
    clf = XGBClassifier(**params).fit(xtr, labels.astype(int))
    p = clf.predict_proba(xe)[:, 1]
    model = XGBRegressor(**params, objective="reg:quantileerror", quantile_alpha=GRID_A)
    qs = np.maximum.accumulate(np.maximum(model.fit(xtr[labels], ylog[labels]).predict(xe), 0), axis=1)
    mean = None
    if means:
        mean = np.maximum(XGBRegressor(**params, objective="reg:squarederror").fit(xtr, ytr).predict(xe), 0)
    return p, qs, mean


class HurdleNet(nn.Module):
    def __init__(self, static_dim):
        super().__init__()
        self.gru = nn.GRU(1, 24, batch_first=True)
        self.project = nn.Linear(24 + static_dim, 64)
        self.residual = nn.Sequential(nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Dropout(.12), nn.Linear(64, 64))
        self.p = nn.Linear(64, 1)
        self.base = nn.Linear(64, 1)
        self.steps = nn.Linear(64, 4)
        self.mean = nn.Linear(64, 1)

    def forward(self, x, s, h):
        _, enc = self.gru(s)
        z = self.project(torch.cat([enc[-1], x], dim=1))
        z = z + self.residual(z)
        q0 = h + .12 * self.base(z).squeeze(1)
        gaps = .12 * nn.functional.softplus(self.steps(z))
        q = torch.cat([q0[:, None], q0[:, None] + torch.cumsum(gaps, dim=1)], dim=1)
        return self.p(z).squeeze(1), q, nn.functional.softplus(self.mean(z).squeeze(1)-3.)


def neural_predictions(xtr, ltr, htr, ytr, xe, le, he, seed, progress, trials=False):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    tensor = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
    x, s, h, y = tensor(xtr), tensor(np.log1p(100*ltr[:, ::-1])[..., None]), tensor(np.log1p(100*htr)), tensor(ytr)
    ylog = torch.log1p(100*y)
    ybin = (y > 0).float()
    model = HurdleNet(x.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.001)
    q_grid = tensor(GRID_B)[None, :]
    epochs = 1 if trials else 24
    model.train()
    for epoch in range(epochs):
        for indices in torch.randperm(len(y), device=dev).split(2048):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, qs, direct = model(x[indices], s[indices], h[indices])
                positive = ybin[indices]
                error = ylog[indices, None] - qs.float()
                quant = torch.maximum(q_grid*error, (q_grid-1)*error)
                pinball = (quant * positive[:, None]).sum() / (5 * positive.sum().clamp(min=1))
                mse = (100*(direct.float()-y[indices])).square().mean()
                loss = pinball + .15*nn.functional.binary_cross_entropy_with_logits(logits.float(), positive) + .025*mse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
        if progress and ((epoch+1) % 4 == 0 or epoch+1 == epochs):
            progress(epoch+1, epochs, float(loss.detach()))
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        p, q, mean = model(tensor(xe), tensor(np.log1p(100*le[:, ::-1])[..., None]), tensor(np.log1p(100*he)))
    return (torch.sigmoid(p.float()).cpu().numpy(), q.float().clamp(min=0).cpu().numpy(),
            mean.float().cpu().numpy())


def summarize_raw(p, q, mean, grid):
    p = np.asarray(p, dtype=float)
    return dict(p=p, mid=inverse_hurdle(p, q, grid, .5), lo=inverse_hurdle(p, q, grid, .05),
                hi=inverse_hurdle(p, q, grid, .95), direct=mean)


def baselines(x, y, tr, te, seed, threads, trials=False):
    x = standardize(x, tr)
    iterations = 4 if trials else 150
    rf = RandomForestRegressor(n_estimators=iterations, min_samples_leaf=5, max_features=.75,
                               random_state=seed, n_jobs=threads)
    hypo = dict(iterations=iterations, depth=5, learning_rate=.075, random_seed=seed, task_type="GPU",
                thread_count=threads, allow_writing_files=False, verbose=False)
    out = {"RF_M1norm_MSE": np.maximum(rf.fit(x[tr], y[tr]).predict(x[te]), 0)}
    for loss in ("RMSE", "MAE"):
        cat = CatBoostRegressor(**hypo, loss_function=loss)
        out["CatBoost_M1norm_"+loss] = np.maximum(cat.fit(x[tr], y[tr]).predict(x[te]), 0)
    # Standard two-part baseline, a separate auxiliary prediction model on y>0.
    cfg = dict(n_estimators=iterations, max_depth=4, learning_rate=.055, tree_method="hist",
               device="cuda", max_bin=96, random_state=seed, n_jobs=threads, verbosity=0)
    positive = y[tr] > 0
    p = XGBClassifier(**cfg).fit(x[tr], positive.astype(int)).predict_proba(x[te])[:, 1]
    magnitude = XGBRegressor(**cfg).fit(x[tr][positive], y[tr][positive]).predict(x[te])
    out["Traditional_Two_Part_Soft"] = p*np.maximum(magnitude, 0)
    return out


def threads_budget():
    idle = 1 - psutil.cpu_percent(interval=.2)/100.
    return max(1, min(12, int(.7*idle*psutil.cpu_count())))
