"""Pure-fp32 sequence models: FusionGRU + single-step MLPControl
trained directly with fp64 Haversine distance loss on uniform 3-min windows.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ais.logging_utils import get_logger
from ais.metrics import SEED, r4, resolve_data_paths

log = get_logger(__name__)

EARTH_RADIUS_KM = 6371.0088
KM_PER_DEG_V2 = 111.32


def seed_everything(seed: int = SEED) -> None:
    """Seed python, numpy and torch (CPU + CUDA) and force deterministic cuDNN."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def haversine_loss_km(
    pred_lat_deg,
    pred_lon_deg,
    true_lat_deg,
    true_lon_deg,
    eps: float = 1e-14,
):
    """Exact differentiable Haversine distance loss (km) computed in fp64.

    Uses ``atan2(sqrt(a + eps), sqrt(1 - a + eps))`` with ``eps = 1e-14`` so
    the zero-distance floor is ~1.3 m (NOT ~4 km from clamping ``a`` at 1e-7)
    and gradients stay finite and accurate at 0 m, 100 m, 1 km, and 20 km.
    """
    import torch

    p1 = torch.deg2rad(pred_lat_deg.double())
    p2 = torch.deg2rad(true_lat_deg.double())
    dphi = p2 - p1
    dlam = torch.deg2rad(true_lon_deg.double() - pred_lon_deg.double())
    a = (
        torch.sin(dphi * 0.5).pow(2)
        + torch.cos(p1) * torch.cos(p2) * torch.sin(dlam * 0.5).pow(2)
    )
    a = a.clamp(min=0.0, max=1.0)
    c = 2.0 * torch.atan2(
        torch.sqrt(a + eps),
        torch.sqrt((1.0 - a).clamp(min=eps)),
    )
    return (EARTH_RADIUS_KM * c).mean()


def reconstruct_position_torch(dr_lat, dr_lon, res_north_km, res_east_km, ref_lat):
    """Reconstruct predicted (lat, lon) in fp64 from DR + (north, east) km."""
    import torch

    dr_lat_d = dr_lat.double()
    dr_lon_d = dr_lon.double()
    res_n_d = res_north_km.double()
    res_e_d = res_east_km.double()
    cos_lat = torch.cos(torch.deg2rad(ref_lat.double())).clamp(min=1e-6)
    pred_lat = dr_lat_d + res_n_d / KM_PER_DEG_V2
    pred_lon = dr_lon_d + res_e_d / (KM_PER_DEG_V2 * cos_lat)
    return pred_lat, pred_lon


def split_feature_groups_v2(set_name: str) -> dict[str, Any]:
    """Split a feature set into dynamic sequence vs static/context branches.

    * Dynamic branch (fed to GRU over 10 x 3-min steps): Set A kinematics
      (+ local Europe/Athens cyclical Set T when T is in the feature set).
    * Static/Exogenous branch (fed to dense extractor + embeddings at current
      step t): Sets B, C, D columns present in ``set_name``.
    Ensures exact 1-to-1 feature parity with LightGBM/Spark for every set.
    """
    from ais.config import SETS_V2, set_features_v2

    feats = set_features_v2(set_name)
    feat_set = set(feats)
    dyn_cols = list(SETS_V2["A"])
    if set(SETS_V2["T"]).issubset(feat_set):
        dyn_cols += list(SETS_V2["T"])
    dyn_set = set(dyn_cols)
    ctx_all = [c for c in feats if c not in dyn_set]
    use_ship_emb = "shiptype_group" in ctx_all
    use_harb_emb = "nearest_harbour_type" in ctx_all
    ctx_cont_cols = [
        c for c in ctx_all if c not in ("shiptype_group", "nearest_harbour_type")
    ]
    return {
        "all_feats": feats,
        "dyn_cols": dyn_cols,
        "ctx_cont_cols": ctx_cont_cols,
        "use_ship_emb": use_ship_emb,
        "use_harb_emb": use_harb_emb,
    }


def build_fusion_model_v2(
    kind: str,
    n_dyn: int,
    n_ctx_cont: int,
    use_ship_emb: bool,
    use_harb_emb: bool,
    hidden: int = 128,
    layers: int = 2,
    dropout: float = 0.1,
    n_ship_classes: int = 10,
    ship_emb_dim: int = 6,
    n_harb_classes: int = 4,
    harb_emb_dim: int = 3,
):
    """Build FusionGRU or single-step MLPControl."""
    import torch
    import torch.nn as nn

    def _make_ctx_branch():
        in_dim = (
            n_ctx_cont
            + (ship_emb_dim if use_ship_emb else 0)
            + (harb_emb_dim if use_harb_emb else 0)
        )
        if in_dim == 0:
            return None, 0
        out_dim = max(32, min(hidden, in_dim * 4))
        net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
        )
        return net, out_dim

    if kind == "gru":
        class FusionGRU(nn.Module):
            def __init__(self):
                super().__init__()
                self.use_ship_emb = use_ship_emb
                self.use_harb_emb = use_harb_emb
                self.n_ctx_cont = n_ctx_cont
                self.rnn = nn.GRU(
                    n_dyn, hidden, num_layers=layers, batch_first=True,
                    dropout=dropout if layers > 1 else 0.0,
                )
                self.ship_emb = (
                    nn.Embedding(n_ship_classes, ship_emb_dim) if use_ship_emb else None
                )
                self.harb_emb = (
                    nn.Embedding(n_harb_classes, harb_emb_dim) if use_harb_emb else None
                )
                self.ctx_net, ctx_out = _make_ctx_branch()
                self.head = nn.Sequential(
                    nn.Linear(hidden + ctx_out, hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, 2),
                )

            def forward(self, x_seq, c_cont=None, s_id=None, h_id=None):
                out, _ = self.rnn(x_seq)
                z = out[:, -1]
                if self.ctx_net is not None:
                    parts = []
                    if self.n_ctx_cont > 0 and c_cont is not None:
                        parts.append(c_cont)
                    if self.use_ship_emb and s_id is not None:
                        parts.append(self.ship_emb(s_id))
                    if self.use_harb_emb and h_id is not None:
                        parts.append(self.harb_emb(h_id))
                    z = torch.cat([z, self.ctx_net(torch.cat(parts, dim=1))], dim=1)
                return self.head(z)

        return FusionGRU()

    if kind == "mlp":
        class MLPControl(nn.Module):
            def __init__(self):
                super().__init__()
                self.use_ship_emb = use_ship_emb
                self.use_harb_emb = use_harb_emb
                self.n_ctx_cont = n_ctx_cont
                self.ship_emb = (
                    nn.Embedding(n_ship_classes, ship_emb_dim) if use_ship_emb else None
                )
                self.harb_emb = (
                    nn.Embedding(n_harb_classes, harb_emb_dim) if use_harb_emb else None
                )
                in_dim = (
                    n_dyn
                    + n_ctx_cont
                    + (ship_emb_dim if use_ship_emb else 0)
                    + (harb_emb_dim if use_harb_emb else 0)
                )
                self.net = nn.Sequential(
                    nn.Linear(in_dim, 256),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(128, 2),
                )

            def forward(self, x_seq, c_cont=None, s_id=None, h_id=None):
                # Single current step only (no sequence history)
                parts = [x_seq[:, -1] if x_seq.ndim == 3 else x_seq]
                if self.n_ctx_cont > 0 and c_cont is not None:
                    parts.append(c_cont)
                if self.use_ship_emb and s_id is not None:
                    parts.append(self.ship_emb(s_id))
                if self.use_harb_emb and h_id is not None:
                    parts.append(self.harb_emb(h_id))
                return self.net(torch.cat(parts, dim=1))

        return MLPControl()

    raise ValueError(f"unknown DL kind: {kind!r}")


class ResampledWindowStore:
    """Fast exact 10-step uniform window extractor over resampled Parquet."""

    def __init__(
        self,
        full_df: pd.DataFrame,
        dyn_cols: Sequence[str],
        fill_medians: Mapping[str, float],
        dyn_stats: Mapping[str, np.ndarray] | None = None,
        history_steps: int = 10,
    ):
        self.dyn_cols = list(dyn_cols)
        self.history_steps = int(history_steps)
        df = full_df.sort_values(["segment_id", "step_idx"], kind="mergesort").reset_index(drop=True)
        self.n = len(df)
        self.seg_codes, _ = pd.factorize(df["segment_id"], sort=False)
        self.step_idx = df["step_idx"].to_numpy(dtype=np.int32)

        raw = np.empty((self.n, len(self.dyn_cols)), dtype=np.float64)
        for j, c in enumerate(self.dyn_cols):
            vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            med = float(fill_medians.get(c, 0.0))
            if not np.isfinite(med):
                med = 0.0
            vals = np.where(np.isfinite(vals), vals, med)
            raw[:, j] = vals

        if dyn_stats is None:
            mean = raw.mean(axis=0)
            std = raw.std(axis=0)
            std[std < 1e-6] = 1.0
            self.dyn_stats = {"mean": mean, "std": std}
        else:
            self.dyn_stats = {"mean": np.asarray(dyn_stats["mean"], dtype=np.float64),
                              "std": np.asarray(dyn_stats["std"], dtype=np.float64)}
        self.feats = ((raw - self.dyn_stats["mean"]) / self.dyn_stats["std"]).astype(np.float32)
        self._lookup = pd.Series(
            np.arange(self.n, dtype=np.int64),
            index=pd.MultiIndex.from_arrays(
                [df["segment_id"].to_numpy(), self.step_idx]
            ),
        )

    def extract(self, selected: pd.DataFrame) -> np.ndarray:
        """Return (N, history_steps, n_dyn) float32 windows aligned to ``selected``."""
        idx = pd.MultiIndex.from_arrays([
            selected["segment_id"].to_numpy(),
            selected["step_idx"].to_numpy(dtype=np.int32),
        ])
        pos = self._lookup.reindex(idx).to_numpy(dtype=np.float64)
        if np.isnan(pos).any():
            raise RuntimeError(
                f"{int(np.isnan(pos).sum())} selected rows missing from ResampledWindowStore"
            )
        pos_i = pos.astype(np.int64)
        offs = np.arange(self.history_steps - 1, -1, -1, dtype=np.int64)
        rows = pos_i[:, None] - offs[None, :]
        if (rows < 0).any():
            raise RuntimeError("window extraction went below index 0 (invalid valid_hist)")
        # Verify segment continuity & exact step spacing
        if not np.all(self.seg_codes[rows] == self.seg_codes[pos_i][:, None]):
            raise RuntimeError("window crossed segment boundary")
        expected_steps = self.step_idx[pos_i][:, None] - offs[None, :]
        if not np.all(self.step_idx[rows] == expected_steps):
            raise RuntimeError("window contains non-contiguous 3-min steps")
        return self.feats[rows]


def _load_resampled_months(
    root: Path,
    year_months: Sequence[tuple[int, int]],
    columns: Sequence[str],
) -> pd.DataFrame:
    base = root / "data" / "work" / "resampled"
    frames: list[pd.DataFrame] = []
    cols = list(dict.fromkeys(columns))
    for yr, mo in year_months:
        p = base / f"year={int(yr)}" / f"month={int(mo):02d}"
        if not p.exists():
            raise FileNotFoundError(f"missing resampled partition: {p}")
        frames.append(pd.read_parquet(p, columns=cols))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def _zscore_context(
    df: pd.DataFrame,
    cont_cols: Sequence[str],
    fill_medians: Mapping[str, float],
    stats: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray | None, dict[str, np.ndarray] | None]:
    if not cont_cols:
        return None, None
    arr = np.empty((len(df), len(cont_cols)), dtype=np.float64)
    for j, c in enumerate(cont_cols):
        vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        med = float(fill_medians.get(c, 0.0))
        if not np.isfinite(med):
            med = 0.0
        arr[:, j] = np.where(np.isfinite(vals), vals, med)
    if stats is None:
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std[std < 1e-6] = 1.0
        stats = {"mean": mean, "std": std}
    norm = ((arr - stats["mean"]) / stats["std"]).astype(np.float32)
    return norm, dict(stats)


def _cat_tensors(df: pd.DataFrame, use_ship_emb: bool, use_harb_emb: bool):
    s_id = (
        np.clip(
            pd.to_numeric(df["shiptype_group"], errors="coerce").fillna(0).to_numpy(dtype=np.int64),
            0, 9,
        )
        if use_ship_emb else None
    )
    h_id = (
        np.clip(
            pd.to_numeric(df["nearest_harbour_type"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64) + 1,
            0, 3,
        )
        if use_harb_emb else None
    )
    return s_id, h_id


def run_dl_v2_horizon(
    profile: str,
    horizon: str,
    minutes: int,
    specs: Sequence[tuple[str, str, int]],  # list of (kind, set_name, seed)
    root: str | Path | None = None,
    predictions_dir: str | Path | None = None,
    epochs: int = 15,
    patience: int = 3,
    batch_size: int = 2048,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden: int = 128,
    layers: int = 2,
    max_train_rows: int | None = None,
    existing_rows: Iterable[dict[str, Any]] | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Train & evaluate FusionGRU / MLPControl in pure fp32 + fp64 Haversine loss."""
    import torch

    from ais.config import (
        HISTORY_STEPS,
        PROFILES,
        SETS_V2,
        TEST_STRIDE_STEPS,
        set_features_v2,
    )
    from ais.metrics import apply_fill_rules_v2, cap_rows, error_table_from_errors, haversine_km
    from ais.resample import adaptive_sample_train, uniform_sample_test

    paths = resolve_data_paths(root)
    root_path = Path(paths["root"])
    pred_dir = Path(predictions_dir) if predictions_dir is not None else paths["predictions_dir"]
    pred_dir.mkdir(parents=True, exist_ok=True)
    prof = PROFILES[profile]
    rows = list(existing_rows or [])
    done = {(r["model"], r["set"], r["horizon"], int(r["seed"])) for r in rows}
    pending = [(k, s, sd) for (k, s, sd) in specs if (k, s, horizon, int(sd)) not in done]
    if not pending:
        return rows

    all_e = set_features_v2("E")
    meta_cols = [
        "t", "vessel_id", "segment_id", "year", "month", "step_idx",
        "is_maneuver", f"valid_{horizon}",
        f"{horizon}_lat", f"{horizon}_lon",
        f"dr_{horizon}_lat", f"dr_{horizon}_lon",
        "nearest_harbour_type", "shiptype_group",
        "dist_nearest_harbour_km", "dist_nearest_island_km", "in_piraeus_port", "wspd",
    ]
    load_cols = list(dict.fromkeys(meta_cols + all_e))

    t_load = time.perf_counter()
    tr_full = _load_resampled_months(root_path, prof.train, load_cols)
    va_full = _load_resampled_months(root_path, prof.val, load_cols)
    te_full = _load_resampled_months(root_path, prof.test, load_cols)

    # Filter valid windows for sampled selections (keep full frames for window lookup)
    tr_sel = tr_full[tr_full[f"valid_{horizon}"] == 1].reset_index(drop=True)
    tr_sel = adaptive_sample_train(tr_sel, seed=SEED)
    if max_train_rows is not None and len(tr_sel) > max_train_rows:
        tr_sel = cap_rows(tr_sel, max_train_rows, seed=SEED)
    va_sel = va_full[va_full[f"valid_{horizon}"] == 1].reset_index(drop=True)
    va_sel = uniform_sample_test(va_sel, stride_steps=TEST_STRIDE_STEPS)
    te_sel = te_full[te_full[f"valid_{horizon}"] == 1].reset_index(drop=True)
    te_sel = uniform_sample_test(te_sel, stride_steps=TEST_STRIDE_STEPS)

    # Fit medians strictly on training rows (selected adaptive train rows)
    _, fill_stats = apply_fill_rules_v2(tr_sel, feature_cols=all_e)
    medians = fill_stats["medians"]

    # Cache window stores keyed by dynamic column tuple (only 2: A and A+T!)
    store_cache: dict[tuple[str, ...], dict[str, Any]] = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(
        "[dl_v2] %s loaded in %.1fs | train=%s val=%s test=%s device=%s (fp32/fp64 loss)",
        horizon, time.perf_counter() - t_load, f"{len(tr_sel):,}",
        f"{len(va_sel):,}", f"{len(te_sel):,}", device,
    )

    def _get_windows(dyn_cols: list[str]):
        key = tuple(dyn_cols)
        if key not in store_cache:
            st_tr = ResampledWindowStore(tr_full, dyn_cols, medians, dyn_stats=None, history_steps=HISTORY_STEPS)
            st_va = ResampledWindowStore(va_full, dyn_cols, medians, dyn_stats=st_tr.dyn_stats, history_steps=HISTORY_STEPS)
            st_te = ResampledWindowStore(te_full, dyn_cols, medians, dyn_stats=st_tr.dyn_stats, history_steps=HISTORY_STEPS)
            store_cache[key] = {
                "x_tr": st_tr.extract(tr_sel),
                "x_va": st_va.extract(va_sel),
                "x_te": st_te.extract(te_sel),
            }
            del st_tr, st_va, st_te
        return store_cache[key]

    # Geo target tensors in fp64 (no bf16 rounding!)
    def _geo_tensors(frame: pd.DataFrame):
        return (
            torch.from_numpy(frame[f"dr_{horizon}_lat"].to_numpy(dtype=np.float64)),
            torch.from_numpy(frame[f"dr_{horizon}_lon"].to_numpy(dtype=np.float64)),
            torch.from_numpy(frame["lat"].to_numpy(dtype=np.float64)),
            torch.from_numpy(frame[f"{horizon}_lat"].to_numpy(dtype=np.float64)),
            torch.from_numpy(frame[f"{horizon}_lon"].to_numpy(dtype=np.float64)),
        )

    dr_lat_tr, dr_lon_tr, lat_tr, fut_lat_tr, fut_lon_tr = _geo_tensors(tr_sel)
    dr_lat_va, dr_lon_va, lat_va, fut_lat_va, fut_lon_va = _geo_tensors(va_sel)
    dr_lat_te, dr_lon_te, lat_te, fut_lat_te, fut_lon_te = _geo_tensors(te_sel)

    for kind, set_name, run_seed in pending:
        spec = split_feature_groups_v2(set_name)
        wd = _get_windows(spec["dyn_cols"])
        c_tr, c_stats = _zscore_context(tr_sel, spec["ctx_cont_cols"], medians, None)
        c_va, _ = _zscore_context(va_sel, spec["ctx_cont_cols"], medians, c_stats)
        c_te, _ = _zscore_context(te_sel, spec["ctx_cont_cols"], medians, c_stats)
        s_tr, h_tr = _cat_tensors(tr_sel, spec["use_ship_emb"], spec["use_harb_emb"])
        s_va, h_va = _cat_tensors(va_sel, spec["use_ship_emb"], spec["use_harb_emb"])
        s_te, h_te = _cat_tensors(te_sel, spec["use_ship_emb"], spec["use_harb_emb"])

        seed_everything(int(run_seed))
        model = build_fusion_model_v2(
            kind,
            n_dyn=len(spec["dyn_cols"]),
            n_ctx_cont=len(spec["ctx_cont_cols"]),
            use_ship_emb=spec["use_ship_emb"],
            use_harb_emb=spec["use_harb_emb"],
            hidden=hidden,
            layers=layers,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        # Keep tensors on CPU for large train sets, batch-move to GPU (pure fp32!)
        x_tr_t = torch.from_numpy(wd["x_tr"])
        c_tr_t = torch.from_numpy(c_tr) if c_tr is not None else None
        s_tr_t = torch.from_numpy(s_tr) if s_tr is not None else None
        h_tr_t = torch.from_numpy(h_tr) if h_tr is not None else None

        x_va_t = torch.from_numpy(wd["x_va"]).to(device)
        c_va_t = torch.from_numpy(c_va).to(device) if c_va is not None else None
        s_va_t = torch.from_numpy(s_va).to(device) if s_va is not None else None
        h_va_t = torch.from_numpy(h_va).to(device) if h_va is not None else None

        va_dr_lat_d, va_dr_lon_d = dr_lat_va.to(device), dr_lon_va.to(device)
        va_lat_d = lat_va.to(device)
        va_fut_lat_d, va_fut_lon_d = fut_lat_va.to(device), fut_lon_va.to(device)

        best_val = float("inf")
        best_state = None
        best_epoch = 0
        bad = 0
        rng = np.random.default_rng(int(run_seed) + 101)
        t0 = time.perf_counter()

        for ep in range(epochs):
            model.train()
            order = rng.permutation(len(tr_sel))
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                xb = x_tr_t[idx].to(device, non_blocking=True)
                cb = c_tr_t[idx].to(device, non_blocking=True) if c_tr_t is not None else None
                sb = s_tr_t[idx].to(device, non_blocking=True) if s_tr_t is not None else None
                hb = h_tr_t[idx].to(device, non_blocking=True) if h_tr_t is not None else None
                optimizer.zero_grad(set_to_none=True)
                # Pure fp32 forward pass; fp64 reconstruction + Haversine loss!
                pred_res = model(xb, cb, sb, hb)
                p_lat, p_lon = reconstruct_position_torch(
                    dr_lat_tr[idx].to(device, non_blocking=True),
                    dr_lon_tr[idx].to(device, non_blocking=True),
                    pred_res[:, 0], pred_res[:, 1],
                    lat_tr[idx].to(device, non_blocking=True),
                )
                loss = haversine_loss_km(
                    p_lat, p_lon,
                    fut_lat_tr[idx].to(device, non_blocking=True),
                    fut_lon_tr[idx].to(device, non_blocking=True),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            # Validation in fp64 Haversine km
            model.eval()
            tot_loss, tot_n = 0.0, 0
            with torch.no_grad():
                for s0 in range(0, len(va_sel), 8192):
                    sl = slice(s0, s0 + 8192)
                    pred_res = model(
                        x_va_t[sl],
                        c_va_t[sl] if c_va_t is not None else None,
                        s_va_t[sl] if s_va_t is not None else None,
                        h_va_t[sl] if h_va_t is not None else None,
                    )
                    p_lat, p_lon = reconstruct_position_torch(
                        va_dr_lat_d[sl], va_dr_lon_d[sl],
                        pred_res[:, 0], pred_res[:, 1], va_lat_d[sl],
                    )
                    vl = haversine_loss_km(p_lat, p_lon, va_fut_lat_d[sl], va_fut_lon_d[sl])
                    cnt = int(pred_res.shape[0])
                    tot_loss += float(vl.item()) * cnt
                    tot_n += cnt
            val_mae = tot_loss / max(tot_n, 1)
            if val_mae < best_val - 1e-4:
                best_val = val_mae
                best_epoch = ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
            if bad >= patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.to(device).eval()

        # Score validation moving MAE + untouched test once
        def _eval_split(x_arr, c_arr, s_arr, h_arr, dr_lat_t, dr_lon_t, lat_t, fl_t, fn_t, frame):
            x_t = torch.from_numpy(x_arr)
            c_t = torch.from_numpy(c_arr) if c_arr is not None else None
            s_t = torch.from_numpy(s_arr) if s_arr is not None else None
            h_t = torch.from_numpy(h_arr) if h_arr is not None else None
            p_lats, p_lons = [], []
            with torch.no_grad():
                for s0 in range(0, len(frame), 8192):
                    sl = slice(s0, s0 + 8192)
                    pred_res = model(
                        x_t[sl].to(device),
                        c_t[sl].to(device) if c_t is not None else None,
                        s_t[sl].to(device) if s_t is not None else None,
                        h_t[sl].to(device) if h_t is not None else None,
                    )
                    pl, pn = reconstruct_position_torch(
                        dr_lat_t[sl].to(device), dr_lon_t[sl].to(device),
                        pred_res[:, 0], pred_res[:, 1], lat_t[sl].to(device),
                    )
                    p_lats.append(pl.cpu().numpy())
                    p_lons.append(pn.cpu().numpy())
            pl_np = np.concatenate(p_lats)
            pn_np = np.concatenate(p_lons)
            err = haversine_km(pl_np, pn_np, fl_t.numpy(), fn_t.numpy())
            return pl_np, pn_np, err, error_table_from_errors(frame, err)

        _, _, _, va_m = _eval_split(
            wd["x_va"], c_va, s_va, h_va, dr_lat_va, dr_lon_va, lat_va, fut_lat_va, fut_lon_va, va_sel
        )
        pl_te, pn_te, err_te, te_m = _eval_split(
            wd["x_te"], c_te, s_te, h_te, dr_lat_te, dr_lon_te, lat_te, fut_lat_te, fut_lon_te, te_sel
        )
        elapsed = time.perf_counter() - t0

        # Save test predictions for bootstrap & subgroup tables
        out_df = pd.DataFrame({
            "t": te_sel["t"].to_numpy(),
            "vessel_id": te_sel["vessel_id"].to_numpy(),
            "segment_id": te_sel["segment_id"].to_numpy(),
            "year": te_sel["year"].to_numpy(),
            "month": te_sel["month"].to_numpy(),
            "speed": te_sel["speed"].to_numpy(dtype=np.float64),
            "is_maneuver": te_sel["is_maneuver"].to_numpy(dtype=np.int8),
            "shiptype_group": te_sel["shiptype_group"].to_numpy(dtype=np.int16),
            "dist_nearest_harbour_km": te_sel["dist_nearest_harbour_km"].to_numpy(dtype=np.float64),
            "dist_nearest_island_km": te_sel["dist_nearest_island_km"].to_numpy(dtype=np.float64),
            "in_piraeus_port": te_sel["in_piraeus_port"].to_numpy(dtype=np.int8),
            "wspd": te_sel["wspd"].to_numpy(dtype=np.float64),
            "fut_lat": te_sel[f"{horizon}_lat"].to_numpy(dtype=np.float64),
            "fut_lon": te_sel[f"{horizon}_lon"].to_numpy(dtype=np.float64),
            "pred_lat": pl_te,
            "pred_lon": pn_te,
            "err_km": err_te,
        })
        pp = pred_dir / f"dl_v2_{kind}_{horizon}_{set_name}_s{int(run_seed)}.parquet"
        tmp_pp = pp.with_suffix(".parquet.tmp")
        out_df.to_parquet(tmp_pp, index=False)
        tmp_pp.replace(pp)

        row = {
            "model": kind,
            "set": set_name,
            "n_features": len(spec["all_feats"]),
            "n_dyn": len(spec["dyn_cols"]),
            "n_ctx_cont": len(spec["ctx_cont_cols"]),
            "use_ship_emb": spec["use_ship_emb"],
            "use_harb_emb": spec["use_harb_emb"],
            "horizon": horizon,
            "horizon_min": int(minutes),
            "seed": int(run_seed),
            "target_mode": "residual_dr_fp64_haversine",
            "precision": "fp32_model_fp64_loss",
            "best_epoch": int(best_epoch),
            "val_mae": r4(va_m["mae"]),
            "val_moving_mae": r4(va_m["moving_mae"]),
            "mae": r4(te_m["mae"]),
            "rmse": r4(te_m["rmse"]),
            "p95": r4(te_m["p95"]),
            "moving_mae": r4(te_m["moving_mae"]),
            "berthed_mae": r4(te_m["berthed_mae"]),
            "moving_n": int(te_m["moving_n"]),
            "berthed_n": int(te_m["berthed_n"]),
            "n": int(te_m["n"]),
            "train_rows": int(len(tr_sel)),
            "val_rows": int(len(va_sel)),
            "seconds": round(elapsed, 1),
            "device": str(device),
        }
        rows.append(row)
        if on_row is not None:
            on_row(row)
        if verbose:
            log.info(
                "[dl_v2] %s %3s %-6s s%s: underway=%.4f all=%.4f berthed=%.4f (ep=%s, %.1fs)",
                horizon, kind, set_name, run_seed, te_m["moving_mae"], te_m["mae"],
                te_m["berthed_mae"], best_epoch, elapsed,
            )
        del model, optimizer, scheduler, x_tr_t, c_tr_t, s_tr_t, h_tr_t, x_va_t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows
