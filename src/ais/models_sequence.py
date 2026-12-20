"""Deep-learning trajectory models: MLP, GRU, LSTM, TCN; AIS-only vs context.

Every model predicts the future position on identical July rows, with two
target parameterisations compared explicitly:
* ``residual`` - predict the dead-reckoning correction (north/east km), then
  reconstruct position as DR + correction (same target as the tabular models);
* ``direct``   - predict the future displacement from the current position
  (implicitly learning the dead-reckoning drift), then reconstruct as
  position + displacement.

DL families / variants:
* ``mlp``  on current-row features: ``ais_only`` (set A, 13 kinematic
  features) / ``ais_only_direct``, ``context`` (set E, all 23 features) /
  ``context_direct`` - matched target-mode controls on both sides;
* ``gru``  over the last 10 cleaned messages: ``ais_only`` / ``ais_only_direct``
  (window only), ``context`` / ``context_direct`` (window + shiptype embedding,
  harbour distance, ETA, acceleration, speed ratio) - matched target-mode
  controls so context vs ais_only is not confounded with residual vs direct;
* ``lstm`` context-augmented sequence model;
* ``tcn``  causal dilated 1-D convolutional sequence model (alternative arch).

Protocol (no July tuning):
* tune phase: train on May rows (capped), early-stop on June rows (capped) by
  validation loss; record best epoch and June validation MAE;
* final phase: retrain on May+June rows (capped) for the frozen best epoch and
  evaluate July once;
* deterministic seeds; the core seeded comparisons repeat the final phase
  with seeds 42/43/44 to report seed variance; CUDA with bf16 autocast.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ais.metrics import (
    HORIZONS, HORIZON_MINUTES, SEED, error_table, reconstruct_position,
    reconstruct_position_from_displacement, displacement_target, r4,
    resolve_data_paths,
)
from ais.models_tabular import _select_horizon_rows, load_samples

SEQ_FEATURES: list[str] = [
    "speed_norm", "sin_course", "cos_course", "sin_heading", "cos_heading",
    "dlat_km_half", "dlon_km_half", "dt_norm", "lat_norm", "lon_norm",
]
CONTEXT_FEATURES: list[str] = [
    "dist_harbour_km", "eta_hours", "accel_kn", "accel_ratio",
]
CONTEXT_WINDOW = 10
DL_TUNE_TRAIN_CAP = 100_000
DL_TUNE_VAL_CAP = 60_000
DL_TRAIN_CAP = 300_000
DL_TEST_CAP = 150_000
DL_MAX_EPOCHS = 8
MLP_MAX_EPOCHS = 15
DL_PATIENCE = 2
DL_BATCH = 2048
DL_HIDDEN = 128
DL_LAYERS = 2
SEEDED = (42, 43, 44)

DL_SPECS: list[dict[str, Any]] = [
    {"model": "mlp", "variant": "ais_only", "feature_set": "A",
     "target_mode": "residual", "seeds": SEEDED},
    {"model": "mlp", "variant": "ais_only_direct", "feature_set": "A",
     "target_mode": "direct", "seeds": SEEDED},
    {"model": "mlp", "variant": "context", "feature_set": "E",
     "target_mode": "residual", "seeds": SEEDED},
    {"model": "mlp", "variant": "context_direct", "feature_set": "E",
     "target_mode": "direct", "seeds": SEEDED},
    {"model": "gru", "variant": "ais_only", "feature_set": "seq",
     "use_context": False, "target_mode": "residual", "seeds": SEEDED},
    {"model": "gru", "variant": "ais_only_direct", "feature_set": "seq",
     "use_context": False, "target_mode": "direct", "seeds": SEEDED},
    {"model": "gru", "variant": "context", "feature_set": "seq",
     "use_context": True, "target_mode": "residual", "seeds": SEEDED},
    {"model": "gru", "variant": "context_direct", "feature_set": "seq",
     "use_context": True, "target_mode": "direct", "seeds": SEEDED},
    {"model": "lstm", "variant": "context", "feature_set": "seq",
     "use_context": True, "target_mode": "residual", "seeds": (SEED,)},
    {"model": "tcn", "variant": "context", "feature_set": "seq",
     "use_context": True, "target_mode": "residual", "seeds": SEEDED},
]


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


# ------------------------------------------------------------------ sequence


class CleanSequence:
    """Precomputed per-message sequence features over the cleaned message table."""

    def __init__(self, clean_path: str | Path):
        self.path = Path(clean_path)
        if not self.path.exists():
            raise FileNotFoundError(f"clean messages table not found: {self.path}")
        df = pd.read_parquet(
            self.path,
            columns=["t", "vessel_id", "lat", "lon", "speed", "heading",
                     "course", "segment_id"])
        df = df.sort_values(["segment_id", "t"], kind="mergesort").reset_index(drop=True)
        self.n = len(df)
        t = df["t"].to_numpy(dtype=np.int64)
        lat = df["lat"].to_numpy(dtype=np.float64)
        lon = df["lon"].to_numpy(dtype=np.float64)
        speed = np.nan_to_num(df["speed"].to_numpy(dtype=np.float64), nan=0.0)
        course = np.nan_to_num(df["course"].to_numpy(dtype=np.float64), nan=0.0)
        heading = np.nan_to_num(df["heading"].to_numpy(dtype=np.float64), nan=0.0)
        seg = df["segment_id"].to_numpy()
        new_seg = np.empty(self.n, dtype=bool)
        new_seg[0] = True
        if self.n > 1:
            new_seg[1:] = seg[1:] != seg[:-1]

        dlat_deg = np.full(self.n, np.nan, dtype=np.float64)
        dlon_deg = np.full(self.n, np.nan, dtype=np.float64)
        dt_s = np.full(self.n, np.nan, dtype=np.float64)
        if self.n > 1:
            dlat_deg[1:] = lat[1:] - lat[:-1]
            dlon_deg[1:] = lon[1:] - lon[:-1]
            dt_s[1:] = (t[1:] - t[:-1]) / 1000.0
        dlat_deg[new_seg] = np.nan
        dlon_deg[new_seg] = np.nan
        dt_s[new_seg] = np.nan
        dt_s = np.clip(dt_s, 0.0, 300.0)

        dlat_km = dlat_deg * 111.32
        dlon_km = dlon_deg * 111.32 * np.cos(np.radians(lat))
        course_r = np.radians(course)
        heading_r = np.radians(heading)
        feats = np.column_stack([
            speed / 25.0,
            np.sin(course_r), np.cos(course_r),
            np.sin(heading_r), np.cos(heading_r),
            np.nan_to_num(dlat_km / 2.0), np.nan_to_num(dlon_km / 2.0),
            np.nan_to_num(dt_s / 300.0),
            lat / 90.0, lon / 180.0,
        ]).astype(np.float32)
        feats[~np.isfinite(feats)] = 0.0
        self.feats = feats

        starts = np.flatnonzero(new_seg)
        lengths = np.diff(np.append(starts, self.n))
        self.seg_start_for_pos = np.repeat(starts, lengths).astype(np.int64)

        keys = pd.DataFrame({
            "vessel_id": df["vessel_id"].to_numpy(),
            "t": t,
            "pos": np.arange(self.n, dtype=np.int64),
        })
        if keys.duplicated(["vessel_id", "t"]).any():
            print("[seq] warning: duplicate (vessel_id, t) in clean; keeping first")
            keys = keys.drop_duplicates(["vessel_id", "t"], keep="first")
        self.keys = keys
        print(f"[seq] clean messages: {self.path} rows={self.n} segments={len(starts)}")

    def windows(self, selected: pd.DataFrame,
                context: int = CONTEXT_WINDOW) -> np.ndarray:
        """Return (N, context, 10) float32 history windows for selected rows."""
        sel = selected[["vessel_id", "t"]].copy()
        sel["_rid"] = np.arange(len(sel), dtype=np.int64)
        merged = sel.merge(self.keys, on=["vessel_id", "t"], how="left", sort=False)
        merged = merged.sort_values("_rid", kind="mergesort")
        if merged["pos"].isna().any():
            missing = int(merged["pos"].isna().sum())
            raise RuntimeError(
                f"{missing} selected messages not found in clean (vessel_id, t)")
        pos = merged["pos"].to_numpy(dtype=np.int64)
        offs = np.arange(context - 1, -1, -1, dtype=np.int64)
        rows = pos[:, None] - offs[None, :]
        seg_starts = self.seg_start_for_pos[pos][:, None]
        valid = rows >= seg_starts
        rows = np.clip(rows, 0, self.n - 1)
        x = self.feats[rows]
        x[~valid] = 0.0
        return x


def build_ship_map(selected_frames: Sequence[pd.DataFrame]) -> dict[int, int]:
    """Map observed shiptype codes to 1..K; missing/unknown -> 0."""
    types: set[int] = set()
    for frame in selected_frames:
        vals = frame["shiptype"].dropna().astype(np.int64)
        vals = vals[vals >= 0]
        types.update(vals.unique().tolist())
    return {v: i + 1 for i, v in enumerate(sorted(types))}


def build_context(selected: pd.DataFrame, ship_map: Mapping[int, int],
                  stats: Mapping[str, np.ndarray] | None = None
                  ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Context numeric vector (standardized with train stats) and shiptype codes."""
    dist = selected["dist_nearest_harbour_km"].to_numpy(dtype=np.float64)
    speed = selected["speed"].to_numpy(dtype=np.float64)
    roll = selected["speed_roll5"].to_numpy(dtype=np.float64)
    speed = np.nan_to_num(speed, nan=0.0)
    roll = np.nan_to_num(roll, nan=0.0)
    ctx = np.column_stack([
        dist,
        dist / (speed + 0.5),
        speed - roll,
        speed / (roll + 0.5),
    ]).astype(np.float64)
    ctx = np.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0)
    if stats is None:
        mean = ctx.mean(axis=0)
        std = ctx.std(axis=0)
        std[std < 1e-6] = 1.0
        stats = {"mean": mean, "std": std}
    ctx_norm = ((ctx - stats["mean"]) / stats["std"]).astype(np.float32)
    ship_int = selected["shiptype"].fillna(-1).astype(np.int64)
    ship = ship_int.map(dict(ship_map)).fillna(0).astype(np.int64).to_numpy()
    return ctx_norm, ship, dict(stats)


# --------------------------------------------------------------- model build


def _build_model(kind: str, n_in: int, n_ctx: int = 0, n_ship: int = 1,
                 use_context: bool = False, hidden: int = DL_HIDDEN,
                 layers: int = DL_LAYERS, dropout: float = 0.1,
                 ship_dim: int = 8):
    """Construct one of mlp / gru / lstm / tcn with a shared head layout."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if kind == "mlp":
        class MLPNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.use_context = False
                self.net = nn.Sequential(
                    nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(dropout),
                    nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
                    nn.Linear(128, 2))

            def forward(self, x, c=None, s=None):
                return self.net(x)

        return MLPNet()

    head_in = hidden + ((n_ctx + ship_dim) if use_context else 0)
    head = nn.Sequential(
        nn.Linear(head_in, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, 2))

    if kind in ("gru", "lstm"):
        rnn_cls = nn.GRU if kind == "gru" else nn.LSTM

        class SeqRNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.use_context = use_context
                self.rnn = rnn_cls(
                    n_in, hidden, num_layers=layers, batch_first=True,
                    dropout=dropout if layers > 1 else 0.0)
                self.emb = nn.Embedding(max(n_ship, 1), ship_dim) if use_context else None
                self.head = head

            def forward(self, x, c=None, s=None):
                out, _ = self.rnn(x)
                z = out[:, -1]
                if self.use_context:
                    z = torch.cat([z, c, self.emb(s)], dim=1)
                return self.head(z)

        return SeqRNN()

    if kind == "tcn":
        class CausalTCN(nn.Module):
            def __init__(self):
                super().__init__()
                self.use_context = use_context
                self.conv1 = nn.Conv1d(n_in, hidden, kernel_size=3, dilation=1)
                self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, dilation=2)
                self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=3, dilation=4)
                self.drop = nn.Dropout(dropout)
                self.emb = nn.Embedding(max(n_ship, 1), ship_dim) if use_context else None
                self.head = head

            def forward(self, x, c=None, s=None):
                h = x.transpose(1, 2)  # (N, features, time)
                h = self.drop(F.relu(self.conv1(F.pad(h, (2, 0)))))
                h = self.drop(F.relu(self.conv2(F.pad(h, (4, 0)))))
                h = self.drop(F.relu(self.conv3(F.pad(h, (8, 0)))))
                z = h[:, :, -1]
                if self.use_context:
                    z = torch.cat([z, c, self.emb(s)], dim=1)
                return self.head(z)

        return CausalTCN()

    raise ValueError(f"unknown DL model kind: {kind}")


def _forward(model, use_context: bool, xb, cb, sb):
    return model(xb, cb, sb) if use_context else model(xb)


def _train_model(
    kind: str, use_context: bool,
    x_fit: np.ndarray, c_fit: np.ndarray | None, s_fit: np.ndarray | None,
    y_fit: np.ndarray,
    x_val: np.ndarray | None = None, c_val: np.ndarray | None = None,
    s_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
    epochs: int = DL_MAX_EPOCHS, patience: int = DL_PATIENCE,
    batch_size: int = DL_BATCH, seed: int = SEED, lr: float = 1e-3,
    weight_decay: float = 1e-4, hidden: int = DL_HIDDEN,
    layers: int = DL_LAYERS, verbose: bool = True,
) -> dict[str, Any]:
    """Train one torch model; early-stop on validation loss when ``x_val`` given."""
    import torch
    import torch.nn as nn

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_mean = y_fit.mean(axis=0).astype(np.float64)
    y_std = y_fit.std(axis=0).astype(np.float64)
    y_std[y_std < 1e-6] = 1.0
    y_fit_n = ((y_fit - y_mean) / y_std).astype(np.float32)

    x_t = torch.from_numpy(np.ascontiguousarray(x_fit))
    y_t = torch.from_numpy(np.ascontiguousarray(y_fit_n))
    c_t = (torch.from_numpy(np.ascontiguousarray(c_fit))
           if (use_context and c_fit is not None) else None)
    s_t = (torch.from_numpy(np.ascontiguousarray(s_fit))
           if (use_context and s_fit is not None) else None)

    has_val = x_val is not None and y_val is not None
    n_ship = 1
    if use_context:
        smax = 0
        if s_fit is not None and len(s_fit):
            smax = max(smax, int(s_fit.max()))
        if has_val and s_val is not None and len(s_val):
            smax = max(smax, int(s_val.max()))
        n_ship = smax + 1

    n_in = int(x_fit.shape[-1])
    n_ctx = int(c_fit.shape[1]) if c_t is not None else 0
    model = _build_model(
        kind, n_in=n_in, n_ctx=n_ctx, n_ship=n_ship, use_context=use_context,
        hidden=hidden, layers=layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(epochs), 1))
    loss_fn = nn.SmoothL1Loss(beta=1.0)  # Huber loss on normalized targets
    use_amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())

    if has_val:
        v_t = torch.from_numpy(np.ascontiguousarray(x_val)).to(device)
        y_vt = torch.from_numpy(
            np.ascontiguousarray(((y_val - y_mean) / y_std).astype(np.float32))
        ).to(device)
        c_vt = (torch.from_numpy(np.ascontiguousarray(c_val)).to(device)
                if (use_context and c_val is not None) else None)
        s_vt = (torch.from_numpy(np.ascontiguousarray(s_val)).to(device)
                if (use_context and s_val is not None) else None)
        n_val = len(x_val)
    else:
        v_t = y_vt = c_vt = s_vt = None
        n_val = 0

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    last_loss = float("nan")
    bad = 0
    epochs_ran = 0
    rng = np.random.default_rng(seed + 1)
    t0 = time.perf_counter()

    for epoch in range(int(epochs)):
        model.train()
        order = rng.permutation(len(x_fit))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            xb = x_t[idx].to(device, non_blocking=True)
            yb = y_t[idx].to(device, non_blocking=True)
            cb = c_t[idx].to(device, non_blocking=True) if c_t is not None else None
            sb = s_t[idx].to(device, non_blocking=True) if s_t is not None else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=use_amp):
                pred = _forward(model, use_context, xb, cb, sb)
                loss = loss_fn(pred.float(), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        epochs_ran = epoch + 1
        if has_val:
            model.eval()
            total, count = 0.0, 0
            with torch.no_grad():
                for s0 in range(0, n_val, 8192):
                    sl = slice(s0, s0 + 8192)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                        enabled=use_amp):
                        pred = _forward(model, use_context, v_t[sl],
                                        c_vt[sl] if c_vt is not None else None,
                                        s_vt[sl] if s_vt is not None else None)
                        loss = loss_fn(pred.float(), y_vt[sl])
                    total += float(loss.item()) * len(v_t[sl])
                    count += len(v_t[sl])
            vl = total / max(count, 1)
            last_loss = vl
            if vl < best_loss - 1e-5:
                best_loss = vl
                best_epoch = epochs_ran
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
            if verbose:
                print(f"[{kind}]   epoch {epochs_ran}/{epochs} "
                      f"val_loss={vl:.5f} best={best_loss:.5f} "
                      f"({time.perf_counter() - t0:.1f}s)")
            if bad >= patience:
                break
        else:
            if verbose and (epoch == 0 or epochs_ran == int(epochs)
                            or epochs_ran % 5 == 0):
                print(f"[{kind}]   epoch {epochs_ran}/{epochs} "
                      f"({time.perf_counter() - t0:.1f}s)")

    if best_state is not None:
        model.load_state_dict(best_state)
    elif has_val:
        best_epoch = epochs_ran
        best_loss = last_loss
    if best_epoch == 0:
        best_epoch = epochs_ran
    model.to(device)
    model.eval()
    return {
        "model": model,
        "use_context": use_context,
        "y_mean": y_mean,
        "y_std": y_std,
        "best_epoch": int(best_epoch),
        "epochs_ran": int(epochs_ran),
        "best_val_loss": float(best_loss),
        "seconds": float(time.perf_counter() - t0),
        "device": str(device),
        "used_amp_bf16": bool(use_amp),
        "kind": kind,
    }


def _predict_model(fit: Mapping[str, Any], x: np.ndarray,
                   c: np.ndarray | None = None, s: np.ndarray | None = None,
                   batch: int = 8192) -> np.ndarray:
    """Predict targets in original units with a trained model."""
    import torch

    model = fit["model"]
    use_context = bool(fit["use_context"])
    use_amp = bool(fit["used_amp_bf16"])
    device = next(model.parameters()).device
    x_t = torch.from_numpy(np.ascontiguousarray(x))
    c_t = torch.from_numpy(np.ascontiguousarray(c)) if (use_context and c is not None) else None
    s_t = torch.from_numpy(np.ascontiguousarray(s)) if (use_context and s is not None) else None
    out: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch):
            sl = slice(start, start + batch)
            xb = x_t[sl].to(device)
            cb = c_t[sl].to(device) if c_t is not None else None
            sb = s_t[sl].to(device) if s_t is not None else None
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=use_amp):
                pred = _forward(model, use_context, xb, cb, sb)
            out.append(pred.float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64) * fit["y_std"] + fit["y_mean"]


def _free_model(fit: Mapping[str, Any]) -> None:
    import torch
    try:
        del fit["model"]
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------ targets/scores


def _target_y(frame: pd.DataFrame, horizon: str, target_mode: str) -> np.ndarray:
    if target_mode == "residual":
        return np.column_stack([
            frame[f"res_{horizon}_north_km"].to_numpy(dtype=np.float64),
            frame[f"res_{horizon}_east_km"].to_numpy(dtype=np.float64),
        ])
    if target_mode == "direct":
        dy, dx = displacement_target(
            frame["lat"], frame["lon"],
            frame[f"{horizon}_lat"], frame[f"{horizon}_lon"])
        return np.column_stack([np.asarray(dy, dtype=np.float64),
                                np.asarray(dx, dtype=np.float64)])
    raise ValueError(f"unknown target_mode: {target_mode}")


def _reconstruct_positions(frame: pd.DataFrame, horizon: str,
                           pred_y: np.ndarray, target_mode: str
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Predicted lat/lon arrays for residual or direct target predictions."""
    if target_mode == "residual":
        return reconstruct_position(
            frame[f"dr_{horizon}_lat"], frame[f"dr_{horizon}_lon"],
            pred_y[:, 0], pred_y[:, 1], frame["lat"])
    return reconstruct_position_from_displacement(
        frame["lat"], frame["lon"], pred_y[:, 0], pred_y[:, 1])


def _score_predictions(frame: pd.DataFrame, horizon: str, pred_y: np.ndarray,
                       target_mode: str) -> dict[str, Any]:
    """Reconstruct predicted positions and return the shared error table."""
    pred_lat, pred_lon = _reconstruct_positions(frame, horizon, pred_y, target_mode)
    scored = pd.DataFrame({
        "speed": frame["speed"].to_numpy(),
        "fut_lat": frame[f"{horizon}_lat"].to_numpy(),
        "fut_lon": frame[f"{horizon}_lon"].to_numpy(),
        "pred_lat": np.asarray(pred_lat, dtype=np.float64),
        "pred_lon": np.asarray(pred_lon, dtype=np.float64),
    })
    return error_table(scored)


def _mlp_features(frame: pd.DataFrame, feature_cols: Sequence[str],
                  stats: Mapping[str, np.ndarray] | None = None
                  ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Standardized numeric feature matrix for the MLP (fit stats on train)."""
    x = frame[list(feature_cols)].to_numpy(dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if stats is None:
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std < 1e-6] = 1.0
        stats = {"mean": mean, "std": std}
    x_norm = ((x - stats["mean"]) / stats["std"]).astype(np.float32)
    return x_norm, dict(stats)


# ------------------------------------------------------------------- stage


def run_dl_stage(
    df: pd.DataFrame | None = None,
    horizons: Sequence[tuple[str, int]] = HORIZONS,
    specs: Sequence[Mapping[str, Any]] | None = None,
    tune_train_cap: int = DL_TUNE_TRAIN_CAP,
    tune_val_cap: int = DL_TUNE_VAL_CAP,
    cap_train: int = DL_TRAIN_CAP,
    cap_test: int = DL_TEST_CAP,
    max_epochs: int = DL_MAX_EPOCHS,
    mlp_max_epochs: int = MLP_MAX_EPOCHS,
    patience: int = DL_PATIENCE,
    seed: int = SEED,
    existing_rows: Iterable[dict[str, Any]] | None = None,
    existing_tuning: Mapping[str, Any] | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
    on_tuning: Callable[[dict[str, Any]], None] | None = None,
    clean_path: str | Path | None = None,
    root: str | Path | None = None,
    predictions_dir: str | Path | None = None,
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all DL specs with May->June tuning and May+June final retraining.

    Returns (rows, tuning). Rows are one per (model, variant, horizon, seed);
    ``tuning`` is keyed by f"{model}|{variant}|{horizon}" and holds the June
    validation metrics / frozen best epoch. Both are resumable.
    """
    from ais.metrics import get_feature_sets

    paths = resolve_data_paths(root)
    if df is None:
        df, _, _ = load_samples(root=root)
    if clean_path is None:
        clean_path = paths["clean"]
        print(f"[data] clean: {clean_path} ({paths['clean_source']})")
    pred_dir = (Path(predictions_dir) if predictions_dir is not None
                else paths["predictions_dir"])
    specs = list(DL_SPECS if specs is None else specs)
    feature_sets = get_feature_sets()
    rows = list(existing_rows or [])
    tuning = dict(existing_tuning or {})
    done = {(r["model"], r["variant"], r["horizon"], int(r.get("seed", seed)))
            for r in rows}

    def _needs_horizon(h: str) -> bool:
        for spec in specs:
            key = f"{spec['model']}|{spec['variant']}|{h}"
            if key not in tuning:
                return True
            for s in spec.get("seeds", (seed,)):
                if (spec["model"], spec["variant"], h, int(s)) not in done:
                    return True
        return False

    pending_horizons = [(h, m) for h, m in horizons if _needs_horizon(h)]
    if not pending_horizons:
        return rows, tuning

    # Only load the clean sequence table when a sequence model actually has work.
    seq_needed = any(
        spec["model"] != "mlp" and _needs_horizon(h)
        for h, _ in pending_horizons for spec in specs)
    seq = CleanSequence(clean_path) if seq_needed else None

    for name, minutes in pending_horizons:
        print(f"\n[dl] horizon {name} ({minutes} min)")
        tune_train = _pick_window(df, name, "may", tune_train_cap, seed)
        tune_val = _pick_window(df, name, "june", tune_val_cap, seed)
        train, test = _select_horizon_rows(df, name, cap_train, cap_test, seed)
        print(f"[dl] {name} rows: tune_train={len(tune_train)} "
              f"tune_val={len(tune_val)} train={len(train)} test={len(test)}")

        # Which specs still need work for this horizon?
        pending_specs = []
        for spec in specs:
            key = f"{spec['model']}|{spec['variant']}|{name}"
            need_tune = key not in tuning
            need_rows = [s for s in spec.get("seeds", (seed,))
                         if (spec["model"], spec["variant"], name, int(s)) not in done]
            if need_tune or need_rows:
                pending_specs.append((spec, key, need_tune, need_rows))
        if not pending_specs:
            continue

        # Build shared inputs once per horizon.
        seq_data = None
        if any(spec["model"] != "mlp" for spec, _, _, _ in pending_specs):
            t_build = time.perf_counter()
            ship_map = build_ship_map([tune_train, tune_val, train, test])
            x_tune_tr = seq.windows(tune_train)
            x_tune_va = seq.windows(tune_val)
            x_train = seq.windows(train)
            x_test = seq.windows(test)
            c_tune_tr, s_tune_tr, stats_tune = build_context(tune_train, ship_map, None)
            c_tune_va, s_tune_va, _ = build_context(tune_val, ship_map, stats_tune)
            c_train, s_train, stats_final = build_context(train, ship_map, None)
            c_test, s_test, _ = build_context(test, ship_map, stats_final)
            seq_data = {
                "x_tune_tr": x_tune_tr, "x_tune_va": x_tune_va,
                "x_train": x_train, "x_test": x_test,
                "c_tune_tr": c_tune_tr, "s_tune_tr": s_tune_tr,
                "c_tune_va": c_tune_va, "s_tune_va": s_tune_va,
                "c_train": c_train, "s_train": s_train,
                "c_test": c_test, "s_test": s_test,
            }
            print(f"[dl] {name} sequence windows built in "
                  f"{time.perf_counter() - t_build:.1f}s")

        mlp_data: dict[str, dict[str, Any]] = {}
        for fs_name in sorted({spec["feature_set"] for spec, _, _, _
                               in pending_specs if spec["model"] == "mlp"}):
            fcols = feature_sets[fs_name]
            m_tune_tr, m_stats_tune = _mlp_features(tune_train, fcols, None)
            m_tune_va, _ = _mlp_features(tune_val, fcols, m_stats_tune)
            m_train, m_stats_final = _mlp_features(train, fcols, None)
            m_test, _ = _mlp_features(test, fcols, m_stats_final)
            mlp_data[fs_name] = {
                "x_tune_tr": m_tune_tr, "x_tune_va": m_tune_va,
                "x_train": m_train, "x_test": m_test,
            }
            print(f"[dl] {name} MLP set {fs_name} matrices ready ({len(fcols)} features)")

        y_cache: dict[tuple[str, str], np.ndarray] = {}

        def _y(frame_tag: str, frame: pd.DataFrame, mode: str) -> np.ndarray:
            ck = (frame_tag, mode)
            if ck not in y_cache:
                y = _target_y(frame, name, mode)
                if not np.isfinite(y).all():
                    raise RuntimeError(f"{name}/{frame_tag}: non-finite targets")
                y_cache[ck] = y
            return y_cache[ck]

        for spec, key, need_tune, need_rows in pending_specs:
            kind = spec["model"]
            variant = spec["variant"]
            target_mode = spec["target_mode"]
            use_context = bool(spec.get("use_context", False)) and kind != "mlp"
            fs_name = spec["feature_set"]
            if kind == "mlp":
                data = mlp_data[fs_name]
                get_xy = lambda tag, frame: (
                    data[f"x_{tag}"], None, None, _y(tag, frame, target_mode))
            else:
                data = seq_data
                def get_xy(tag, frame):
                    x = data[f"x_{tag}"]
                    c = data[f"c_{tag}"] if use_context else None
                    s = data[f"s_{tag}"] if use_context else None
                    return x, c, s, _y(tag, frame, target_mode)

            if need_tune:
                xf, cf, sf, yf = get_xy("tune_tr", tune_train)
                xv, cv, sv, yv = get_xy("tune_va", tune_val)
                print(f"[dl] {name} tune {kind}/{variant}: fit={len(xf)} val={len(xv)}")
                fit = _train_model(
                    kind, use_context, xf, cf, sf, yf, xv, cv, sv, yv,
                    epochs=(mlp_max_epochs if kind == "mlp" else max_epochs),
                    patience=patience, batch_size=DL_BATCH, seed=seed,
                    verbose=verbose)
                # June validation MAE using the early-stopped model.
                xv_p, cv_p, sv_p, _ = get_xy("tune_va", tune_val)
                pred_val = _predict_model(fit, xv_p, cv_p, sv_p)
                vm = _score_predictions(tune_val, name, pred_val, target_mode)
                entry = {
                    "model": kind, "variant": variant,
                    "target_mode": target_mode, "feature_set": fs_name,
                    "horizon": name, "horizon_min": minutes,
                    "tune_train_rows": int(len(tune_train)),
                    "tune_val_rows": int(len(tune_val)),
                    "best_epoch": int(fit["best_epoch"]),
                    "tune_epochs_ran": int(fit["epochs_ran"]),
                    "val_loss": round(float(fit["best_val_loss"]), 6),
                    "validation_mae": r4(vm["mae"]),
                    "validation_rmse": r4(vm["rmse"]),
                    "validation_moving_mae": r4(vm["moving_mae"]),
                    "validation_berthed_mae": r4(vm["berthed_mae"]),
                    "tune_seconds": round(float(fit["seconds"]), 1),
                    "seed": int(seed),
                    "device": fit["device"],
                    "amp_bf16": bool(fit["used_amp_bf16"]),
                }
                _free_model(fit)
                tuning[key] = entry
                if on_tuning is not None:
                    on_tuning(tuning)
                print(f"[dl] {name} tune {kind}/{variant}: June MAE "
                      f"{vm['mae']:.4f} best_epoch={entry['best_epoch']} "
                      f"({entry['tune_seconds']}s)")
            else:
                entry = tuning[key]

            best_epoch = max(1, int(entry["best_epoch"]))
            for s_seed in need_rows:
                xf, cf, sf, yf = get_xy("train", train)
                xt, ct, st, _ = get_xy("test", test)
                print(f"[dl] {name} final {kind}/{variant} seed={s_seed} "
                      f"epochs={best_epoch} train={len(xf)} test={len(xt)}")
                fit = _train_model(
                    kind, use_context, xf, cf, sf, yf,
                    epochs=best_epoch, patience=0, batch_size=DL_BATCH,
                    seed=int(s_seed), verbose=verbose)
                pred_test = _predict_model(fit, xt, ct, st)
                m = _score_predictions(test, name, pred_test, target_mode)
                if int(s_seed) == int(seed):
                    # Seed-42 July predictions for paired DL-vs-tabular bootstrap.
                    p_lat, p_lon = _reconstruct_positions(
                        test, name, pred_test, target_mode)
                    f_lat = test[f"{name}_lat"].to_numpy(dtype=np.float64)
                    f_lon = test[f"{name}_lon"].to_numpy(dtype=np.float64)
                    from ais.metrics import haversine_km as _hav
                    out = pd.DataFrame({
                        "t": test["t"].to_numpy(),
                        "vessel_id": test["vessel_id"].astype("category"),
                        "speed": test["speed"].to_numpy(dtype=np.float32),
                        "fut_lat": f_lat, "fut_lon": f_lon,
                        "pred_lat": np.asarray(p_lat, dtype=np.float64),
                        "pred_lon": np.asarray(p_lon, dtype=np.float64),
                        "err_km": _hav(p_lat, p_lon, f_lat, f_lon).astype(np.float64),
                    })
                    pred_dir.mkdir(parents=True, exist_ok=True)
                    pp = pred_dir / f"dl_{kind}_{variant}_{name}_s{int(s_seed)}.parquet"
                    tmp_pp = pp.with_suffix(".parquet.tmp")
                    out.to_parquet(tmp_pp, index=False)
                    tmp_pp.replace(pp)
                row = {
                    "model": kind,
                    "variant": variant,
                    "target_mode": target_mode,
                    "feature_set": fs_name,
                    "horizon": name,
                    "horizon_min": minutes,
                    "mae": r4(m["mae"]),
                    "rmse": r4(m["rmse"]),
                    "moving_mae": r4(m["moving_mae"]),
                    "berthed_mae": r4(m["berthed_mae"]),
                    "p95": r4(m["p95"]),
                    "n": int(m["n"]),
                    "moving_n": int(m["moving_n"]),
                    "berthed_n": int(m["berthed_n"]),
                    "train_rows": int(len(train)),
                    "test_rows": int(len(test)),
                    "tuning_train_rows": int(entry["tune_train_rows"]),
                    "validation_rows": int(entry["tune_val_rows"]),
                    "validation_mae": r4(entry["validation_mae"]),
                    "validation_moving_mae": r4(entry["validation_moving_mae"]),
                    "validation_loss": entry["val_loss"],
                    "epochs": int(best_epoch),
                    "tune_epochs_ran": int(entry["tune_epochs_ran"]),
                    "seconds": round(float(fit["seconds"]), 1),
                    "tune_seconds": entry["tune_seconds"],
                    "seed": int(s_seed),
                    "tune_seed": int(seed),
                    "window": CONTEXT_WINDOW if kind != "mlp" else None,
                    "sequence_features": list(SEQ_FEATURES) if kind != "mlp" else [],
                    "context_features": (list(CONTEXT_FEATURES)
                                         if use_context else []),
                    "device": fit["device"],
                    "amp_bf16": bool(fit["used_amp_bf16"]),
                    "batch_size": int(DL_BATCH),
                    "hidden": int(DL_HIDDEN),
                    "layers": int(DL_LAYERS),
                }
                _free_model(fit)
                rows.append(row)
                if on_row is not None:
                    on_row(row)
                print(f"[dl] {name} {kind}/{variant} seed={s_seed}: "
                      f"July mae {m['mae']:.4f} moving {m['moving_mae']:.4f} "
                      f"berthed {m['berthed_mae']:.4f} ({row['seconds']}s)")

        # release per-horizon arrays
        del seq_data, mlp_data, y_cache
    return rows, tuning


def _pick_window(df: pd.DataFrame, horizon: str, which: str,
                 cap: int | None, seed: int) -> pd.DataFrame:
    """Deterministic capped May or June window for tuning (targets present)."""
    from ais.metrics import cap_rows
    month = 5 if which == "may" else 6
    sub = df[(df["month"] == month) & df[f"{horizon}_lat"].notna()]
    return cap_rows(sub, cap, seed)


# ===========================================================================
# v2: Pure fp32 Slaughter-style FusionGRU / MLPControl + fp64 Haversine Loss
# ===========================================================================

EARTH_RADIUS_KM = 6371.0088
KM_PER_DEG_V2 = 111.32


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
    """Split a v2 feature set into dynamic sequence vs static/context branches.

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
    """Build v2 FusionGRU (Slaughter et al. §2.3) or single-step MLPControl."""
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

    raise ValueError(f"unknown v2 DL kind: {kind!r}")


class ResampledWindowStore:
    """Fast exact 10-step uniform window extractor over v2 resampled Parquet."""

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
    base = root / "data" / "work_v2" / "resampled"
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
    """Train & evaluate v2 FusionGRU / MLPControl in pure fp32 + fp64 Haversine loss."""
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
    tr_full = _load_resampled_months(root_path, prof["train"], load_cols)
    va_full = _load_resampled_months(root_path, prof["val"], load_cols)
    te_full = _load_resampled_months(root_path, prof["test"], load_cols)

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
    print(f"[dl_v2] {horizon} loaded in {time.perf_counter()-t_load:.1f}s | "
          f"train={len(tr_sel):,} val={len(va_sel):,} test={len(te_sel):,} device={device} (fp32/fp64 loss)")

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
            print(f"[dl_v2] {horizon} {kind:>3} {set_name:<6} s{run_seed}: "
                  f"underway={te_m['moving_mae']:.4f} all={te_m['mae']:.4f} "
                  f"berthed={te_m['berthed_mae']:.4f} (ep={best_epoch}, {elapsed:.1f}s)")
        del model, optimizer, scheduler, x_tr_t, c_tr_t, s_tr_t, h_tr_t, x_va_t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows
