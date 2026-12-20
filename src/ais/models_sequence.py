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
