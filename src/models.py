"""Modality-specific clinical predictors and ONNX edge deployment wrappers (NeurIPS 2027).

1. CausalICUGRU: longitudinal vital/lab hazard model for Challenge 2012 (48h) and Sepsis 2019 (2 - 12h).
2. eICU Multi-Center HistGradientBoosting + zero-retraining APACHE-IVa logistic wrapper.
3. PTB-XL 12-Lead ResNet1DECG in PyTorch CUDA + ONNX Runtime CPU edge export and latency telemetry.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data_pipeline import _stratified_split_indices


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _carve_train_val_indices(y: np.ndarray, val_frac: float = 0.15, seed: int = 2027) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified 85%/15% partition strictly inside D_train so D_cal remains 100% untouched."""
    fit_idx, val_idx = _stratified_split_indices(y, (1.0 - float(val_frac), float(val_frac)), seed=seed)
    return fit_idx, val_idx


class CausalICUGRU(nn.Module):
    """Causal sequential clinical hazard model over multi-scale vital/lab trajectories."""

    def __init__(self, in_dim: int | None = None, n_meas: int = 34, hidden_dim: int = 128) -> None:
        super().__init__()
        dim = int(in_dim) if in_dim is not None else int(n_meas * 3 + 1)
        self.in_proj = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.in_res = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.20)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.in_proj(x)
        h = h0 + 0.5 * self.in_res(h0)
        out, _ = self.gru(h)
        return self.head(self.out_norm(out))


def _assemble_icu_tensor(split: dict) -> torch.Tensor:
    if "x_seq_gru" in split:
        return torch.from_numpy(np.asarray(split["x_seq_gru"], dtype=np.float32))
    x_val = split["x_val"]
    x_age = split["x_age"] / 48.0
    mask = split["meas_mask"]
    n, t_len, _ = x_val.shape
    pat_age = np.broadcast_to((split["pat_age"] / 100.0)[:, None, None], (n, t_len, 1))
    feats = np.concatenate([x_val, mask, x_age, pat_age], axis=-1).astype(np.float32)
    return torch.from_numpy(feats)


def _calibrated_nll_val(logits_2d: np.ndarray, y_tier: np.ndarray) -> float:
    """Temperature-calibrated NLL strictly on held-out D_val for ensemble weight selection."""
    y_idx = np.asarray(y_tier, dtype=np.int64) - 1
    best_nll = float("inf")
    for t in np.linspace(0.4, 3.0, 27):
        sc = logits_2d / float(t)
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        ex = np.exp(sc)
        p = ex / np.sum(ex, axis=-1, keepdims=True)
        nll = float(-np.mean(np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-9, 1.0))))
        if nll < best_nll:
            best_nll = nll
    return best_nll


def train_and_predict_icu_gru(
    splits: Dict[str, dict],
    epochs: int = 22,
    batch_size: int = 128,
    seed: int = 2027,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Train causal multi-scale GRU + per-landmark HGB ensemble on 85% D_train, blended on 15% D_val."""
    torch.manual_seed(seed)
    device = _get_device()
    x_tr_all = _assemble_icu_tensor(splits["train"])
    y_tr_all = splits["train"]["y_tier"]
    fit_idx, val_idx = _carve_train_val_indices(y_tr_all, val_frac=0.15, seed=seed)

    x_tr = x_tr_all[fit_idx]
    y_tr = torch.from_numpy(y_tr_all[fit_idx] - 1).long()
    y_fit_np = (y_tr_all[fit_idx] - 1).astype(np.int64)
    y_val = y_tr_all[val_idx].astype(np.int64)

    counts = np.bincount(y_fit_np, minlength=5).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    w = (w / np.mean(w)).astype(np.float32)
    log_w = np.log(np.clip(w.astype(np.float64), 1e-8, None))[None, None, :]
    class_weights = torch.tensor(w, device=device)

    model = CausalICUGRU(in_dim=int(x_tr_all.shape[-1]), hidden_dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            t_len = logits.shape[1]
            yb_seq = yb[:, None].expand(-1, t_len)
            loss = F.cross_entropy(logits.reshape(-1, 5), yb_seq.reshape(-1), weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        scheduler.step()

    model.eval()
    lg_gru: Dict[str, np.ndarray] = {}
    with torch.inference_mode():
        val_preds = []
        x_val = x_tr_all[val_idx]
        for start in range(0, len(x_val), 256):
            val_preds.append(model(x_val[start : start + 256].to(device)).cpu().numpy())
        lg_gru["val"] = np.concatenate(val_preds, axis=0).astype(np.float64) - log_w
        for k in ("cal", "test_id", "test_ood"):
            xk = _assemble_icu_tensor(splits[k])
            preds = []
            for start in range(0, len(xk), 256):
                preds.append(model(xk[start : start + 256].to(device)).cpu().numpy())
            lg_gru[k] = np.concatenate(preds, axis=0).astype(np.float64) - log_w

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if "x_tab_seq" not in splits["train"]:
        return lg_gru, y_val

    # Strictly causal per-landmark HistGradientBoosting on 85% D_fit
    x_tab_tr = splits["train"]["x_tab_seq"]
    t_len = x_tab_tr.shape[1]
    sample_w = w[y_fit_np].astype(np.float64)
    lg_hgb: Dict[str, np.ndarray] = {
        "val": np.zeros((len(val_idx), t_len, 5), dtype=np.float64),
        **{k: np.zeros((len(splits[k]["y_tier"]), t_len, 5), dtype=np.float64) for k in ("cal", "test_id", "test_ood")},
    }
    for t in range(t_len):
        x_fit_t = x_tab_tr[fit_idx, t, :]
        # Drop columns with < 2 distinct finite values on D_fit (e.g., all-NaN rare labs or t=0 delta)
        valid_cols = np.array(
            [
                j
                for j in range(x_fit_t.shape[1])
                if np.unique(x_fit_t[np.isfinite(x_fit_t[:, j]), j]).size >= 2
            ],
            dtype=np.int64,
        )
        hgb = HistGradientBoostingClassifier(
            max_iter=220,
            max_depth=5,
            learning_rate=0.05,
            min_samples_leaf=25,
            l2_regularization=1.5,
            max_features=0.7,
            early_stopping=False,
            random_state=seed + 17 * t,
        )
        hgb.fit(x_fit_t[:, valid_cols], y_fit_np, sample_weight=sample_w)
        p_v = np.clip(hgb.predict_proba(x_tab_tr[val_idx, t, :][:, valid_cols]), 1e-6, 1.0)
        lg_hgb["val"][:, t, :] = np.log(p_v).astype(np.float64) - log_w[0, 0, :]
        for k in ("cal", "test_id", "test_ood"):
            pk = np.clip(hgb.predict_proba(splits[k]["x_tab_seq"][:, t, :][:, valid_cols]), 1e-6, 1.0)
            lg_hgb[k][:, t, :] = np.log(pk).astype(np.float64) - log_w[0, 0, :]

    # Select convex ensemble blend strictly on held-out 15% D_val (0 access to D_cal)
    best_w = 0.5
    best_nll = float("inf")
    for w_hgb in np.linspace(0.0, 1.0, 21):
        cand_v = (1.0 - float(w_hgb)) * lg_gru["val"][:, -1, :] + float(w_hgb) * lg_hgb["val"][:, -1, :]
        nll = _calibrated_nll_val(cand_v, y_val)
        if nll < best_nll:
            best_nll = nll
            best_w = float(w_hgb)

    logits_out = {
        k: (1.0 - best_w) * lg_gru[k] + best_w * lg_hgb[k]
        for k in ("val", "cal", "test_id", "test_ood")
    }
    return logits_out, y_val


def train_and_predict_eicu(
    eicu_splits: Dict[str, dict],
    max_iter: int = 250,
    max_depth: int = 4,
    learning_rate: float = 0.06,
    seed: int = 2027,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, dict]]:
    """Train missingness-native HistGradientBoosting on eICU 6h + Frozen APACHE-IVa 24h linear readout."""
    tr = eicu_splits["train"]
    fit_idx, val_idx = _carve_train_val_indices(tr["y_tier"], val_frac=0.15, seed=seed)
    y_fit = tr["y_tier"][fit_idx]
    y_val = tr["y_tier"][val_idx].astype(np.int64)

    counts = np.bincount(y_fit - 1, minlength=5).astype(np.float64)
    cls_w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    cls_w /= np.mean(cls_w)
    log_w = np.log(np.clip(cls_w, 1e-8, None))[None, :]
    sample_w = cls_w[y_fit - 1]

    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=seed,
    )
    clf.fit(tr["x_raw"][fit_idx], y_fit - 1, sample_weight=sample_w)

    hgb_logits: Dict[str, np.ndarray] = {}
    val_p = np.clip(clf.predict_proba(tr["x_raw"][val_idx]), 1e-6, 1.0)
    hgb_logits["val"] = np.log(val_p).astype(np.float64) - log_w
    for k in ("cal", "test_id", "test_ood"):
        probs = np.clip(clf.predict_proba(eicu_splits[k]["x_raw"]), 1e-6, 1.0)
        hgb_logits[k] = np.log(probs).astype(np.float64) - log_w

    # Frozen APACHE-IVa 3-feature linear readout on strictly active >24h stays
    tr_ap_m = tr["apache_valid"]
    ap_x_all = tr["apache_feats"][tr_ap_m]
    ap_y_all = tr["y_tier_24h"][tr_ap_m]
    ap_fit, ap_val = _carve_train_val_indices(ap_y_all, val_frac=0.15, seed=seed)

    scaler = StandardScaler()
    x_ap_fit = scaler.fit_transform(ap_x_all[ap_fit])
    y_ap_fit = ap_y_all[ap_fit] - 1
    ap_counts = np.bincount(y_ap_fit, minlength=5).astype(np.float64)
    ap_bal_w = len(y_ap_fit) / (5.0 * np.maximum(ap_counts, 1.0))
    ap_log_w = np.log(np.clip(ap_bal_w, 1e-8, None))[None, :]

    ap_clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")
    ap_clf.fit(x_ap_fit, y_ap_fit)

    apache_out: Dict[str, dict] = {
        "val": {
            "logits": np.log(np.clip(ap_clf.predict_proba(scaler.transform(ap_x_all[ap_val])), 1e-6, 1.0)).astype(np.float64) - ap_log_w,
            "y_tier": ap_y_all[ap_val].astype(np.int64),
            "raw_mort": tr["apache_mort_prob"][tr_ap_m][ap_val].astype(np.float64),
        }
    }
    for k in ("cal", "test_id", "test_ood"):
        mk = eicu_splits[k]["apache_valid"]
        xk = scaler.transform(eicu_splits[k]["apache_feats"][mk])
        pk = np.clip(ap_clf.predict_proba(xk), 1e-6, 1.0)
        apache_out[k] = {
            "logits": np.log(pk).astype(np.float64) - ap_log_w,
            "y_tier": eicu_splits[k]["y_tier_24h"][mk].astype(np.int64),
            "raw_mort": eicu_splits[k]["apache_mort_prob"][mk].astype(np.float64),
        }
    return hgb_logits, y_val, apache_out


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, ksize: int = 7) -> None:
        super().__init__()
        pad = ksize // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=ksize, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=ksize, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.proj = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.proj(x))


class ResNet1DECG(nn.Module):
    """Compact 12-lead 100Hz ResNet-1D (~290K params) for sub-3ms clinical waveform triage."""

    def __init__(self, in_leads: int = 12, num_tiers: int = 5) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, 32, kernel_size=11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )
        self.b1 = ResBlock1D(32, 32, stride=1, ksize=7)
        self.b2 = ResBlock1D(32, 64, stride=2, ksize=7)
        self.b3 = ResBlock1D(64, 128, stride=2, ksize=5)
        self.b4 = ResBlock1D(128, 128, stride=2, ksize=5)
        self.head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, num_tiers),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b4(self.b3(self.b2(self.b1(self.stem(x)))))
        p_avg = torch.mean(h, dim=-1)
        p_max = torch.amax(h, dim=-1)
        return self.head(torch.cat([p_avg, p_max], dim=-1))


def train_and_benchmark_ptbxl(
    ptb_splits: Dict[str, dict],
    epochs: int = 24,
    batch_size: int = 64,
    seed: int = 2027,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, dict]:
    """Train 1D ResNet-ECG on 85% of D_train, export ONNX, and profile CUDA vs ONNX latency."""
    torch.manual_seed(seed)
    device = _get_device()

    tr_raw = ptb_splits["train"]["x_ecg"]
    y_tr_all = ptb_splits["train"]["y_tier"]
    fit_idx, val_idx = _carve_train_val_indices(y_tr_all, val_frac=0.15, seed=seed)

    lead_std = np.maximum(np.std(tr_raw[fit_idx], axis=(0, 2), keepdims=True), 1e-4).astype(np.float32)

    def _norm(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy((arr / lead_std).astype(np.float32))

    x_tr = _norm(tr_raw[fit_idx])
    y_tr = torch.from_numpy(y_tr_all[fit_idx] - 1).long()
    y_val = y_tr_all[val_idx].astype(np.int64)

    counts = np.bincount(y_tr.numpy(), minlength=5).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    w = (w / np.mean(w)).astype(np.float32)
    log_w = np.log(np.clip(w.astype(np.float64), 1e-8, None))[None, :]

    model = ResNet1DECG().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb, weight=torch.tensor(w, device=device))
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    logits_out: Dict[str, np.ndarray] = {}
    with torch.inference_mode():
        x_val = _norm(tr_raw[val_idx])
        val_preds = []
        for start in range(0, len(x_val), 128):
            val_preds.append(model(x_val[start : start + 128].to(device)).cpu().numpy())
        logits_out["val"] = np.concatenate(val_preds, axis=0).astype(np.float64) - log_w
        for k in ("cal", "test_id", "test_ood"):
            xk = _norm(ptb_splits[k]["x_ecg"])
            preds = []
            for start in range(0, len(xk), 128):
                preds.append(model(xk[start : start + 128].to(device)).cpu().numpy())
            logits_out[k] = np.concatenate(preds, axis=0).astype(np.float64) - log_w

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = PROCESSED_DIR / "ptbxl_resnet1d.onnx"
    cpu_model = model.cpu().eval()
    dummy = torch.randn(1, 12, 1000, dtype=torch.float32)
    torch.onnx.export(
        cpu_model,
        dummy,
        str(onnx_path),
        input_names=["ecg"],
        output_names=["logits"],
        opset_version=18,
    )

    cuda_latencies_ms: List[float] = []
    if device.type == "cuda":
        cuda_model = cpu_model.to(device).eval()
        sample_gpu = dummy.to(device)
        with torch.inference_mode():
            for _ in range(50):
                _ = cuda_model(sample_gpu)
            torch.cuda.synchronize()
            for _ in range(500):
                t0 = time.perf_counter()
                _ = cuda_model(sample_gpu)
                torch.cuda.synchronize()
                cuda_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        del cuda_model, sample_gpu
        torch.cuda.empty_cache()

    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    ort_sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    dummy_np = dummy.numpy()
    for _ in range(40):
        _ = ort_sess.run(None, {"ecg": dummy_np})
    onnx_latencies_ms: List[float] = []
    for _ in range(500):
        t0 = time.perf_counter()
        _ = ort_sess.run(None, {"ecg": dummy_np})
        onnx_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    telemetry = {
        "n_params": int(sum(p.numel() for p in cpu_model.parameters())),
        "cuda_p50_ms": float(np.percentile(cuda_latencies_ms, 50)) if cuda_latencies_ms else None,
        "cuda_p95_ms": float(np.percentile(cuda_latencies_ms, 95)) if cuda_latencies_ms else None,
        "onnx_cpu_p50_ms": float(np.percentile(onnx_latencies_ms, 50)),
        "onnx_cpu_p95_ms": float(np.percentile(onnx_latencies_ms, 95)),
    }
    return logits_out, y_val, telemetry
