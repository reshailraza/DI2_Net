"""
data_utils.py

Clean, read-only data loading, preprocessing, splitting, and metric helpers
for the PEL & LF Optical Property Decoupling Pipeline.

Matches C:\\Users\\123\\Desktop\\CAFNet-main\\helper1516_d2.py and
C:\\Users\\123\\Desktop\\CAFNet_D2_Task\\train_pel_lf_d2.py exactly,
without modifying any external source files or importing fragile globals.
"""
import os
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CIRCULAR_DIR = os.path.join(REPO_ROOT, "data", "circular")
DEFAULT_SAMPLES_PATH = os.path.join(DEFAULT_CIRCULAR_DIR, "samples1516.mat")
DEFAULT_PARAMS_PATH = os.path.join(DEFAULT_CIRCULAR_DIR, "param_samples1516.mat")
DEFAULT_EXP_PATH = os.path.join(DEFAULT_CIRCULAR_DIR, "exp_data_rev_16.mat")
DEFAULT_MASK_PATH = os.path.join(DEFAULT_CIRCULAR_DIR, "mask.mat")

EXP16_ROW_TO_INDEX = {
    1: 34, 2: 24, 3: 19, 4: 0, 5: 1, 6: 2, 7: 3, 8: 4,
    9: 5, 10: 6, 11: 31, 12: 33, 13: 21, 14: 22, 15: 23, 16: 25,
}


def load_mask(mask_path=DEFAULT_MASK_PATH, dtype=np.bool_):
    """Load the (64, 64) circular domain mask read-only from mask.mat."""
    m = loadmat(mask_path)["mask"]
    return m.astype(dtype)


def unwrap_sample(phs, ns=16):
    """Unwrap phase along each source's (ns - 1) detector measurements."""
    phs = np.array(phs, copy=True)
    step = ns - 1
    for i in range(ns):
        phs[i * step:(i + 1) * step] = np.unwrap(phs[i * step:(i + 1) * step], axis=0)
    return phs


def preprocess_phi_meas(phi_meas_raw, ns=16, match_float16_intermediate=True):
    """Convert raw complex PHI_meas (N, ns*(ns-1)) to channels-first (N, 2, ns, ns-1).

    Channel 0: Re(log(PHI_meas))  (log-amplitude)
    Channel 1: unwrap(Im(log(PHI_meas))) per source  (unwrapped phase)
    """
    n_samples = len(phi_meas_raw)
    max_data_len = ns * (ns - 1)
    log_amp = np.zeros((n_samples, max_data_len), dtype=np.float64)
    phase = np.zeros((n_samples, max_data_len), dtype=np.float64)

    for i, y in enumerate(phi_meas_raw):
        a = np.asarray(y, dtype=np.complex128).ravel()
        if len(a) > max_data_len:
            a = a[:max_data_len]
        elif len(a) < max_data_len:
            a = np.concatenate([a, np.ones(max_data_len - len(a), dtype=np.complex128)])
        log_a = np.log(a)
        log_amp[i] = np.real(log_a)
        phase[i] = unwrap_sample(np.imag(log_a), ns=ns)

    stacked = np.concatenate([log_amp, phase], axis=-1)
    if match_float16_intermediate:
        stacked = stacked.astype(np.float16)
    stacked = stacked.astype(np.float32)
    return stacked.reshape(-1, 2, ns, ns - 1)


def load_d2_dataset(
    samples_path=DEFAULT_SAMPLES_PATH,
    params_path=DEFAULT_PARAMS_PATH,
    mask_path=DEFAULT_MASK_PATH,
    n_samples=None,
    match_float16_intermediate=True,
):
    """Load D2 simulated dataset (samples1516.mat / param_samples1516.mat) read-only.

    If n_samples is provided, only the first n_samples are preprocessed (fast smoke checks);
    for full reproducible splits always leave n_samples=None.
    """
    samples = loadmat(samples_path, squeeze_me=True)
    phi_raw = samples["PHI_meas"]
    grid_mua = samples["Grid_MUA"]
    grid_musp = samples["Grid_MUSP"]
    ns_used = np.asarray(samples["ns_used"]).astype(np.int64)

    if n_samples is not None:
        phi_raw = phi_raw[:n_samples]
        grid_mua = grid_mua[:n_samples]
        grid_musp = grid_musp[:n_samples]
        ns_used = ns_used[:n_samples]

    ns = int(np.max(ns_used))
    x = preprocess_phi_meas(phi_raw, ns=ns, match_float16_intermediate=match_float16_intermediate)

    mua = np.stack([np.asarray(a, dtype=np.float64) for a in grid_mua], axis=0)
    musp = np.stack([np.asarray(a, dtype=np.float64) for a in grid_musp], axis=0)
    if match_float16_intermediate:
        mua = mua.astype(np.float16)
        musp = musp.astype(np.float16)
    y = np.stack([mua, musp], axis=1).astype(np.float32)

    mask = load_mask(mask_path, dtype=np.bool_)
    meta = {"ns": ns, "n_samples": int(x.shape[0])}
    if params_path is not None and os.path.exists(params_path):
        params = loadmat(params_path, squeeze_me=True)
        meta["param_keys"] = sorted([k for k in params.keys() if not k.startswith("__")])
    return x, y, mask, meta


def split_d2_indices(
    n_total=10000,
    total_samples=10000,
    train_frac=0.85,
    val_frac=0.10,
    test_frac=0.05,
    seed=19,
    rs_test=1,
    rs_val=2,
):
    """Exact manuscript/CAFNet D2 split: seed=19 subset, rs=1 trainval/test, rs=2 train/val."""
    n_subset = min(total_samples, n_total)
    rng = np.random.RandomState(seed)
    subset_idx = rng.choice(n_total, size=n_subset, replace=False)

    idx_all = np.arange(n_subset)
    idx_trainval, idx_test = train_test_split(idx_all, test_size=test_frac, random_state=rs_test)
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=val_frac / (train_frac + val_frac),
        random_state=rs_val,
    )
    return {
        "subset_idx": subset_idx,
        "train_idx": idx_train,
        "val_idx": idx_val,
        "test_idx": idx_test,
        "global_train_idx": subset_idx[idx_train],
        "global_val_idx": subset_idx[idx_val],
        "global_test_idx": subset_idx[idx_test],
    }


def load_d2_splits(
    samples_path=DEFAULT_SAMPLES_PATH,
    params_path=DEFAULT_PARAMS_PATH,
    mask_path=DEFAULT_MASK_PATH,
    total_samples=10000,
    train_frac=0.85,
    val_frac=0.10,
    test_frac=0.05,
    seed=19,
    rs_test=1,
    rs_val=2,
):
    """Load D2 and return exact (8500 / 1000 / 500) train, val, test splits."""
    x0_full, y0_full, mask, meta = load_d2_dataset(
        samples_path=samples_path,
        params_path=params_path,
        mask_path=mask_path,
        n_samples=None,
    )
    splits = split_d2_indices(
        n_total=x0_full.shape[0],
        total_samples=total_samples,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
        rs_test=rs_test,
        rs_val=rs_val,
    )
    sub = splits["subset_idx"]
    x0, y0 = x0_full[sub], y0_full[sub]
    tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
    return {
        "x_train": x0[tr],
        "y_train": y0[tr],
        "x_val": x0[va],
        "y_val": y0[va],
        "x_test": x0[te],
        "y_test": y0[te],
        "mask": mask,
        "splits": splits,
        "meta": meta,
    }


def load_exp_dataset(exp_path=DEFAULT_EXP_PATH, mask_path=DEFAULT_MASK_PATH, key="PHI_CLB_meas"):
    """Load experimental silicone phantom dataset (read-only)."""
    exp = loadmat(exp_path, squeeze_me=True)
    phi_raw = exp[key]
    x = preprocess_phi_meas(phi_raw, ns=16, match_float16_intermediate=True)
    mua = np.stack([np.asarray(a, dtype=np.float32) for a in exp["Grid_MUA"]], axis=0)
    musp = np.stack([np.asarray(a, dtype=np.float32) for a in exp["Grid_MUSP"]], axis=0)
    y = np.stack([mua, musp], axis=1).astype(np.float32)
    mask = load_mask(mask_path, dtype=np.bool_)
    selected_idx = np.array([EXP16_ROW_TO_INDEX[r] for r in sorted(EXP16_ROW_TO_INDEX.keys())], dtype=np.int64)
    return x, y, mask, selected_idx


# ---------------------------------------------------------------------------
# Masked evaluation metrics (matching PEL manuscript & train_pel_lf_d2.py)
# ---------------------------------------------------------------------------

def masked_ssim(gt, pr, m):
    from skimage.metrics import structural_similarity as ssim_fn
    out = []
    for i in range(gt.shape[0]):
        g = np.where(m, gt[i], 0.0)
        p = np.where(m, pr[i], 0.0)
        dr = g.max() - g.min()
        dr = dr if dr > 0 else 1e-8
        out.append(ssim_fn(g, p, data_range=dr))
    return np.array(out, dtype=np.float64)


def masked_nrmse(gt, pr, m):
    out = []
    for i in range(gt.shape[0]):
        g, p = gt[i][m], pr[i][m]
        rmse = np.sqrt(np.mean((p - g) ** 2))
        mean_g = np.mean(g)
        out.append(rmse / mean_g if mean_g != 0 else np.nan)
    return np.array(out, dtype=np.float64)


def masked_mae(gt, pr, m):
    return np.array([np.mean(np.abs(pr[i][m] - gt[i][m])) for i in range(gt.shape[0])], dtype=np.float64)


def masked_rmse(gt, pr, m):
    return np.array([np.sqrt(np.mean((pr[i][m] - gt[i][m]) ** 2)) for i in range(gt.shape[0])], dtype=np.float64)


def masked_r2(gt, pr, m):
    out = []
    for i in range(gt.shape[0]):
        g, p = gt[i][m], pr[i][m]
        ss_res = np.sum((g - p) ** 2)
        ss_tot = np.sum((g - np.mean(g)) ** 2)
        out.append(1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan)
    return np.array(out, dtype=np.float64)


def _pel_valid_mask(gt, m):
    valid, rois = [], []
    for i in range(gt.shape[0]):
        g = gt[i]
        x_b = np.median(g[m])
        I = m & (np.abs(g - x_b) > 0.05 * x_b)
        if I.sum() == 0:
            valid.append(False)
            rois.append(I)
            continue
        mean_I = g[I].mean()
        is_valid = (x_b == 0) or (abs(mean_I - x_b) / abs(x_b) >= 0.25)
        valid.append(bool(is_valid))
        rois.append(I)
    return np.array(valid), rois


def compute_crc(gt, pr, m):
    valid, rois = _pel_valid_mask(gt, m)
    out = []
    for i in range(gt.shape[0]):
        if not valid[i]:
            out.append(np.nan)
            continue
        g, p = gt[i], pr[i]
        I = rois[i]
        B = m & (~I)
        if B.sum() == 0:
            out.append(np.nan)
            continue
        num = p[I].mean() - p[B].mean()
        den = g[I].mean() - g[B].mean()
        out.append(num / den if den != 0 else np.nan)
    return np.array(out, dtype=np.float64)


def csd_proxy(gt, pr, m):
    valid, rois = _pel_valid_mask(gt, m)
    out = []
    for i in range(gt.shape[0]):
        if not valid[i]:
            out.append(np.nan)
            continue
        g, p = gt[i], pr[i]
        I = rois[i]
        x_b = np.median(g[m])
        true_contrast = g[I].mean() - x_b
        pred_contrast = p[I].mean() - np.median(p[m])
        if true_contrast == 0:
            out.append(np.nan)
            continue
        contrast_score = max(0.0, 1.0 - abs(pred_contrast / true_contrast - 1.0))
        vals = p[m]
        med_p, mx_p = np.median(vals), vals.max()
        thr = med_p + 0.5 * (mx_p - med_p)
        roi_est = m & (p >= thr)
        size_ratio = roi_est.sum() / I.sum() if I.sum() else np.nan
        size_score = max(0.0, 1.0 - abs(size_ratio - 1.0))
        out.append(0.5 * (contrast_score + size_score))
    return np.array(out, dtype=np.float64)


def summarize_metric(arr):
    arr = np.asarray(arr, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    return {
        "n_samples": int(arr.size),
        "n_valid": int(valid.size),
        "mean": float(np.mean(valid)) if valid.size else None,
        "std": float(np.std(valid)) if valid.size else None,
        "median": float(np.median(valid)) if valid.size else None,
    }
