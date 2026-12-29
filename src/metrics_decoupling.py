"""
metrics_decoupling.py

Comprehensive quantitative reconstruction and optical property decoupling
metrics inside the circular domain mask Omega (3,228 pixels) for both
simulated test sets (N=500, plus top-20% high-divergence subset N=100) and
experimental silicone phantoms (N=16, including Phantom #11 case study).

Reuses exact manuscript metric implementations from data_utils.py:
  masked_ssim, masked_nrmse, compute_crc, csd_proxy,
  masked_mae, masked_rmse, masked_r2, summarize_metric.
"""
import numpy as np
from scipy.stats import pearsonr

from data_utils import (
    EXP16_ROW_TO_INDEX,
    compute_crc,
    csd_proxy,
    masked_mae,
    masked_nrmse,
    masked_r2,
    masked_rmse,
    masked_ssim,
    summarize_metric,
)


def masked_rel_err(gt, pr, m):
    """Mean relative error |pred - gt| / max(|gt|, eps) inside mask Omega."""
    out = []
    for i in range(gt.shape[0]):
        g, p = gt[i][m], pr[i][m]
        denom = np.maximum(np.abs(g), 1e-8)
        out.append(np.mean(np.abs(p - g) / denom))
    return np.array(out, dtype=np.float64)


def _safe_pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    xv, yv = x[ok], y[ok]
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return 0.0
    r, _ = pearsonr(xv, yv)
    return float(r)


def extract_contrasts(gt_a, gt_s, pr_a, pr_s, m):
    """Extract per-sample ground-truth and predicted inclusion-to-background
    contrasts using the union inclusion ROI:
        I_i = Omega & (|g_a - x_{b,a}| > 0.05*x_{b,a} | |g_s - x_{b,s}| > 0.05*x_{b,s})
        B_i = Omega \ I_i
    Returns dict of 1D float64 arrays of length N.
    """
    n = gt_a.shape[0]
    c_a = np.full(n, np.nan, dtype=np.float64)
    c_s = np.full(n, np.nan, dtype=np.float64)
    ch_a = np.full(n, np.nan, dtype=np.float64)
    ch_s = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        ga, gs = gt_a[i], gt_s[i]
        pa, ps = pr_a[i], pr_s[i]
        xb_a = np.median(ga[m])
        xb_s = np.median(gs[m])
        roi = m & ((np.abs(ga - xb_a) > 0.05 * abs(xb_a)) | (np.abs(gs - xb_s) > 0.05 * abs(xb_s)))
        bg = m & (~roi)
        if roi.sum() == 0 or bg.sum() == 0:
            continue
        ga_bg, gs_bg = ga[bg].mean(), gs[bg].mean()
        pa_bg, ps_bg = pa[bg].mean(), ps[bg].mean()
        if abs(ga_bg) < 1e-12 or abs(gs_bg) < 1e-12 or abs(pa_bg) < 1e-12 or abs(ps_bg) < 1e-12:
            continue
        c_a[i] = ga[roi].mean() / ga_bg
        c_s[i] = gs[roi].mean() / gs_bg
        ch_a[i] = pa[roi].mean() / pa_bg
        ch_s[i] = ps[roi].mean() / ps_bg
        valid[i] = True

    return {
        "valid": valid,
        "C_a": c_a,
        "C_sp": c_s,
        "C_hat_a": ch_a,
        "C_hat_sp": ch_s,
    }


def _property_block(gt, pr, m):
    return {
        "SSIM": summarize_metric(masked_ssim(gt, pr, m)),
        "NRMSE": summarize_metric(masked_nrmse(gt, pr, m)),
        "CRC": summarize_metric(compute_crc(gt, pr, m)),
        "CSD": summarize_metric(csd_proxy(gt, pr, m)),
        "MAE": summarize_metric(masked_mae(gt, pr, m)),
        "RMSE": summarize_metric(masked_rmse(gt, pr, m)),
        "R2": summarize_metric(masked_r2(gt, pr, m)),
        "RelErr": summarize_metric(masked_rel_err(gt, pr, m)),
    }


def compute_spatial_correlations(gt_a, gt_s, pr_a, pr_s, m):
    """Within-sample foreground Pearson r(mu_a, mu_sp) for GT vs predictions."""
    r_gt, r_pr = [], []
    for i in range(gt_a.shape[0]):
        ra = _safe_pearson(gt_a[i][m], gt_s[i][m])
        rp = _safe_pearson(pr_a[i][m], pr_s[i][m])
        r_gt.append(ra if ra is not None else np.nan)
        r_pr.append(rp if rp is not None else np.nan)
    return {
        "gt_spatial_r": summarize_metric(np.array(r_gt, dtype=np.float64)),
        "pred_spatial_r": summarize_metric(np.array(r_pr, dtype=np.float64)),
    }


def compute_decoupling_metrics(gt_a, gt_s, pr_a, pr_s, m):
    """Compute cross-talk, self-sensitivity, DSI, contrast-ratio tracking,
    and within-sample spatial correlation freedom.
    """
    ct = extract_contrasts(gt_a, gt_s, pr_a, pr_s, m)
    v = ct["valid"]
    c_a, c_s = ct["C_a"][v], ct["C_sp"][v]
    ch_a, ch_s = ct["C_hat_a"][v], ct["C_hat_sp"][v]

    r_aa = _safe_pearson(ch_a, c_a)
    r_ss = _safe_pearson(ch_s, c_s)
    r_as = _safe_pearson(ch_a, c_s)
    r_sa = _safe_pearson(ch_s, c_a)

    abs_r_as = abs(r_as) if r_as is not None else None
    abs_r_sa = abs(r_sa) if r_sa is not None else None
    if None not in (r_aa, r_ss, abs_r_as, abs_r_sa):
        dsi = float(0.5 * ((r_aa - abs_r_as) + (r_ss - abs_r_sa)))
    else:
        dsi = None

    # Contrast-ratio tracking in log space
    log_ok = (c_a > 0) & (c_s > 0) & (ch_a > 0) & (ch_s > 0)
    if log_ok.sum() >= 3:
        log_true = np.log(c_a[log_ok] / c_s[log_ok])
        log_pred = np.log(ch_a[log_ok] / ch_s[log_ok])
        r_log_ratio = _safe_pearson(log_pred, log_true)
        mae_log_ratio = float(np.mean(np.abs(log_pred - log_true)))
    else:
        r_log_ratio = None
        mae_log_ratio = None

    spatial = compute_spatial_correlations(gt_a, gt_s, pr_a, pr_s, m)
    r_gt_contrast = _safe_pearson(c_a, c_s)

    return {
        "n_valid_contrast": int(v.sum()),
        "n_log_ratio_valid": int(log_ok.sum()),
        "gt_contrast_r_Ca_Csp": r_gt_contrast,
        "self_sensitivity": {
            "r_Chat_a_Ca": r_aa,
            "r_Chat_sp_Csp": r_ss,
        },
        "crosstalk": {
            "r_Chat_a_Csp": r_as,
            "r_Chat_sp_Ca": r_sa,
            "abs_r_Chat_a_Csp": abs_r_as,
            "abs_r_Chat_sp_Ca": abs_r_sa,
        },
        "DSI": dsi,
        "contrast_ratio_tracking": {
            "r_log_ratio": r_log_ratio,
            "MAE_log_ratio": mae_log_ratio,
        },
        "spatial_correlation": spatial,
    }


def evaluate_full_split(gt_a, gt_s, pr_a, pr_s, m, include_high_div=True):
    """Full reconstruction + decoupling evaluation on a dataset split."""
    res = {
        "n_samples": int(gt_a.shape[0]),
        "mu_a": _property_block(gt_a, pr_a, m),
        "mu_sp": _property_block(gt_s, pr_s, m),
        "decoupling": compute_decoupling_metrics(gt_a, gt_s, pr_a, pr_s, m),
    }

    if include_high_div:
        ct = extract_contrasts(gt_a, gt_s, pr_a, pr_s, m)
        valid_idx = np.where(ct["valid"] & (ct["C_a"] > 0) & (ct["C_sp"] > 0))[0]
        if valid_idx.size >= 10:
            div = np.abs(np.log(ct["C_a"][valid_idx] / ct["C_sp"][valid_idx]))
            k = max(1, int(round(0.20 * valid_idx.size)))
            top_idx = valid_idx[np.argsort(div)[-k:]]
            hd_res = {
                "n_samples": int(top_idx.size),
                "min_abs_log_ratio": float(np.min(np.abs(np.log(ct["C_a"][top_idx] / ct["C_sp"][top_idx])))),
                "mu_a": {
                    "SSIM": summarize_metric(masked_ssim(gt_a[top_idx], pr_a[top_idx], m)),
                    "NRMSE": summarize_metric(masked_nrmse(gt_a[top_idx], pr_a[top_idx], m)),
                    "CRC": summarize_metric(compute_crc(gt_a[top_idx], pr_a[top_idx], m)),
                },
                "mu_sp": {
                    "SSIM": summarize_metric(masked_ssim(gt_s[top_idx], pr_s[top_idx], m)),
                    "NRMSE": summarize_metric(masked_nrmse(gt_s[top_idx], pr_s[top_idx], m)),
                    "CRC": summarize_metric(compute_crc(gt_s[top_idx], pr_s[top_idx], m)),
                },
                "decoupling": compute_decoupling_metrics(
                    gt_a[top_idx], gt_s[top_idx], pr_a[top_idx], pr_s[top_idx], m
                ),
            }
            res["high_divergence_top20"] = hd_res
    return res


def evaluate_experimental_16(gt_a_16, gt_s_16, pr_a_16, pr_s_16, m):
    """Evaluate the 16 selected experimental silicone phantoms (Table A1 order)
    and attach an explicit case study for Phantom #11 (row index 10 in 0-based 16-set).
    """
    res = evaluate_full_split(gt_a_16, gt_s_16, pr_a_16, pr_s_16, m, include_high_div=False)
    ct = extract_contrasts(gt_a_16, gt_s_16, pr_a_16, pr_s_16, m)

    # Row-by-row summary (Table A1 rows 1..16)
    per_phantom = []
    for row_1b in range(1, 17):
        idx = row_1b - 1
        entry = {
            "table_a1_row": row_1b,
            "raw_exp_index": int(EXP16_ROW_TO_INDEX[row_1b]),
            "C_a_true": float(ct["C_a"][idx]) if np.isfinite(ct["C_a"][idx]) else None,
            "C_sp_true": float(ct["C_sp"][idx]) if np.isfinite(ct["C_sp"][idx]) else None,
            "C_a_pred": float(ct["C_hat_a"][idx]) if np.isfinite(ct["C_hat_a"][idx]) else None,
            "C_sp_pred": float(ct["C_hat_sp"][idx]) if np.isfinite(ct["C_hat_sp"][idx]) else None,
            "mu_a_SSIM": float(masked_ssim(gt_a_16[idx:idx+1], pr_a_16[idx:idx+1], m)[0]),
            "mu_sp_SSIM": float(masked_ssim(gt_s_16[idx:idx+1], pr_s_16[idx:idx+1], m)[0]),
            "mu_a_NRMSE": float(masked_nrmse(gt_a_16[idx:idx+1], pr_a_16[idx:idx+1], m)[0]),
            "mu_sp_NRMSE": float(masked_nrmse(gt_s_16[idx:idx+1], pr_s_16[idx:idx+1], m)[0]),
        }
        per_phantom.append(entry)

    # Phantom #11 (Table A1 row 11, raw_exp_index 31, idx 10)
    p11 = per_phantom[10]
    p11_log_err = None
    if (
        p11["C_a_true"] is not None
        and p11["C_sp_true"] is not None
        and p11["C_a_pred"] is not None
        and p11["C_sp_pred"] is not None
        and p11["C_a_true"] > 0 and p11["C_sp_true"] > 0
        and p11["C_a_pred"] > 0 and p11["C_sp_pred"] > 0
    ):
        p11_log_err = float(
            abs(np.log(p11["C_a_pred"] / p11["C_sp_pred"]) - np.log(p11["C_a_true"] / p11["C_sp_true"]))
        )
    p11_detail = dict(p11)
    p11_detail["abs_log_ratio_error"] = p11_log_err
    r_p11_pred = _safe_pearson(pr_a_16[10][m], pr_s_16[10][m])
    r_p11_true = _safe_pearson(gt_a_16[10][m], gt_s_16[10][m])
    p11_detail["spatial_r_true"] = r_p11_true
    p11_detail["spatial_r_pred"] = r_p11_pred

    res["per_phantom"] = per_phantom
    res["phantom_11"] = p11_detail
    return res
