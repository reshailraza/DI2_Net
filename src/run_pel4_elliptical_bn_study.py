r"""
run_pel4_elliptical_bn_study.py

Comprehensive, ZERO-CAFNet, causal-sequential Batch Normalization (BN)
transfer benchmark across FOUR circular-trained PEL architectures:
  1. DI2-Net (from scratch, Inception + Channel Attention)
  2. PEL-AUNet (from scratch, 4-level BN Attention U-Net)
  3. PEL-ResNet (Coupled, ImageNet-pre-trained ResNet50 encoder-decoder)
  4. PEL-ResNet (Dual-Branch Decoupled, independent mu_a/mu_s' terminal lifts)

Evaluated on:
  - Elliptical simulation cases: AR 1.06, 1.10, 1.16, 1.22 (475 pool -> 25 held-out, seed=19)
  - Elliptical experimental case: AR 1.22 silicone phantom (single-scan failure mode + fixes)

Methods compared (causal sequential training=True EMA for all target stats):
  - Unadapted (source circular BN statistics)
  - AdaBN-Seq (w=1.00, full sequential EMA, zero labels, zero gradients)
  - Partial-EMA (w=0.65, blended source + target EMA, zero labels, zero gradients)
  - Selective-FE2 (first 2 BN layers updated to target, remaining frozen at source)
  - CoDA-VP (perturbation-consistency TTA + one-sided variance-preserving floor lambda=10)
  - BN-FT (labeled supervised upper-bound reference, BN gamma/beta + running stats)

Also runs:
  - Partial-EMA weight sweep w in [0.0, 0.25, 0.40, 0.65, 0.85, 1.00] on AR 1.16 & 1.22
  - Selective BN depth sweep (FE1, FE2, FE4, Half, All) on AR 1.16 & 1.22
  - Experimental AR 1.22 failure-mode reproduction (Buggy zeroed-mean AdaBN) vs fixes
  - Saves qualitative prediction arrays (.npz) for ALL 4 PEL networks on sim & exp!
"""
import json
import os
import sys
import time
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import label as cc_label
from skimage.metrics import structural_similarity as ssim_fn

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.optimizers import Adam

K.set_image_data_format("channels_first")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELLIP_DATA_DIR = os.path.join(REPO_ROOT, "data", "elliptical")
OUT_DIR = os.path.join(REPO_ROOT, "outputs", "pel4_bn_study")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import models_pel_csd as MP
import models_decoupled as MD
import train_aunet_from_scratch as TA

ARS = ["1.06", "1.10", "1.16", "1.22"]
VAR_BAL_WEIGHTS = [12539.871, 1.0]


# ---------------------------------------------------------------------------
# Data Loading (Read-Only)
# ---------------------------------------------------------------------------
def unwrap_sample(phs, ns=16):
    phs = np.array(phs, copy=True)
    step = ns - 1
    for i in range(ns):
        phs[i * step:(i + 1) * step] = np.unwrap(phs[i * step:(i + 1) * step], axis=0)
    return phs


def preprocess_phi(phi_raw, ns=16):
    n = len(phi_raw)
    max_len = ns * (ns - 1)
    log_amp = np.zeros((n, max_len), dtype=np.float64)
    phase = np.zeros((n, max_len), dtype=np.float64)
    for i, y in enumerate(phi_raw):
        a = np.asarray(y, dtype=np.complex128).ravel()
        if len(a) > max_len:
            a = a[:max_len]
        elif len(a) < max_len:
            a = np.concatenate([a, np.ones(max_len - len(a), dtype=np.complex128)])
        la = np.log(a)
        log_amp[i] = np.real(la)
        phase[i] = unwrap_sample(np.imag(la), ns=ns)
    return np.concatenate([log_amp, phase], axis=-1).astype(np.float32).reshape(-1, 2, ns, ns - 1)


def load_ar_dataset(ar):
    s_path = os.path.join(ELLIP_DATA_DIR, f"ratio_{ar}", "samples_500.mat")
    p_path = os.path.join(ELLIP_DATA_DIR, f"ratio_{ar}", "param_samples_500.mat")
    d = loadmat(s_path, squeeze_me=True)
    p = loadmat(p_path, squeeze_me=True)
    x = preprocess_phi(d["PHI_meas"], ns=16)
    mua = np.stack([np.asarray(a, dtype=np.float32) for a in d["Grid_MUA"]], axis=0)
    mus = np.stack([np.asarray(a, dtype=np.float32) for a in d["Grid_MUSP"]], axis=0)
    y = np.stack([mua, mus], axis=1)
    mask = d["mask"].astype(bool)
    d_mm = np.asarray(p["d"], dtype=float)
    rng = np.random.RandomState(19)
    perm = rng.permutation(len(x))
    n_train = int(0.95 * len(x))  # 475
    tr_idx, te_idx = perm[:n_train], perm[n_train:]
    return {
        "ar": ar, "x": x, "y": y, "mask": mask, "d_mm": d_mm,
        "x_pool": x[tr_idx], "y_pool": y[tr_idx],
        "x_held": x[te_idx], "y_held": y[te_idx],
        "d_held": d_mm[te_idx],
    }


def load_exp_elliptical():
    exp_path = os.path.join(ELLIP_DATA_DIR, "experimental_ar122.mat")
    d = loadmat(exp_path, squeeze_me=True)
    raw_phi = d["PHI_CLB_meas"]
    phi = np.asarray(raw_phi.ravel()[0] if raw_phi.dtype == object else raw_phi, dtype=np.complex128).ravel()[:240]
    la = np.log(phi)
    ph = unwrap_sample(np.imag(la), ns=16)
    x = np.concatenate([la.real, ph]).reshape(1, 2, 16, 15).astype(np.float32)
    gm, gs = d["Grid_MUA"], d["Grid_MUSP"]
    if gm.dtype == object:
        gm, gs = gm.ravel()[0], gs.ravel()[0]
    gt = np.stack([np.asarray(gm, dtype=np.float32), np.asarray(gs, dtype=np.float32)], axis=0)[None]
    dd = float(np.asarray(d["d"], dtype=float).ravel()[0])
    mask = loadmat(os.path.join(ELLIP_DATA_DIR, "ratio_1.22", "samples_500.mat"), squeeze_me=True)["mask"].astype(bool)
    return {"x": x, "y": gt, "mask": mask, "d_mm": np.array([dd])}


# ---------------------------------------------------------------------------
# Metrics (SSIM, CSD, CRC, CNR, RMSE, Localization Error)
# ---------------------------------------------------------------------------
def _components(binary, min_area):
    lab, n = cc_label(binary)
    out = []
    for k in range(1, n + 1):
        m = (lab == k)
        if m.sum() >= min_area:
            ys, xs = np.where(m)
            out.append((float(ys.mean()), float(xs.mean()), int(m.sum())))
    return out


def compute_metrics(gt, pred, mask, d_mm=None):
    # gt, pred: (N, 2, 64, 64)
    n = gt.shape[0]
    res = {}
    for ch, sfx in [(0, "a"), (1, "s")]:
        ssims, csds, crcs, cnrs, rmses, loc_pxs, loc_mms = [], [], [], [], [], [], []
        for i in range(n):
            g = np.where(mask, gt[i, ch], 0.0).astype(np.float64)
            p = np.where(mask, pred[i, ch], 0.0).astype(np.float64)
            dr = float(max(g[mask].max() - g[mask].min(), 1e-8))
            ssims.append(float(ssim_fn(g, p, data_range=dr)))

            gm, pm = g[mask], p[mask]
            bg_g = float(np.median(gm))
            inc_m = mask & (np.abs(g - bg_g) > 0.05 * max(abs(bg_g), 1e-8))
            bg_m = mask & (~inc_m)
            if inc_m.sum() >= 3 and bg_m.sum() >= 10:
                g_inc, g_bg = float(g[inc_m].mean()), float(g[bg_m].mean())
                p_inc, p_bg = float(p[inc_m].mean()), float(p[bg_m].mean())
                denom_c = g_inc - g_bg
                crcs.append(float((p_inc - p_bg) / denom_c) if abs(denom_c) > 1e-8 else np.nan)
                bg_std = float(np.std(p[bg_m]))
                cnrs.append(float((p_inc - p_bg) / max(bg_std, 1e-8)))

                g_max = float(np.max(np.abs(g[inc_m] - g_bg)))
                p_p90 = float(np.percentile(np.abs(p[inc_m] - p_bg), 90))
                p_bg_abs = float(np.mean(np.abs(p[bg_m] - p_bg)))
                g_c = g_inc - g_bg
                # Signed CSD matching DOI convention
                c_term = (np.percentile(p[inc_m], 90) - p_bg) / denom_c if denom_c > 1e-8 else 0.0
                c_term = float(np.clip(c_term, -1.0, 2.0))
                # Size ratio via half-max threshold
                p_thr = p_bg + 0.5 * (float(np.percentile(p[inc_m], 90)) - p_bg)
                if denom_c > 0:
                    p_area = int((p[mask] >= p_thr).sum()) if p_thr > p_bg else 0
                else:
                    p_area = int((p[mask] <= p_thr).sum()) if p_thr < p_bg else 0
                s_ratio = min(p_area, int(inc_m.sum())) / max(max(p_area, int(inc_m.sum())), 1)
                # Centroid localization
                gt_comps = _components(inc_m, 3)
                if gt_comps:
                    gy, gx, _ = max(gt_comps, key=lambda c: c[2])
                    p_bin = (p >= p_thr) & mask if denom_c > 0 else (p <= p_thr) & mask
                    p_comps = _components(p_bin, 2)
                    if p_comps:
                        py, px, _ = min(p_comps, key=lambda c: (c[0] - gy) ** 2 + (c[1] - gx) ** 2)
                    else:
                        idx_pk = int(np.argmax(np.where(mask, p if denom_c > 0 else -p, -1e9)))
                        py, px = float(idx_pk // 64), float(idx_pk % 64)
                    dist_px = float(np.hypot(py - gy, px - gx))
                    loc_pxs.append(dist_px)
                    if d_mm is not None and i < len(d_mm):
                        loc_mms.append(dist_px * float(d_mm[i]) / 64.0)
                    d_norm = np.clip(1.0 - dist_px / 20.0, -1.0, 1.0)
                else:
                    d_norm = 0.0
                # CSD composite (mean of contrast accuracy, size ratio, detail/loc)
                c_acc = 1.0 - min(abs(1.0 - c_term), 2.0)
                csds.append(float((c_acc + s_ratio + d_norm) / 3.0))

            # NRMSE (%) inside mask
            rmse_val = float(np.sqrt(np.mean((pm - gm) ** 2)))
            rmses.append(100.0 * rmse_val / max(abs(bg_g), 1e-8))

        res[f"ssim_{sfx}"] = float(np.nanmean(ssims))
        res[f"csd_{sfx}"] = float(np.nanmean(csds)) if csds else float("nan")
        res[f"crc_{sfx}"] = float(np.nanmean(crcs)) if crcs else float("nan")
        res[f"cnr_{sfx}"] = float(np.nanmean(cnrs)) if cnrs else float("nan")
        res[f"rmse_{sfx}"] = float(np.nanmean(rmses))
        res[f"loc_px_{sfx}"] = float(np.nanmean(loc_pxs)) if loc_pxs else float("nan")
        res[f"loc_mm_{sfx}"] = float(np.nanmean(loc_mms)) if loc_mms else float("nan")
    return res


# ---------------------------------------------------------------------------
# BN Utilities (Causal Sequential EMA)
# ---------------------------------------------------------------------------
def get_bn_layers(model):
    out = []
    seen = set()
    def _walk(layer):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            if id(layer) not in seen:
                seen.add(id(layer))
                out.append(layer)
        elif hasattr(layer, "layers"):
            for sub in layer.layers:
                _walk(sub)
    _walk(model)
    return out


def snapshot_bn(bn_layers):
    return [[w.copy() for w in l.get_weights()] for l in bn_layers]


def restore_bn(bn_layers, snap):
    for l, w in zip(bn_layers, snap):
        l.set_weights([x.copy() for x in w])


def run_causal_ema(model, bn_layers, snap_src, x_pool, n_passes=5, batch_size=32, momentum=0.95, zero_mean=False):
    restore_bn(bn_layers, snap_src)
    orig_moms = [l.momentum for l in bn_layers]
    for l in bn_layers:
        l.momentum = momentum
        if zero_mean:
            ws = [w.copy() for w in l.get_weights()]
            ws[2] = np.zeros_like(ws[2])  # moving_mean = 0 (reproduces buggy AdABN.py!)
            l.set_weights(ws)
    n = len(x_pool)
    rng = np.random.RandomState(42)
    for _ in range(n_passes):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            xb = x_pool[perm[s:s + batch_size]]
            if len(xb) < 2:
                continue
            model(tf.constant(xb, dtype=tf.float32), training=True)
    for l, m in zip(bn_layers, orig_moms):
        l.momentum = m
    return snapshot_bn(bn_layers)


def apply_blended_bn(bn_layers, snap_src, snap_tgt, weights):
    if isinstance(weights, (int, float)):
        weights = [float(weights)] * len(bn_layers)
    for l, ws, wt, w in zip(bn_layers, snap_src, snap_tgt, weights):
        out = [ws[0].copy(), ws[1].copy(),
               (1.0 - w) * ws[2] + w * wt[2],
               (1.0 - w) * ws[3] + w * wt[3]]
        l.set_weights(out)


def run_coda_vp(model, bn_layers, snap_src, x_pool, sigma=0.05, iters=50, batch_size=16, lr=1e-5, vf_weight=10.0):
    restore_bn(bn_layers, snap_src)
    def _set_bn_trainable(layer):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
        elif hasattr(layer, "layers"):
            layer.trainable = True
            for sub in layer.layers:
                _set_bn_trainable(sub)
        else:
            layer.trainable = False

    _set_bn_trainable(model)
    # Freeze the last 2 physical-unit output BN heads' gamma/beta so physical scale stays safe
    bn_vars = []
    for l in bn_layers[:-2]:
        bn_vars.extend([l.gamma, l.beta])
    if not bn_vars:
        for l in bn_layers:
            bn_vars.extend([l.gamma, l.beta])

    src_vars = [tf.constant(ws[3], dtype=tf.float32) for ws in snap_src]
    opt = Adam(learning_rate=lr)
    rng = np.random.RandomState(42)
    n = len(x_pool)

    @tf.function
    def step(xb):
        noise = tf.random.normal(tf.shape(xb), stddev=sigma)
        with tf.GradientTape() as tape:
            pa, ps = model(xb, training=True)
            na, ns = model(xb + noise, training=True)
            cons = tf.reduce_mean(tf.square(pa - na)) * VAR_BAL_WEIGHTS[0] + tf.reduce_mean(tf.square(ps - ns))
            vp = 0.0
            for l, sv in zip(bn_layers, src_vars):
                ratio = l.moving_variance / (sv + 1e-8)
                vp += tf.reduce_mean(tf.square(tf.nn.relu(0.75 - ratio)))
            loss = cons + vf_weight * vp
        grads = tape.gradient(loss, bn_vars)
        grads_vars = [(g, v) for g, v in zip(grads, bn_vars) if g is not None]
        opt.apply_gradients(grads_vars)
        return loss

    for _ in range(iters):
        idx = rng.choice(n, size=min(batch_size, n), replace=False)
        step(tf.constant(x_pool[idx], dtype=tf.float32))
    return snapshot_bn(bn_layers)


def run_bn_ft(model, bn_layers, snap_src, x_pool, y_pool, epochs=15, batch_size=16, lr=1e-3):
    restore_bn(bn_layers, snap_src)
    def _set_bn_trainable(layer):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
        elif hasattr(layer, "layers"):
            layer.trainable = True
            for sub in layer.layers:
                _set_bn_trainable(sub)
        else:
            layer.trainable = False

    _set_bn_trainable(model)
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss=["mse", "mse"],
        loss_weights=VAR_BAL_WEIGHTS,
    )
    ya = y_pool[:, 0:1].astype(np.float32)
    ys = y_pool[:, 1:2].astype(np.float32)
    model.fit(x_pool, [ya, ys], batch_size=batch_size, epochs=epochs, verbose=0)
    return snapshot_bn(bn_layers)


def predict_pel(model, x):
    pa, ps = model.predict(x, batch_size=32, verbose=0)
    return np.concatenate([pa, ps], axis=1).astype(np.float32)


def make_jitter_pool(x1, n=64, noise_std=0.02, seed=42):
    rng = np.random.RandomState(seed)
    return (np.repeat(x1, n, axis=0) + rng.normal(0.0, noise_std, size=(n,) + x1.shape[1:])).astype(np.float32)


# ---------------------------------------------------------------------------
# Main 4-Network Benchmark
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("GPUs:", tf.config.list_physical_devices("GPU"), flush=True)
    datasets = {ar: load_ar_dataset(ar) for ar in ARS}
    exp = load_exp_elliptical()
    exp_jitter = make_jitter_pool(exp["x"], n=64, noise_std=0.02, seed=42)

    specs = [
        (
            "DI2_Net_Dual",
            lambda: MP.build_pel_model("DI2_Net", aunet_unlock=True, head_mode="dual_decoupled_feb", l2_reg=1e-5),
            os.path.join(PEL_ROOT, "runs", "exp_csd_study", "EXP10_champion_synthesis", "DI2_Net", "best_weights.h5"),
        ),
        (
            "PEL_AUNet_Dual",
            lambda: MP.build_pel_model("PEL_AUNet", aunet_unlock=True, head_mode="dual_decoupled_feb", l2_reg=1e-5),
            os.path.join(PEL_ROOT, "runs", "exp_csd_study", "EXP10_champion_synthesis", "PEL_AUNet", "best_weights.h5"),
        ),
        (
            "PEL_ResNet_ResDec",
            lambda: MP.build_pel_model("PEL_ResNet50", aunet_unlock=True, head_mode="res_decoupled", l2_reg=1e-5),
            os.path.join(PEL_ROOT, "runs", "exp_csd_study", "EXP08_res_decoupled_heads", "PEL_ResNet50", "best_weights.h5"),
        ),
        (
            "PEL_ResNet_Dual",
            lambda: MP.build_pel_model("PEL_ResNet50", aunet_unlock=True, head_mode="dual_decoupled_feb", l2_reg=1e-5),
            os.path.join(PEL_ROOT, "runs", "exp_csd_study", "EXP10_champion_synthesis", "PEL_ResNet50", "best_weights.h5"),
        ),
    ]

    all_res = {
        "models": {},
        "simulated": {},
        "ema_sweep": {},
        "layer_sweep": {},
        "experimental_ar122": {},
    }
    qual_sim = {ar: {"gt": datasets[ar]["y_held"], "mask": datasets[ar]["mask"], "d_mm": datasets[ar]["d_held"]} for ar in ARS}
    qual_exp = {"gt": exp["y"], "mask": exp["mask"], "d_mm": exp["d_mm"]}

    for mname, builder, wpath in specs:
        print("\n" + "=" * 88)
        print(f"MODEL: {mname}")
        print("=" * 88, flush=True)
        K.clear_session()
        K.set_image_data_format("channels_first")
        model = builder()
        model.load_weights(wpath)
        bn_layers = get_bn_layers(model)
        snap_src = snapshot_bn(bn_layers)
        n_bn = len(bn_layers)
        all_res["models"][mname] = {
            "params": int(model.count_params()),
            "n_bn": int(n_bn),
            "bn_names": [l.name for l in bn_layers],
        }
        print(f"  Loaded {mname}: params={model.count_params():,}, n_BN={n_bn}", flush=True)

        all_res["simulated"][mname] = {}
        all_res["ema_sweep"][mname] = {}
        all_res["layer_sweep"][mname] = {}

        # ---------- Simulated AR 1.06 .. 1.22 ----------
        for ar in ARS:
            ds = datasets[ar]
            xh, yh, mask, dh = ds["x_held"], ds["y_held"], ds["mask"], ds["d_held"]
            xp, yp = ds["x_pool"], ds["y_pool"]
            res_ar = {}

            # 1. Unadapted
            restore_bn(bn_layers, snap_src)
            p_un = predict_pel(model, xh)
            res_ar["Unadapted"] = compute_metrics(yh, p_un, mask, dh)

            # 2. Causal sequential target BN stats (5 passes, momentum=0.95)
            snap_tgt = run_causal_ema(model, bn_layers, snap_src, xp, n_passes=5, batch_size=32, momentum=0.95)

            # 2a. AdaBN-Seq (w=1.00)
            apply_blended_bn(bn_layers, snap_src, snap_tgt, 1.00)
            p_ada = predict_pel(model, xh)
            res_ar["AdaBN_Seq"] = compute_metrics(yh, p_ada, mask, dh)

            # 2b. Partial-EMA (w=0.65)
            apply_blended_bn(bn_layers, snap_src, snap_tgt, 0.65)
            p_p65 = predict_pel(model, xh)
            res_ar["Partial_EMA_065"] = compute_metrics(yh, p_p65, mask, dh)

            # 2c. Selective-FE2 (first 2 BN layers updated, rest frozen at source)
            w_fe2 = [1.0 if i < 2 else 0.0 for i in range(n_bn)]
            apply_blended_bn(bn_layers, snap_src, snap_tgt, w_fe2)
            p_fe2 = predict_pel(model, xh)
            res_ar["Selective_FE2"] = compute_metrics(yh, p_fe2, mask, dh)

            # 3. CoDA-VP (zero labels)
            run_coda_vp(model, bn_layers, snap_src, xp, sigma=0.05, iters=50, batch_size=16, lr=1e-5, vf_weight=10.0)
            p_coda = predict_pel(model, xh)
            res_ar["CoDA_VP"] = compute_metrics(yh, p_coda, mask, dh)

            # 4. Labeled BN-FT (upper-bound reference)
            run_bn_ft(model, bn_layers, snap_src, xp, yp, epochs=15, batch_size=16, lr=1e-3)
            p_ft = predict_pel(model, xh)
            res_ar["BN_FT_Labeled"] = compute_metrics(yh, p_ft, mask, dh)

            all_res["simulated"][mname][ar] = res_ar
            qual_sim[ar][f"{mname}_Unadapted"] = p_un
            qual_sim[ar][f"{mname}_AdaBN_Seq"] = p_ada
            qual_sim[ar][f"{mname}_Partial_EMA_065"] = p_p65
            qual_sim[ar][f"{mname}_Selective_FE2"] = p_fe2
            qual_sim[ar][f"{mname}_CoDA_VP"] = p_coda

            for meth in ["Unadapted", "AdaBN_Seq", "Partial_EMA_065", "Selective_FE2", "CoDA_VP", "BN_FT_Labeled"]:
                m = res_ar[meth]
                print(
                    f"  [{ar}] {meth:16s} | SSIM {m['ssim_a']:.3f}/{m['ssim_s']:.3f} "
                    f"| CSD {m['csd_a']:.3f}/{m['csd_s']:.3f} | CRC {m['crc_a']:.2f}/{m['crc_s']:.2f} "
                    f"| CNR {m['cnr_a']:.2f} | Loc {m['loc_mm_a']:.2f}mm",
                    flush=True,
                )

            # Weight & layer-depth sweeps on AR 1.16 and 1.22
            if ar in ("1.16", "1.22"):
                sw = {}
                for w in [0.00, 0.25, 0.40, 0.65, 0.85, 1.00]:
                    apply_blended_bn(bn_layers, snap_src, snap_tgt, w)
                    sw[f"{w:.2f}"] = compute_metrics(yh, predict_pel(model, xh), mask, dh)
                all_res["ema_sweep"][mname][ar] = sw

                lw = {}
                half_k = max(2, n_bn // 2)
                for lbl, k in [("FE1", 1), ("FE2", 2), ("FE4", 4), ("Half", half_k), ("All", n_bn)]:
                    wk = [1.0 if i < k else 0.0 for i in range(n_bn)]
                    apply_blended_bn(bn_layers, snap_src, snap_tgt, wk)
                    lw[lbl] = compute_metrics(yh, predict_pel(model, xh), mask, dh)
                all_res["layer_sweep"][mname][ar] = lw

        # ---------- Experimental AR 1.22 ----------
        print(f"  --- Experimental AR 1.22 ({mname}) ---", flush=True)
        er = {}
        sim122_pool = datasets["1.22"]["x_pool"]

        restore_bn(bn_layers, snap_src)
        ep_un = predict_pel(model, exp["x"])
        er["Unadapted"] = compute_metrics(exp["y"], ep_un, exp["mask"], exp["d_mm"])

        # Buggy zeroed-mean AdaBN on 64 jittered copies (failure mode)
        snap_bug = run_causal_ema(model, bn_layers, snap_src, exp_jitter, n_passes=10, batch_size=8, momentum=0.99, zero_mean=True)
        apply_blended_bn(bn_layers, snap_src, snap_bug, 1.00)
        ep_bug = predict_pel(model, exp["x"])
        er["Buggy_ZeroMean_AdaBN"] = compute_metrics(exp["y"], ep_bug, exp["mask"], exp["d_mm"])

        # Fixed source-init AdaBN-Seq on same 64 jittered copies
        snap_jit = run_causal_ema(model, bn_layers, snap_src, exp_jitter, n_passes=10, batch_size=8, momentum=0.99, zero_mean=False)
        apply_blended_bn(bn_layers, snap_src, snap_jit, 1.00)
        ep_jit = predict_pel(model, exp["x"])
        er["Fixed_AdaBN_Jitter64"] = compute_metrics(exp["y"], ep_jit, exp["mask"], exp["d_mm"])

        # Diverse unlabeled AR 1.22 simulated pool
        snap_s122 = run_causal_ema(model, bn_layers, snap_src, sim122_pool, n_passes=5, batch_size=32, momentum=0.95, zero_mean=False)

        apply_blended_bn(bn_layers, snap_src, snap_s122, 0.65)
        ep_s65 = predict_pel(model, exp["x"])
        er["SimPool_Partial_065"] = compute_metrics(exp["y"], ep_s65, exp["mask"], exp["d_mm"])

        w_fe2 = [1.0 if i < 2 else 0.0 for i in range(n_bn)]
        apply_blended_bn(bn_layers, snap_src, snap_s122, w_fe2)
        ep_fe2 = predict_pel(model, exp["x"])
        er["SimPool_Selective_FE2"] = compute_metrics(exp["y"], ep_fe2, exp["mask"], exp["d_mm"])

        run_coda_vp(model, bn_layers, snap_src, sim122_pool, sigma=0.05, iters=50, batch_size=16, lr=1e-5, vf_weight=10.0)
        ep_coda = predict_pel(model, exp["x"])
        er["SimPool_CoDA_VP"] = compute_metrics(exp["y"], ep_coda, exp["mask"], exp["d_mm"])

        all_res["experimental_ar122"][mname] = er
        qual_exp[f"{mname}_Unadapted"] = ep_un
        qual_exp[f"{mname}_Buggy_ZeroMean_AdaBN"] = ep_bug
        qual_exp[f"{mname}_Fixed_AdaBN_Jitter64"] = ep_jit
        qual_exp[f"{mname}_SimPool_Partial_065"] = ep_s65
        qual_exp[f"{mname}_SimPool_Selective_FE2"] = ep_fe2
        qual_exp[f"{mname}_SimPool_CoDA_VP"] = ep_coda

        for meth, m in er.items():
            print(
                f"  [EXP] {meth:22s} | SSIM {m['ssim_a']:.3f}/{m['ssim_s']:.3f} "
                f"| CSD {m['csd_a']:.3f}/{m['csd_s']:.3f} | CNR {m['cnr_a']:.2f} "
                f"| Loc {m['loc_px_a']:.1f}px ({m['loc_mm_a']:.2f}mm)",
                flush=True,
            )

    # Save results & qualitative predictions
    out_json = os.path.join(OUT_DIR, "pel4_elliptical_results.json")
    with open(out_json, "w") as f:
        json.dump(all_res, f, indent=2)
    for ar in ARS:
        np.savez_compressed(os.path.join(OUT_DIR, f"pel4_qual_sim_AR_{ar}.npz"), **qual_sim[ar])
    np.savez_compressed(os.path.join(OUT_DIR, "pel4_qual_exp_AR_1.22.npz"), **qual_exp)
    print(f"\nDONE in {(time.time()-t0)/60.0:.2f} min. Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
