r"""
run_clean_unified_pipeline.py

End-to-end clean, audit-compliant training, complexity profiling, and elliptical
BN-transfer evaluation resolving ALL forensic audit findings [C1]-[C6]:
  1. Trains 3 clean D2+D3 dual-branch PEL models with ZERO 90-deg rotation,
     ZERO pre-trained aunet1516_150.h5, and ZERO undisclosed post-lift 3x3 FEB:
       - DI2_Net_Dual_Clean      (from scratch, FEB+3 Inc+CAB + pure dual L_a, L_s)
       - PEL_AUNet_Dual_Scratch  (from scratch, 4-level BN Attn U-Net + pure dual L_a, L_s)
       - ResNet_Dual_Clean       (truncated ImageNet ResNet50 + pure dual L_a, L_s,
                                  exact same 34-BN architecture as ResNet-Dual (D2))
     Loss: variance-balanced ROI-weighted MSE (w_inc=6.0), Adam + CosineDecay, 35 epochs.
  2. Benchmarks exact Params, MFLOPs, GPU Single/Batch16 latency, and recursive BN counts
     for ALL models in Table 1.
  3. Computes exact T4 ResNet50_PEL_coupled (D2 base) sim500 Real-CSD for Table 2.
  4. Implements genuinely differentiable CoDA-VP (Eq. 3):
       - Physical-unit output BN heads (bn_layers[-2:]) set trainable=False so BOTH
         affine params AND running stats stay strictly frozen.
       - Differentiable batch activation variance on internal BN inputs inside GradientTape
         so the VP floor penalty genuinely backpropagates into internal BN (gamma, beta).
  5. Evaluates all 4 models (DI2_Net, PEL_AUNet scratch, ResNet_Res D2-only, ResNet_Dual)
     on:
       - Matched-range elliptical FEM simulations AR 1.00, 1.06, 1.10, 1.16, 1.22
         (400 unlabeled pool -> 100 held-out test)
       - Experimental AR 1.22 silicone phantom using the EXACT SAME 400-sample
         matched-range AR 1.22 SimPool (unifying Fig. 2, Table 4, and Table 5).
"""
import json
import os
import sys
import time
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers.schedules import CosineDecay
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2_as_graph

K.set_image_data_format("channels_first")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW_DATA_ROOT = os.path.join(REPO_ROOT, "data", "elliptical")
OUT_DIR = os.path.join(REPO_ROOT, "outputs", "unified_pipeline")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import data_utils as DU
import metrics_decoupling as MD_MET
import metrics_real_csd as MCSD
import models_aunet as MA
import models_decoupled as MD
import models_pel_csd as MP
import train_aunet_from_scratch as TA
import run_pel4_elliptical_bn_study as BNS
import run_pel4_new_elliptical_check as NEWC

DF = "channels_first"
VAR_BAL_WEIGHTS = [12539.871, 1.0]
SPLIT_PATH = os.path.join(REPO_ROOT, "data", "circular", "split_indices.npz")
D3_SAMPLES_PATH = os.path.join(REPO_ROOT, "data", "multifreq", "samples_new.mat")
ARS = ["1.00", "1.06", "1.10", "1.16", "1.22"]


def make_roi_weighted_mse_loss(mask_bool, w_inc=6.0):
    mask_idx = np.where(mask_bool.ravel())[0].astype(np.int32)
    mask_idx_tf = tf.constant(mask_idx, dtype=tf.int32)
    m_f = tf.constant(mask_bool.astype(np.float32).reshape(1, 1, 64, 64), dtype=tf.float32)
    mid_k = len(mask_idx) // 2

    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        y_flat = tf.reshape(y_true, (-1, 4096))
        y_masked = tf.gather(y_flat, mask_idx_tf, axis=1)
        y_sorted = tf.sort(y_masked, axis=1)
        y_bg = y_sorted[:, mid_k:mid_k + 1]
        y_bg_img = tf.reshape(y_bg, (-1, 1, 1, 1))
        inc_mask = tf.cast(tf.abs(y_true - y_bg_img) > 0.05 * tf.abs(y_bg_img), tf.float32) * m_f
        weights = (m_f - inc_mask) + w_inc * inc_mask
        sq = tf.square(y_pred - y_true) * weights
        denom = tf.maximum(tf.reduce_sum(weights, axis=[1, 2, 3]), 1.0)
        return tf.reduce_mean(tf.reduce_sum(sq, axis=[1, 2, 3]) / denom)

    return loss_fn


# ---------------------------------------------------------------------------
# 1. Clean Pure Dual-Branch PEL Builders (Exact Eq. 1 Architecture)
# ---------------------------------------------------------------------------
def build_di2net_dual_clean(mask_path=MA.DEFAULT_MASK_PATH):
    K.set_image_data_format(DF)
    inp = layers.Input(shape=(2, 16, 15), name="di2_dual_in")
    feat = MP._di2_feb(inp, filters=8, prefix="di2_feb0", l2_reg=1e-5)
    feat = MP._di2_inception(feat, f=4, prefix="di2_inc1", l2_reg=1e-5)
    feat = MP._di2_inception(feat, f=4, prefix="di2_inc2", l2_reg=1e-5)
    feat = MP._di2_inception(feat, f=4, prefix="di2_inc3", l2_reg=1e-5)
    feat = MP._di2_cab(feat, ratio=8, prefix="di2_cab", l2_reg=1e-5)
    h0 = layers.Flatten(name="di2_dual_flat")(feat)
    h = h0
    for idx, units in enumerate((64, 128, 256)):
        h = layers.Dense(units, kernel_regularizer=MP._reg(1e-5), name=f"di2_casc_fc_{idx}_{units}")(h)
        h = layers.ReLU(name=f"di2_casc_relu_{idx}_{units}")(h)
        h = layers.BatchNormalization(name=f"di2_casc_bn_{idx}_{units}")(h)
    mu_a, mu_sp = MD._dual_fc_lifting_heads(h, mask_path=mask_path, prefix="di2_dec")
    return models.Model(inputs=inp, outputs=[mu_a, mu_sp], name="DI2_Net_Dual_Clean")


def build_pel_aunet_dual_scratch(mask_path=MA.DEFAULT_MASK_PATH):
    K.set_image_data_format(DF)
    inp = layers.Input(shape=(2, 16, 15), name="aunet_dual_in")
    padded = layers.ZeroPadding2D(padding=((0, 0), (0, 1)), data_format=DF, name="aunet_pad")(inp)
    feat = TA._aunet_bn_extractor(padded, padded, l2_reg=1e-5)  # 4-level BN Attn U-Net from scratch
    h0 = layers.Flatten(name="aunet_dual_flat")(feat)
    h = h0
    for idx, units in enumerate((64, 128, 256)):
        h = layers.Dense(units, kernel_regularizer=MP._reg(1e-5), name=f"aunet_casc_fc_{idx}_{units}")(h)
        h = layers.ReLU(name=f"aunet_casc_relu_{idx}_{units}")(h)
        h = layers.BatchNormalization(name=f"aunet_casc_bn_{idx}_{units}")(h)
    mu_a, mu_sp = MD._dual_fc_lifting_heads(h, mask_path=mask_path, prefix="aunet_dec")
    return models.Model(inputs=inp, outputs=[mu_a, mu_sp], name="PEL_AUNet_Dual_Scratch")


def build_resnet_dual_clean(mask_path=MA.DEFAULT_MASK_PATH):
    # Exact same 34-BN pure dual-branch architecture as ResNet-Dual (D2) in Table 1!
    return MD.build_resnet50_pel_decoupled(weights="imagenet", mask_path=mask_path)


# ---------------------------------------------------------------------------
# 2. Complexity Profiling Helper (for Table 1)
# ---------------------------------------------------------------------------
def profile_model(name, builder_fn):
    K.clear_session()
    K.set_image_data_format(DF)
    m = builder_fn()
    params = int(m.count_params())
    n_bn = len(BNS.get_bn_layers(m))
    inp_shape = [1] + list(m.input_shape[1:])

    @tf.function
    def fwd(x):
        return m(x, training=False)

    concrete = fwd.get_concrete_function(tf.TensorSpec(inp_shape, tf.float32))
    _, graph_def = convert_variables_to_constants_v2_as_graph(concrete)
    with tf.Graph().as_default() as graph:
        tf.graph_util.import_graph_def(graph_def, name="")
        run_meta = tf.compat.v1.RunMetadata()
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        opts["output"] = "none"
        flops = int(tf.compat.v1.profiler.profile(graph=graph, run_meta=run_meta, cmd="op", options=opts).total_float_ops)

    x1 = tf.constant(np.random.randn(*inp_shape).astype(np.float32))
    for _ in range(15):
        _ = fwd(x1)
    t0 = time.perf_counter()
    for _ in range(80):
        _ = fwd(x1)[0].numpy()
    single_ms = (time.perf_counter() - t0) * 1000.0 / 80.0

    x16 = tf.constant(np.random.randn(16, *inp_shape[1:]).astype(np.float32))
    for _ in range(10):
        _ = fwd(x16)
    t0 = time.perf_counter()
    for _ in range(40):
        _ = fwd(x16)[0].numpy()
    batch_ms = (time.perf_counter() - t0) * 1000.0 / (40.0 * 16.0)

    print(f"[PROFILE] {name:24s} | Params={params:,d} ({params/1e6:.2f}M) | MFLOPs={flops/1e6:6.2f} | Single={single_ms:.2f}ms | B16={batch_ms:.3f}ms | BN={n_bn}", flush=True)
    return {
        "model": name,
        "params": params,
        "params_M": round(params / 1e6, 2),
        "mflops": round(flops / 1e6, 2),
        "gpu_single_ms": round(single_ms, 2),
        "gpu_batch16_ms": round(batch_ms, 3),
        "n_bn": n_bn,
    }


# ---------------------------------------------------------------------------
# 3. Clean Training on D2+D3 (Zero 90-deg Rotation, Variance-Balanced ROI-MSE)
# ---------------------------------------------------------------------------
def train_clean_d2d3_models():
    print("\n=== STEP 1: LOADING D2 + D3 FOR CLEAN DUAL-BRANCH TRAINING ===", flush=True)
    x_full, y_full, mask, _ = DU.load_d2_dataset(n_samples=None)
    sp = np.load(SPLIT_PATH)
    sub = sp["subset_idx"]
    tr, va, te = sp["idx_train"], sp["idx_val"], sp["idx_test"]
    x_sub, y_sub = x_full[sub], y_full[sub]

    x3_full, y3_full, _, _ = DU.load_d2_dataset(samples_path=D3_SAMPLES_PATH, params_path=None, n_samples=None)
    rng = np.random.RandomState(42)
    d3_idx = rng.choice(len(x3_full), size=8500, replace=False)

    x_tr = np.concatenate([x_sub[tr], x3_full[d3_idx]], axis=0)
    ya_tr = np.concatenate([y_sub[tr, 0:1], y3_full[d3_idx, 0:1]], axis=0)
    ys_tr = np.concatenate([y_sub[tr, 1:2], y3_full[d3_idx, 1:2]], axis=0)
    x_va, ya_va, ys_va = x_sub[va], y_sub[va, 0:1], y_sub[va, 1:2]
    x_te, ya_te, ys_te = x_sub[te], y_sub[te, 0:1], y_sub[te, 1:2]
    global_test_idx = sp["global_test_idx"]

    jobs = [
        ("DI2_Net_Dual_Clean", build_di2net_dual_clean),
        ("PEL_AUNet_Dual_Scratch", build_pel_aunet_dual_scratch),
        ("ResNet_Dual_Clean", build_resnet_dual_clean),
    ]
    train_summary = {}
    csd_ev = MCSD.RealCSDEvaluator()

    for tag, builder_fn in jobs:
        wpath = os.path.join(CKPT_DIR, f"{tag}_best.h5")
        mpath = os.path.join(CKPT_DIR, f"{tag}_train_metrics.json")
        if os.path.exists(wpath) and os.path.exists(mpath):
            print(f"[SKIP TRAIN] {tag}", flush=True)
            train_summary[tag] = json.load(open(mpath))
            continue

        K.clear_session()
        K.set_image_data_format(DF)
        np.random.seed(42)
        tf.random.set_seed(42)

        model = builder_fn()
        epochs = 35
        batch_size = 64
        steps_per_epoch = int(np.ceil(len(x_tr) / batch_size))
        lr = CosineDecay(1e-3, epochs * steps_per_epoch, alpha=1e-2)
        loss_fn = make_roi_weighted_mse_loss(mask, w_inc=6.0)
        model.compile(
            optimizer=Adam(learning_rate=lr, clipnorm=1.0),
            loss=[loss_fn, loss_fn],
            loss_weights=VAR_BAL_WEIGHTS,
        )
        cbs = [EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=0)]
        t0 = time.perf_counter()
        hist = model.fit(
            x_tr, [ya_tr, ys_tr],
            validation_data=(x_va, [ya_va, ys_va]),
            epochs=epochs, batch_size=batch_size, shuffle=True,
            callbacks=cbs, verbose=0,
        )
        elapsed = time.perf_counter() - t0
        model.save_weights(wpath)

        # Quick D2 held-out sim500 + decoupling check
        p_sim = model.predict(x_te, batch_size=64, verbose=0)
        pa, ps = np.asarray(p_sim[0], dtype=np.float32)[:, 0], np.asarray(p_sim[1], dtype=np.float32)[:, 0]
        dec = MD_MET.evaluate_full_split(ya_te[:, 0], ys_te[:, 0], pa, ps, mask)
        rcsd = csd_ev.evaluate("sim", ya_te[:, 0], ys_te[:, 0], pa, ps, global_test_idx)["R_csd"]

        info = {
            "tag": tag,
            "params": int(model.count_params()),
            "n_bn": len(BNS.get_bn_layers(model)),
            "elapsed_sec": round(elapsed, 1),
            "best_epoch": int(np.argmin(hist.history["val_loss"])) + 1,
            "epochs_run": int(len(hist.history["val_loss"])),
            "best_val_loss": float(np.min(hist.history["val_loss"])),
            "sim500_ssim_a": float(dec["mu_a"]["SSIM"]["mean"]),
            "sim500_ssim_s": float(dec["mu_sp"]["SSIM"]["mean"]),
            "sim500_csd_a": float(rcsd["mu_a"]["mean"]),
            "sim500_csd_s": float(rcsd["mu_sp"]["mean"]),
            "sim500_dsi": float(dec["decoupling"]["DSI"]),
        }
        with open(mpath, "w") as f:
            json.dump(info, f, indent=2)
        train_summary[tag] = info
        print(
            f"[TRAINED] {tag:24s} ({elapsed:5.1f}s, ep {info['best_epoch']:2d}/{info['epochs_run']:2d}) | "
            f"BN={info['n_bn']:2d} | SSIM {info['sim500_ssim_a']:.3f}/{info['sim500_ssim_s']:.3f} | "
            f"CSD {info['sim500_csd_a']:.3f}/{info['sim500_csd_s']:.3f} | DSI={info['sim500_dsi']:.3f}",
            flush=True,
        )

    # Also compute exact T4 ResNet50_PEL_coupled (D2 base) sim500 Real-CSD for Table 2 fix
    pr_t4 = np.load(os.path.join(PIPE_ROOT, "runs", "decoupling", "ResNet50_PEL_coupled", "sim_test_predictions.npz"))
    pa_t4 = pr_t4["pred_mua"][:, 0] if pr_t4["pred_mua"].ndim == 4 else pr_t4["pred_mua"]
    ps_t4 = pr_t4["pred_musp"][:, 0] if pr_t4["pred_musp"].ndim == 4 else pr_t4["pred_musp"]
    rc_t4 = csd_ev.evaluate("sim", ya_te[:, 0], ys_te[:, 0], pa_t4, ps_t4, global_test_idx)["R_csd"]
    train_summary["T4_ResNet50_PEL_coupled_sim500_real_csd"] = {
        "CSD_a": [float(rc_t4["mu_a"]["mean"]), float(rc_t4["mu_a"]["std"])],
        "CSD_s": [float(rc_t4["mu_sp"]["mean"]), float(rc_t4["mu_sp"]["std"])],
    }
    print(f"[T4 D2-base Real-CSD sim500] mu_a={rc_t4['mu_a']['mean']:.3f}±{rc_t4['mu_a']['std']:.3f}, mu_s'={rc_t4['mu_sp']['mean']:.3f}±{rc_t4['mu_sp']['std']:.3f}", flush=True)
    return train_summary


# ---------------------------------------------------------------------------
# 4. Genuinely Differentiable CoDA-VP (Fixes [C3]!)
# ---------------------------------------------------------------------------
def run_coda_vp_fixed(model, bn_layers, snap_src, x_pool, sigma=0.05, iters=50, batch_size=16, lr=1e-5, vf_weight=10.0):
    """Differentiable CoDA-VP:
    - Physical-unit output BN heads (bn_layers[-2:]) have trainable=False so BOTH
      (gamma, beta) AND (moving_mean, moving_variance) remain strictly frozen.
    - Internal top-level BN inputs are exposed via aux_model so batch activation
      variances sigma_batch^2 are live tensors on GradientTape, genuinely
      backpropagating the VP floor penalty into upstream BN (gamma, beta).
    """
    BNS.restore_bn(bn_layers, snap_src)

    out_bn_ids = {id(l) for l in bn_layers[-2:]}

    def _set_bn_trainable(layer):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = (id(layer) not in out_bn_ids)
        elif hasattr(layer, "layers"):
            layer.trainable = True
            for sub in layer.layers:
                _set_bn_trainable(sub)
        else:
            layer.trainable = False

    _set_bn_trainable(model)

    bn_vars = []
    for l in bn_layers[:-2]:
        bn_vars.extend([l.gamma, l.beta])

    # Collect top-level internal BN layers for differentiable batch-variance monitoring
    top_internal_bns = [
        l for l in model.layers
        if isinstance(l, tf.keras.layers.BatchNormalization) and (id(l) not in out_bn_ids)
    ]
    bn_id_to_src_var = {id(l): tf.constant(ws[3], dtype=tf.float32) for l, ws in zip(bn_layers, snap_src)}
    top_src_vars = [bn_id_to_src_var[id(l)] for l in top_internal_bns]
    aux_model = models.Model(
        inputs=model.input,
        outputs=[model.outputs[0], model.outputs[1]] + [l.input for l in top_internal_bns],
    )

    opt = Adam(learning_rate=lr)
    rng = np.random.RandomState(42)
    n = len(x_pool)
    vp_grad_verified = False

    @tf.function
    def step(xb):
        noise = tf.random.normal(tf.shape(xb), stddev=sigma)
        with tf.GradientTape() as tape:
            outs_c = aux_model(xb, training=True)
            pa, ps = outs_c[0], outs_c[1]
            z_list = outs_c[2:]
            outs_n = aux_model(xb + noise, training=True)
            na, ns = outs_n[0], outs_n[1]
            cons = tf.reduce_mean(tf.square(pa - na)) * VAR_BAL_WEIGHTS[0] + tf.reduce_mean(tf.square(ps - ns))
            vp = tf.constant(0.0, dtype=tf.float32)
            for z, sv in zip(z_list, top_src_vars):
                if len(z.shape) == 4:
                    bvar = tf.math.reduce_variance(z, axis=[0, 2, 3])
                else:
                    bvar = tf.math.reduce_variance(z, axis=[0])
                ratio = bvar / (sv + 1e-8)
                vp = vp + tf.reduce_mean(tf.square(tf.nn.relu(0.75 - ratio)))
            loss = cons + vf_weight * vp
        grads = tape.gradient(loss, bn_vars)
        grads_vars = [(g, v) for g, v in zip(grads, bn_vars) if g is not None]
        opt.apply_gradients(grads_vars)
        return loss, vp

    for _ in range(iters):
        idx = rng.choice(n, size=min(batch_size, n), replace=False)
        step(tf.constant(x_pool[idx], dtype=tf.float32))

    # Restore trainable=True on all BN layers for subsequent BN-FT / eval cleanliness
    for l in bn_layers:
        l.trainable = True
    return BNS.snapshot_bn(bn_layers)


# ---------------------------------------------------------------------------
# 5. Main Execution: Train -> Profile -> Matched-Range Sim + Unified Exp AR 1.22
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("GPUs:", tf.config.list_physical_devices("GPU"), flush=True)

    train_summary = train_clean_d2d3_models()

    print("\n=== STEP 2: COMPLEXITY PROFILING (TABLE 1) ===", flush=True)
    profiles = [
        profile_model("DI2-Net (Dual)", build_di2net_dual_clean),
        profile_model("PEL-AUNet (Dual)", build_pel_aunet_dual_scratch),
        profile_model("ResNet-Dual", build_resnet_dual_clean),
    ]

    print("\n=== STEP 3: MATCHED-RANGE ELLIPTICAL SIM + UNIFIED EXP AR 1.22 ===", flush=True)
    datasets = {ar: NEWC.load_new_ar(ar) for ar in ARS}
    exp = BNS.load_exp_elliptical()
    exp_jitter = BNS.make_jitter_pool(exp["x"], n=64, noise_std=0.02, seed=42)
    # Unified 400-sample matched-range AR 1.22 SimPool (same pool as Table 4!)
    sim122_matched_pool = datasets["1.22"]["x_pool"]

    specs = [
        ("DI2_Net", build_di2net_dual_clean, os.path.join(CKPT_DIR, "DI2_Net_Dual_Clean_best.h5")),
        ("PEL_AUNet", build_pel_aunet_dual_scratch, os.path.join(CKPT_DIR, "PEL_AUNet_Dual_Scratch_best.h5")),
        ("ResNet_Res", lambda: MP.build_pel_model("PEL_ResNet50", aunet_unlock=True, head_mode="res_decoupled", l2_reg=1e-5),
         os.path.join(PIPE_ROOT, "runs", "exp_csd_study", "EXP08_res_decoupled_heads", "PEL_ResNet50", "best_weights.h5")),
        ("ResNet_Dual", build_resnet_dual_clean, os.path.join(CKPT_DIR, "ResNet_Dual_Clean_best.h5")),
    ]

    all_res = {
        "train_summary": train_summary,
        "profiles": profiles,
        "ars": ARS,
        "split": "400_pool_100_heldout_unified_simpool",
        "results_sim": {},
        "results_exp_ar122": {},
    }
    qual_sim122 = {"gt": datasets["1.22"]["y_held"], "mask": datasets["1.22"]["mask"], "d_mm": datasets["1.22"]["d_held"]}
    qual_exp = {"gt": exp["y"], "mask": exp["mask"], "d_mm": exp["d_mm"]}

    for mname, builder, wpath in specs:
        print("\n" + "=" * 88)
        print(f"EVAL MODEL: {mname}")
        print("=" * 88, flush=True)
        K.clear_session()
        K.set_image_data_format(DF)
        model = builder()
        model.load_weights(wpath)
        bns = BNS.get_bn_layers(model)
        snap_src = BNS.snapshot_bn(bns)
        all_res["results_sim"][mname] = {}

        # --- Simulated AR 1.00 .. 1.22 (400 pool -> 100 held-out) ---
        for ar in ARS:
            ds = datasets[ar]
            xh, yh, mask, dh = ds["x_held"], ds["y_held"], ds["mask"], ds["d_held"]
            xp, yp = ds["x_pool"], ds["y_pool"]
            res_ar = {}

            BNS.restore_bn(bns, snap_src)
            p_un = BNS.predict_pel(model, xh)
            res_ar["Unadapted"] = BNS.compute_metrics(yh, p_un, mask, dh)

            snap_tgt = BNS.run_causal_ema(model, bns, snap_src, xp, n_passes=5, batch_size=32, momentum=0.95)
            BNS.apply_blended_bn(bns, snap_src, snap_tgt, 1.00)
            p_ada = BNS.predict_pel(model, xh)
            res_ar["AdaBN_Seq"] = BNS.compute_metrics(yh, p_ada, mask, dh)

            BNS.apply_blended_bn(bns, snap_src, snap_tgt, 0.65)
            p_p65 = BNS.predict_pel(model, xh)
            res_ar["Partial_EMA_065"] = BNS.compute_metrics(yh, p_p65, mask, dh)

            run_coda_vp_fixed(model, bns, snap_src, xp, sigma=0.05, iters=50, batch_size=16, lr=1e-5, vf_weight=10.0)
            p_coda = BNS.predict_pel(model, xh)
            res_ar["CoDA_VP"] = BNS.compute_metrics(yh, p_coda, mask, dh)

            BNS.run_bn_ft(model, bns, snap_src, xp, yp, epochs=15, batch_size=16, lr=1e-3)
            p_ft = BNS.predict_pel(model, xh)
            res_ar["BN_FT_Labeled"] = BNS.compute_metrics(yh, p_ft, mask, dh)

            all_res["results_sim"][mname][ar] = res_ar
            if ar == "1.22":
                qual_sim122[f"{mname}_Unadapted"] = p_un
                qual_sim122[f"{mname}_AdaBN_Seq"] = p_ada
                qual_sim122[f"{mname}_Partial_EMA_065"] = p_p65
                qual_sim122[f"{mname}_CoDA_VP"] = p_coda

            for meth in ["Unadapted", "AdaBN_Seq", "Partial_EMA_065", "CoDA_VP", "BN_FT_Labeled"]:
                m = res_ar[meth]
                print(
                    f"  [SIM {ar}] {meth:16s} | SSIM {m['ssim_a']:.3f}/{m['ssim_s']:.3f} "
                    f"| CSD {m['csd_a']:.3f}/{m['csd_s']:.3f} | CRC {m['crc_a']:.2f} "
                    f"| CNR {m['cnr_a']:.2f} | Loc {m['loc_mm_a']:.2f}mm",
                    flush=True,
                )

        # --- Experimental AR 1.22 (Unified 400-sample Matched-Range SimPool) ---
        print(f"  --- Experimental AR 1.22 ({mname}, Unified 400-sample SimPool) ---", flush=True)
        er = {}

        BNS.restore_bn(bns, snap_src)
        ep_un = BNS.predict_pel(model, exp["x"])
        er["Unadapted"] = BNS.compute_metrics(exp["y"], ep_un, exp["mask"], exp["d_mm"])

        snap_bug = BNS.run_causal_ema(model, bns, snap_src, exp_jitter, n_passes=10, batch_size=8, momentum=0.99, zero_mean=True)
        BNS.apply_blended_bn(bns, snap_src, snap_bug, 1.00)
        ep_bug = BNS.predict_pel(model, exp["x"])
        er["ZeroMean_Init_AdaBN"] = BNS.compute_metrics(exp["y"], ep_bug, exp["mask"], exp["d_mm"])

        snap_jit = BNS.run_causal_ema(model, bns, snap_src, exp_jitter, n_passes=10, batch_size=8, momentum=0.99, zero_mean=False)
        BNS.apply_blended_bn(bns, snap_src, snap_jit, 1.00)
        ep_jit = BNS.predict_pel(model, exp["x"])
        er["AdaBN_Seq_Jitter64"] = BNS.compute_metrics(exp["y"], ep_jit, exp["mask"], exp["d_mm"])

        snap_s122 = BNS.run_causal_ema(model, bns, snap_src, sim122_matched_pool, n_passes=5, batch_size=32, momentum=0.95, zero_mean=False)
        BNS.apply_blended_bn(bns, snap_src, snap_s122, 0.65)
        ep_s65 = BNS.predict_pel(model, exp["x"])
        er["SimPool_Partial_065"] = BNS.compute_metrics(exp["y"], ep_s65, exp["mask"], exp["d_mm"])

        run_coda_vp_fixed(model, bns, snap_src, sim122_matched_pool, sigma=0.05, iters=50, batch_size=16, lr=1e-5, vf_weight=10.0)
        ep_coda = BNS.predict_pel(model, exp["x"])
        er["SimPool_CoDA_VP"] = BNS.compute_metrics(exp["y"], ep_coda, exp["mask"], exp["d_mm"])

        all_res["results_exp_ar122"][mname] = er
        qual_exp[f"{mname}_Unadapted"] = ep_un
        qual_exp[f"{mname}_ZeroMean_Init_AdaBN"] = ep_bug
        qual_exp[f"{mname}_AdaBN_Seq_Jitter64"] = ep_jit
        qual_exp[f"{mname}_SimPool_Partial_065"] = ep_s65
        qual_exp[f"{mname}_SimPool_CoDA_VP"] = ep_coda

        for meth, m in er.items():
            print(
                f"  [EXP 1.22] {meth:20s} | SSIM {m['ssim_a']:.3f}/{m['ssim_s']:.3f} "
                f"| CSD {m['csd_a']:.3f}/{m['csd_s']:.3f} | CNR {m['cnr_a']:.2f} "
                f"| RMSE {m['rmse_a']:.1f}% | Loc {m['loc_px_a']:.1f}px ({m['loc_mm_a']:.2f}mm)",
                flush=True,
            )

    out_json = os.path.join(OUT_DIR, "clean_unified_results.json")
    with open(out_json, "w") as f:
        json.dump(all_res, f, indent=2)
    np.savez_compressed(os.path.join(OUT_DIR, "clean_qual_sim_AR_1.22.npz"), **qual_sim122)
    np.savez_compressed(os.path.join(OUT_DIR, "clean_qual_exp_AR_1.22.npz"), **qual_exp)
    print(f"\nALL_CLEAN_UNIFIED_DONE in {(time.time() - t0) / 60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
