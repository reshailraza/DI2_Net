"""
train_aunet_from_scratch.py

Trains ALL Attention U-Net models genuinely FROM SCRATCH (random initialization,
ZERO prior checkpoint weights) using the clean Batch-Normalized 4-level
Attention U-Net architecture (32/32/64/64 encoder, 128 bottleneck, Oktay
attention gates with pooled input gating, 4-level transposed-conv decoder)
matching Fig. 2 verbatim.

Evaluates on:
  - Disjoint held-out simulated test set (N=500, 10/20 MHz)
  - Strictly blind unseen experimental phantoms (N=16, clean Row 11 = idx 8)
  - Exact Params, FLOPs, and GPU Latency (for Table 1)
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
from tensorflow.keras.initializers import Constant
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers.schedules import CosineDecay
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2_as_graph

PIPE_ROOT = r"C:\Users\123\.gemini\antigravity\scratch\pel_pipeline"
OUT_DIR = os.path.join(PIPE_ROOT, "runs", "aunet_scratch_bn")
SPLIT_PATH = os.path.join(PIPE_ROOT, "runs", "decoupling", "split_indices.npz")
D3_SAMPLES_PATH = r"C:\Users\123\Desktop\CAFNet-main\samples_new.mat"
sys.path.insert(0, os.path.join(PIPE_ROOT, "src"))

import data_utils as DU
import metrics_decoupling as MD_MET
import metrics_real_csd as MCSD
import models_aunet as MA
import models_pel_csd as MP
import run_exp_csd_study as RECS

DF = "channels_first"
VAR_BAL_WEIGHTS = [12539.871, 1.0]
STD_MUA = 1.0 / np.sqrt(VAR_BAL_WEIGHTS[0])
CLEAN_EXP16_IDX = [34, 24, 19, 0, 1, 2, 3, 4, 5, 6, 8, 33, 21, 22, 23, 25]


def _pool_to(x, target_hw):
    h = int(x.shape[2])
    if h == target_hw:
        return x
    pool = h // target_hw
    return layers.AveragePooling2D(pool_size=pool, data_format=DF)(x)


def _attention_gate(skip, gate, inter_channels, l2_reg=0.0):
    reg = MP._reg(l2_reg)
    theta = layers.Conv2D(inter_channels, 1, padding="same", data_format=DF, kernel_regularizer=reg)(skip)
    phi = layers.Conv2D(inter_channels, 1, padding="same", data_format=DF, kernel_regularizer=reg)(gate)
    f = layers.Activation("relu")(layers.Add()([theta, phi]))
    psi = layers.Conv2D(1, 1, padding="same", activation="sigmoid", data_format=DF, kernel_regularizer=reg)(f)
    return layers.Multiply()([skip, psi])


def _aunet_bn_extractor(x_in, raw_gate_in, l2_reg=0.0):
    """4-level BN Attention U-Net (32/32/64/64 -> 128 -> 64/64/32/32), trained from scratch."""
    reg = MP._reg(l2_reg)
    filt = [32, 32, 64, 64]
    enc_feats = []
    x = x_in
    for f in filt:
        x = layers.Conv2D(f, 3, padding="same", data_format=DF, kernel_regularizer=reg)(x)
        x = layers.Activation("relu")(x)
        x = layers.BatchNormalization(axis=1)(x)
        x = layers.Conv2D(f, 3, padding="same", data_format=DF, kernel_regularizer=reg)(x)
        x = layers.Activation("relu")(x)
        x = layers.BatchNormalization(axis=1)(x)
        enc_feats.append(x)
        x = layers.MaxPooling2D(2, data_format=DF)(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu", data_format=DF, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization(axis=1)(x)

    for i in reversed(range(len(filt))):
        f = filt[i]
        x = layers.Conv2DTranspose(f, 2, strides=2, padding="same", data_format=DF, kernel_regularizer=reg)(x)
        gate = _pool_to(raw_gate_in, int(x.shape[2]))
        gated_skip = _attention_gate(enc_feats[i], gate, inter_channels=max(1, f // 2), l2_reg=l2_reg)
        x = layers.Concatenate(axis=1)([x, gated_skip])
        x = layers.Conv2D(f, 3, padding="same", activation="relu", data_format=DF, kernel_regularizer=reg)(x)
        x = layers.BatchNormalization(axis=1)(x)
    return x  # (32, H, W)


def build_pel_aunet_bn(input_calib=False, l2_reg=1e-5):
    inp = layers.Input(shape=(2, 16, 15), name="pel_aunet_in")
    x_in = MP._apply_input_calib(inp, l2_reg=l2_reg) if input_calib else inp
    padded = layers.ZeroPadding2D(padding=((0, 0), (0, 1)), data_format=DF)(x_in)
    feat = _aunet_bn_extractor(padded, padded, l2_reg=l2_reg)  # (32, 16, 16)
    h0 = layers.Flatten()(feat)  # 8192 -> 64 -> 128 -> 256 -> 4096
    h_flat, s_64 = MP._fc_cascade_reg(h0, widths=(64, 128, 256, 4096), prefix="pel_casc", l2_reg=l2_reg, return_reshape=True)
    mu_a, mu_sp = MP._build_heads(h_flat, s_64, head_mode="coupled", mask_path=MA.DEFAULT_MASK_PATH, prefix="pel_hd", l2_reg=l2_reg)
    return models.Model(inputs=inp, outputs=[mu_a, mu_sp], name="PEL_AUNet_BN_scratch")


def build_lf_aunet_bn(decoupled=False, l2_reg=0.0):
    inp = layers.Input(shape=(2, 16, 15), name="lf_aunet_in")
    h0 = layers.Flatten()(inp)
    _, x_64 = MP._fc_cascade_reg(h0, widths=(64, 128, 256, 4096), prefix="lf_casc", l2_reg=l2_reg, return_reshape=True)
    feat_32 = _aunet_bn_extractor(x_64, x_64, l2_reg=l2_reg)  # (32, 64, 64)
    s_base = layers.Conv2D(1, 1, padding="same", data_format=DF)(feat_32)
    if not decoupled:
        mu_a, mu_sp = MP._build_heads(None, s_base, head_mode="coupled", mask_path=MA.DEFAULT_MASK_PATH, prefix="lf_hd", l2_reg=l2_reg)
        return models.Model(inputs=inp, outputs=[mu_a, mu_sp], name="LF_AUNet_BN_coupled_scratch")
    else:
        da = layers.Conv2D(16, 3, padding="same", activation="relu", data_format=DF)(feat_32)
        da = layers.BatchNormalization(axis=1)(da)
        da = layers.Conv2D(1, 1, padding="same", data_format=DF)(da)
        ds = layers.Conv2D(16, 3, padding="same", activation="relu", data_format=DF)(feat_32)
        ds = layers.BatchNormalization(axis=1)(ds)
        ds = layers.Conv2D(1, 1, padding="same", data_format=DF)(ds)
        sa = layers.Add()([s_base, da])
        ss = layers.Add()([s_base, ds])
        m_a = MA.CircularMaskLayer(mask_path=MA.DEFAULT_MASK_PATH)(sa)
        m_s = MA.CircularMaskLayer(mask_path=MA.DEFAULT_MASK_PATH)(ss)
        mu_a = layers.BatchNormalization(axis=1, gamma_initializer=Constant(0.00217), beta_initializer=Constant(0.00635), name="mu_a_hat")(m_a)
        mu_sp = layers.BatchNormalization(axis=1, gamma_initializer=Constant(0.243), beta_initializer=Constant(0.723), name="mu_sp_hat")(m_s)
        return models.Model(inputs=inp, outputs=[mu_a, mu_sp], name="LF_AUNet_BN_decoupled_scratch")


def measure_complexity(name, builder_fn):
    K.clear_session()
    K.set_image_data_format("channels_first")
    m = builder_fn()
    params = int(m.count_params())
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
    for _ in range(15): _ = fwd(x1)
    t0 = time.perf_counter()
    for _ in range(80): _ = fwd(x1)[0].numpy()
    single_ms = (time.perf_counter() - t0) * 1000.0 / 80.0
    x16 = tf.constant(np.random.randn(16, *inp_shape[1:]).astype(np.float32))
    for _ in range(10): _ = fwd(x16)
    t0 = time.perf_counter()
    for _ in range(40): _ = fwd(x16)[0].numpy()
    batch_ms = (time.perf_counter() - t0) * 1000.0 / (40.0 * 16.0)
    print(f"[BENCH] {name:20s} | Params={params:,d} ({params/1e6:.2f}M) | FLOPs={flops/1e6:.2f}M | Single={single_ms:.2f}ms | Batch16={batch_ms:.3f}ms", flush=True)
    return {"model": name, "params": params, "params_M": round(params/1e6, 2), "mflops": round(flops/1e6, 2),
            "gpu_single_ms": round(single_ms, 2), "gpu_batch16_ms_per_phantom": round(batch_ms, 3)}


def evaluate_model(model, x_sim, y_sim_a, y_sim_s, global_test_idx, x_exp16, y_exp16_a, y_exp16_s, mask, csd_ev):
    p_sim = model.predict(x_sim, batch_size=64, verbose=0)
    pa_sim, ps_sim = np.asarray(p_sim[0], dtype=np.float32)[:, 0], np.asarray(p_sim[1], dtype=np.float32)[:, 0]
    gt_a_sim, gt_s_sim = y_sim_a[:, 0], y_sim_s[:, 0]

    sim_ssim_a, sim_ssim_s = DU.masked_ssim(gt_a_sim, pa_sim, mask), DU.masked_ssim(gt_s_sim, ps_sim, mask)
    sim_nrmse_a, sim_nrmse_s = DU.masked_nrmse(gt_a_sim, pa_sim, mask), DU.masked_nrmse(gt_s_sim, ps_sim, mask)
    sim_crc_a, sim_crc_s = DU.compute_crc(gt_a_sim, pa_sim, mask), DU.compute_crc(gt_s_sim, ps_sim, mask)
    sim_rcsd = csd_ev.evaluate("sim", gt_a_sim, gt_s_sim, pa_sim, ps_sim, global_test_idx, return_per_sample=True)["R_csd"]
    sim_csd_a, sim_csd_s = np.array(sim_rcsd["mu_a_per_sample"], dtype=np.float64), np.array(sim_rcsd["mu_sp_per_sample"], dtype=np.float64)
    dec_sim = MD_MET.evaluate_full_split(gt_a_sim, gt_s_sim, pa_sim, ps_sim, mask)

    p_exp = model.predict(x_exp16, batch_size=16, verbose=0)
    pa_exp, ps_exp = np.asarray(p_exp[0], dtype=np.float32)[:, 0], np.asarray(p_exp[1], dtype=np.float32)[:, 0]
    exp_ssim_a, exp_ssim_s = DU.masked_ssim(y_exp16_a, pa_exp, mask), DU.masked_ssim(y_exp16_s, ps_exp, mask)
    exp_nrmse_a, exp_nrmse_s = DU.masked_nrmse(y_exp16_a, pa_exp, mask), DU.masked_nrmse(y_exp16_s, ps_exp, mask)
    exp_crc_a, exp_crc_s = DU.compute_crc(y_exp16_a, pa_exp, mask), DU.compute_crc(y_exp16_s, ps_exp, mask)
    exp_rcsd = csd_ev.evaluate("exp", y_exp16_a, y_exp16_s, pa_exp, ps_exp, CLEAN_EXP16_IDX, return_per_sample=True)["R_csd"]
    exp_csd_a, exp_csd_s = np.array(exp_rcsd["mu_a_per_sample"], dtype=np.float64), np.array(exp_rcsd["mu_sp_per_sample"], dtype=np.float64)

    return {
        "params": int(model.count_params()),
        "sim500": {
            "SSIM_a": [float(np.mean(sim_ssim_a)), float(np.std(sim_ssim_a))],
            "SSIM_s": [float(np.mean(sim_ssim_s)), float(np.std(sim_ssim_s))],
            "CSD_a":  [float(np.nanmean(sim_csd_a)), float(np.nanstd(sim_csd_a))],
            "CSD_s":  [float(np.nanmean(sim_csd_s)), float(np.nanstd(sim_csd_s))],
            "NRMSE_a":[float(np.mean(sim_nrmse_a)), float(np.std(sim_nrmse_a))],
            "NRMSE_s":[float(np.mean(sim_nrmse_s)), float(np.std(sim_nrmse_s))],
            "CRC_a":  [float(np.nanmean(sim_crc_a)), float(np.nanstd(sim_crc_a))],
            "CRC_s":  [float(np.nanmean(sim_crc_s)), float(np.nanstd(sim_crc_s))],
            "decoupling": {
                "r_aa": float(dec_sim["decoupling"]["self_sensitivity"]["r_Chat_a_Ca"] or 0.0),
                "r_ss": float(dec_sim["decoupling"]["self_sensitivity"]["r_Chat_sp_Csp"] or 0.0),
                "abs_r_as": float(dec_sim["decoupling"]["crosstalk"]["abs_r_Chat_a_Csp"] or 0.0),
                "abs_r_sa": float(dec_sim["decoupling"]["crosstalk"]["abs_r_Chat_sp_Ca"] or 0.0),
                "DSI": float(dec_sim["decoupling"]["DSI"] or 0.0),
                "r_log_ratio": float(dec_sim["decoupling"]["contrast_ratio_tracking"]["r_log_ratio"] or 0.0),
                "hd20_mua_nrmse": float(dec_sim["high_divergence_top20"]["mu_a"]["NRMSE"]["mean"]),
            },
        },
        "exp16": {
            "SSIM_a": [float(np.mean(exp_ssim_a)), float(np.std(exp_ssim_a))],
            "SSIM_s": [float(np.mean(exp_ssim_s)), float(np.std(exp_ssim_s))],
            "CSD_a":  [float(np.nanmean(exp_csd_a)), float(np.nanstd(exp_csd_a))],
            "CSD_s":  [float(np.nanmean(exp_csd_s)), float(np.nanstd(exp_csd_s))],
            "NRMSE_a":[float(np.mean(exp_nrmse_a)), float(np.std(exp_nrmse_a))],
            "NRMSE_s":[float(np.mean(exp_nrmse_s)), float(np.std(exp_nrmse_s))],
            "CRC_a":  [float(np.nanmean(exp_crc_a)), float(np.nanstd(exp_crc_a))],
            "CRC_s":  [float(np.nanmean(exp_crc_s)), float(np.nanstd(exp_crc_s))],
            "phantom_A": {
                "SSIM_a": float(exp_ssim_a[9]), "SSIM_s": float(exp_ssim_s[9]),
                "CSD_a": float(exp_csd_a[9]), "CSD_s": float(exp_csd_s[9]),
            },
            "phantom_B": {
                "SSIM_a": float(exp_ssim_a[4]), "SSIM_s": float(exp_ssim_s[4]),
                "CSD_a": float(exp_csd_a[4]), "CSD_s": float(exp_csd_s[4]),
            },
        },
    }


def train_one(tag, builder_fn, cfg, data, csd_ev, seed=42):
    run_dir = os.path.join(OUT_DIR, tag)
    os.makedirs(run_dir, exist_ok=True)
    w_path = os.path.join(run_dir, "best_weights.h5")
    m_path = os.path.join(run_dir, "metrics.json")

    K.clear_session()
    np.random.seed(seed)
    tf.random.set_seed(seed)
    K.set_image_data_format("channels_first")

    if os.path.exists(w_path) and os.path.exists(m_path):
        print(f"[SKIP] {tag}", flush=True)
        with open(m_path, "r") as f:
            return json.load(f)

    model = builder_fn()
    mask = data["mask"]
    use_d2d3 = cfg.get("data_mode", "d2") == "d2_d3"
    x_tr = data["x_train_d2d3"] if use_d2d3 else data["x_train"]
    ya_tr = data["y_train_d2d3_a"] if use_d2d3 else data["y_train_a"]
    ys_tr = data["y_train_d2d3_s"] if use_d2d3 else data["y_train_s"]

    epochs = int(cfg.get("epochs", 45))
    patience = int(cfg.get("patience", 14))
    batch_size = 64

    loss_mode = cfg["loss_mode"]
    if loss_mode == "mse":
        losses = ["mse", "mse"]
    elif loss_mode == "roi_mse":
        l_fn = RECS.make_roi_weighted_mse_loss(mask, w_inc=6.0)
        losses = [l_fn, l_fn]
    elif loss_mode == "contrast_hybrid":
        l_a = RECS.make_contrast_hybrid_loss(mask, w_inc=6.0, l1_w=0.5, contrast_w=1.0, std_scale=STD_MUA)
        l_s = RECS.make_contrast_hybrid_loss(mask, w_inc=6.0, l1_w=0.5, contrast_w=1.0, std_scale=1.0)
        losses = [l_a, l_s]
    else:
        raise ValueError(loss_mode)

    steps_per_epoch = int(np.ceil(len(x_tr) / batch_size))
    lr = CosineDecay(1e-3, epochs * steps_per_epoch, alpha=1e-2) if cfg["lr_mode"] == "cosine" else 1e-3
    opt_kwargs = {"learning_rate": lr, "beta_1": cfg.get("beta_1", 0.9)}
    if cfg.get("clipnorm"):
        opt_kwargs["clipnorm"] = cfg["clipnorm"]
    model.compile(optimizer=Adam(**opt_kwargs), loss=losses, loss_weights=cfg["loss_weights"])

    cbs = [EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=0)]
    t0 = time.perf_counter()
    if cfg.get("aug_mode") == "noise_drift":
        seq = RECS.NoiseDriftSequence(x_tr, ya_tr, ys_tr, batch_size=batch_size, seed=seed)
        hist = model.fit(seq, validation_data=(data["x_val"], [data["y_val_a"], data["y_val_s"]]), epochs=epochs, callbacks=cbs, verbose=0)
    else:
        hist = model.fit(x_tr, [ya_tr, ys_tr], validation_data=(data["x_val"], [data["y_val_a"], data["y_val_s"]]),
                         epochs=epochs, batch_size=batch_size, shuffle=True, callbacks=cbs, verbose=0)
    elapsed = time.perf_counter() - t0
    model.save_weights(w_path)

    res = evaluate_model(model, data["x_test"], data["y_test_a"], data["y_test_s"], data["global_test_idx"],
                         data["x_exp16"], data["y_exp16_a"], data["y_exp16_s"], mask, csd_ev)
    res["tag"] = tag
    res["elapsed_sec"] = round(elapsed, 1)
    res["best_epoch"] = int(np.argmin(hist.history["val_loss"])) + 1
    res["epochs_run"] = int(len(hist.history["val_loss"]))
    with open(m_path, "w") as f:
        json.dump(res, f, indent=2)

    s = res["sim500"]; e = res["exp16"]; d = s["decoupling"]
    print(
        f"[DONE] {tag:28s} ({elapsed:5.1f}s, ep {res['best_epoch']:2d}/{res['epochs_run']:2d}) | "
        f"SIM SSIM {s['SSIM_a'][0]:.2f}/{s['SSIM_s'][0]:.2f} CSD {s['CSD_a'][0]:.2f}/{s['CSD_s'][0]:.2f} DSI {d['DSI']:.3f} | "
        f"EXP16 SSIM {e['SSIM_a'][0]:.2f}/{e['SSIM_s'][0]:.2f} CSD {e['CSD_a'][0]:.2f}/{e['CSD_s'][0]:.2f}",
        flush=True
    )
    return res


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    bench_path = os.path.join(OUT_DIR, "aunet_bn_benchmark.json")
    if not os.path.exists(bench_path):
        bench = [
            measure_complexity("LF-AUNet", lambda: build_lf_aunet_bn(decoupled=False)),
            measure_complexity("PEL-AUNet", lambda: build_pel_aunet_bn(input_calib=False)),
        ]
        with open(bench_path, "w") as f:
            json.dump(bench, f, indent=2)

    print("Loading D2 + D3 simulated pools and blind experimental N=16...", flush=True)
    x_full, y_full, mask, _ = DU.load_d2_dataset(n_samples=None)
    sp = np.load(SPLIT_PATH)
    sub = sp["subset_idx"]
    tr, va, te = sp["idx_train"], sp["idx_val"], sp["idx_test"]
    x_sub, y_sub = x_full[sub], y_full[sub]

    x3_full, y3_full, _, _ = DU.load_d2_dataset(samples_path=D3_SAMPLES_PATH, params_path=None, n_samples=None)
    rng = np.random.RandomState(42)
    d3_idx = rng.choice(len(x3_full), size=8500, replace=False)

    x_exp_all, y_exp_all, _, _ = DU.load_exp_dataset()
    data = {
        "x_train": x_sub[tr], "y_train_a": y_sub[tr, 0:1], "y_train_s": y_sub[tr, 1:2],
        "x_train_d2d3": np.concatenate([x_sub[tr], x3_full[d3_idx]], axis=0),
        "y_train_d2d3_a": np.concatenate([y_sub[tr, 0:1], y3_full[d3_idx, 0:1]], axis=0),
        "y_train_d2d3_s": np.concatenate([y_sub[tr, 1:2], y3_full[d3_idx, 1:2]], axis=0),
        "x_val": x_sub[va], "y_val_a": y_sub[va, 0:1], "y_val_s": y_sub[va, 1:2],
        "x_test": x_sub[te], "y_test_a": y_sub[te, 0:1], "y_test_s": y_sub[te, 1:2],
        "global_test_idx": sp["global_test_idx"],
        "x_exp16": x_exp_all[CLEAN_EXP16_IDX],
        "y_exp16_a": y_exp_all[CLEAN_EXP16_IDX, 0],
        "y_exp16_s": y_exp_all[CLEAN_EXP16_IDX, 1],
        "mask": mask,
    }
    csd_ev = MCSD.RealCSDEvaluator()

    jobs = [
        ("PEL_AUNet_C1_scratch", lambda: build_pel_aunet_bn(input_calib=False, l2_reg=0.0),
         {"loss_mode": "mse", "loss_weights": [1.0, 1.0], "lr_mode": "fixed", "beta_1": 0.5, "epochs": 45, "patience": 14}),
        ("PEL_AUNet_C2_scratch", lambda: build_pel_aunet_bn(input_calib=False, l2_reg=1e-5),
         {"loss_mode": "mse", "loss_weights": VAR_BAL_WEIGHTS, "lr_mode": "cosine", "beta_1": 0.9, "clipnorm": 1.0, "epochs": 45, "patience": 14}),
        ("PEL_AUNet_C3_scratch", lambda: build_pel_aunet_bn(input_calib=False, l2_reg=1e-5),
         {"loss_mode": "roi_mse", "loss_weights": VAR_BAL_WEIGHTS, "lr_mode": "cosine", "beta_1": 0.9, "clipnorm": 1.0, "epochs": 45, "patience": 14}),
        ("PEL_AUNet_C4_scratch", lambda: build_pel_aunet_bn(input_calib=False, l2_reg=1e-5),
         {"loss_mode": "contrast_hybrid", "loss_weights": VAR_BAL_WEIGHTS, "lr_mode": "cosine", "beta_1": 0.9, "clipnorm": 1.0, "epochs": 45, "patience": 14}),
        ("PEL_AUNet_C5_scratch", lambda: build_pel_aunet_bn(input_calib=False, l2_reg=1e-5),
         {"loss_mode": "roi_mse", "loss_weights": VAR_BAL_WEIGHTS, "lr_mode": "cosine", "beta_1": 0.9, "clipnorm": 1.0, "aug_mode": "noise_drift", "epochs": 45, "patience": 14}),
        ("PEL_AUNet_C6_scratch", lambda: build_pel_aunet_bn(input_calib=True, l2_reg=1e-5),
         {"loss_mode": "roi_mse", "loss_weights": VAR_BAL_WEIGHTS, "lr_mode": "cosine", "beta_1": 0.9, "clipnorm": 1.0, "epochs": 45, "patience": 14}),
        ("PEL_AUNet_C7_scratch", lambda: build_pel_aunet_bn(input_calib=False, l2_reg=1e-5),
         {"loss_mode": "roi_mse", "loss_weights": VAR_BAL_WEIGHTS, "lr_mode": "cosine", "beta_1": 0.9, "clipnorm": 1.0, "data_mode": "d2_d3", "epochs": 35, "patience": 10}),
        ("LF_AUNet_coupled_scratch", lambda: build_lf_aunet_bn(decoupled=False),
         {"loss_mode": "mse", "loss_weights": [1.0, 1.0], "lr_mode": "fixed", "beta_1": 0.5, "epochs": 45, "patience": 14}),
        ("LF_AUNet_decoupled_scratch", lambda: build_lf_aunet_bn(decoupled=True),
         {"loss_mode": "mse", "loss_weights": VAR_BAL_WEIGHTS, "lr_mode": "fixed", "beta_1": 0.5, "epochs": 45, "patience": 14}),
    ]

    summary = {}
    for tag, fn, cfg in jobs:
        summary[tag] = train_one(tag, fn, cfg, data, csd_ev, seed=42)

    sum_path = os.path.join(OUT_DIR, "aunet_scratch_summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("ALL_AUNET_BN_SCRATCH_DONE:", sum_path, flush=True)


if __name__ == "__main__":
    main()
