"""
decoupling_pipeline.py

End-to-end [T4] training, inference, and quantitative evaluation pipeline
comparing Coupled Baseline vs Decoupled Dual-Branch architectures across
all 4 parameter-matched backbones (8 models total):
  1. PEL_AUNet_decoupled
  2. LF_AUNet_decoupled
  3. ResNet50_PEL_decoupled
  4. ResNet50_LF_decoupled
  5. PEL_AUNet_coupled
  6. LF_AUNet_coupled
  7. ResNet50_PEL_coupled
  8. ResNet50_LF_coupled

Strictly enforces:
  - Exact manuscript split (8500 / 1000 / 500, seed=19, rs_test=1, rs_val=2)
  - Zero data leakage (test set and experimental phantoms never used in training
    or checkpoint selection)
  - Fixed seed 42 per model build & fit
  - Adam(lr=1e-3, beta_1=0.5), batch_size=64, epochs=50
  - Variance-balanced MSE [12540.916, 1.0] for Decoupled models;
    unweighted MSE [1.0, 1.0] for Coupled baselines
  - Resumable per-model execution (--models, --overwrite, --epochs)
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adam

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_utils import load_d2_splits, load_exp_dataset
from metrics_decoupling import evaluate_experimental_16, evaluate_full_split
from models_decoupled import (
    ALL_T4_BUILDERS,
    MODEL_METADATA,
)

DEFAULT_PROJECT_ROOT = r"C:\Users\123\.gemini\antigravity\scratch\pel_pipeline"
DEFAULT_OUT_DIR = os.path.join(DEFAULT_PROJECT_ROOT, "runs", "decoupling")


def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
    return [g.name for g in gpus]


def set_all_seeds(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _count_model_params(model):
    total = int(model.count_params())
    trainable = int(sum(K.count_params(w) for w in model.trainable_weights))
    non_trainable = int(sum(K.count_params(w) for w in model.non_trainable_weights))
    return total, trainable, non_trainable


def _save_split_indices(splits, out_dir):
    split_path = os.path.join(out_dir, "split_indices.npz")
    np.savez(
        split_path,
        subset_idx=splits["subset_idx"],
        idx_train=splits["train_idx"],
        idx_val=splits["val_idx"],
        idx_test=splits["test_idx"],
        global_train_idx=splits["global_train_idx"],
        global_val_idx=splits["global_val_idx"],
        global_test_idx=splits["global_test_idx"],
    )
    return split_path


def _verify_split_disjoint(splits):
    tr = set(splits["global_train_idx"].tolist())
    va = set(splits["global_val_idx"].tolist())
    te = set(splits["global_test_idx"].tolist())
    assert len(tr) + len(va) + len(te) == 10000, f"Expected 10000 total, got {len(tr)+len(va)+len(te)}"
    assert len(te) == 500, f"Expected 500 test, got {len(te)}"
    assert abs(len(tr) - 8500) <= 1 and abs(len(va) - 1000) <= 1, f"Unexpected split sizes: {len(tr)}/{len(va)}/{len(te)}"
    assert len(tr & va) == 0, "Train/val overlap detected!"
    assert len(tr & te) == 0, "Train/test overlap detected!"
    assert len(va & te) == 0, "Val/test overlap detected!"
    print(f"[SPLIT] Disjoint sizes: train={len(tr)}, val={len(va)}, test={len(te)}", flush=True)


def _fmt_float(val, ndigits=4):
    if val is None or not np.isfinite(val):
        return "nan"
    return f"{val:.{ndigits}f}"


def train_and_evaluate_one(
    model_name,
    data,
    exp_data,
    out_dir,
    epochs=50,
    batch_size=64,
    lr=1e-3,
    beta_1=0.5,
    seed=42,
    overwrite=False,
):
    model_dir = os.path.join(out_dir, model_name)
    weights_path = os.path.join(model_dir, "best_weights.h5")
    history_path = os.path.join(model_dir, "history.json")
    metrics_path = os.path.join(model_dir, "metrics.json")
    sim_pred_path = os.path.join(model_dir, "sim_test_predictions.npz")
    exp_pred_path = os.path.join(model_dir, "exp_predictions.npz")

    if (not overwrite) and os.path.exists(metrics_path) and os.path.exists(weights_path):
        print(f"[SKIP] {model_name}: already completed ({metrics_path})")
        with open(metrics_path, "r") as f:
            return json.load(f)

    os.makedirs(model_dir, exist_ok=True)
    K.clear_session()
    K.set_image_data_format("channels_first")
    set_all_seeds(seed)

    meta = MODEL_METADATA[model_name]
    loss_weights = [float(w) for w in meta["loss_weights"]]
    builder = ALL_T4_BUILDERS[model_name]

    print(f"\n{'='*72}")
    print(f"[START] {model_name} | family={meta['family']} | mode={meta['mode']}")
    print(f"        epochs={epochs}, batch_size={batch_size}, lr={lr}, beta_1={beta_1}, seed={seed}")
    print(f"        loss=mse, loss_weights={loss_weights}")
    print(f"{'='*72}", flush=True)

    t0 = time.time()
    model = builder()
    total_p, train_p, nontrain_p = _count_model_params(model)
    print(f"[PARAMS] total={total_p:,} | trainable={train_p:,} | non_trainable={nontrain_p:,}", flush=True)

    optimizer = Adam(learning_rate=lr, beta_1=beta_1)
    model.compile(optimizer=optimizer, loss="mse", loss_weights=loss_weights)

    x_train, y_train = data["x_train"], data["y_train"]
    x_val, y_val = data["x_val"], data["y_val"]
    x_test, y_test = data["x_test"], data["y_test"]
    mask = data["mask"]

    y_train_list = [y_train[:, 0:1, :, :], y_train[:, 1:2, :, :]]
    y_val_list = [y_val[:, 0:1, :, :], y_val[:, 1:2, :, :]]

    ckpt = ModelCheckpoint(
        filepath=weights_path,
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_weights_only=True,
        verbose=0,
    )

    hist = model.fit(
        x_train,
        y_train_list,
        validation_data=(x_val, y_val_list),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[ckpt],
        verbose=2,
    )
    train_seconds = float(time.time() - t0)

    # Record history
    hist_dict = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    val_losses = hist_dict["val_loss"]
    best_epoch_idx = int(np.argmin(val_losses))
    best_val_loss = float(val_losses[best_epoch_idx])
    history_payload = {
        "model_name": model_name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "beta_1": beta_1,
        "loss": "mse",
        "loss_weights": loss_weights,
        "best_epoch": best_epoch_idx + 1,
        "best_val_loss": best_val_loss,
        "final_val_loss": float(val_losses[-1]),
        "training_seconds": train_seconds,
        "history": hist_dict,
    }
    with open(history_path, "w") as f:
        json.dump(history_payload, f, indent=2)

    # Reload best checkpoint strictly for held-out test & experimental inference
    model.load_weights(weights_path)

    pred_sim_a, pred_sim_s = model.predict(x_test, batch_size=batch_size, verbose=0)
    pred_sim_a = pred_sim_a[:, 0, :, :].astype(np.float32)
    pred_sim_s = pred_sim_s[:, 0, :, :].astype(np.float32)
    np.savez(sim_pred_path, pred_mua=pred_sim_a, pred_musp=pred_sim_s)

    x_exp_16, y_exp_16 = exp_data["x_exp_16"], exp_data["y_exp_16"]
    pred_exp_a, pred_exp_s = model.predict(x_exp_16, batch_size=16, verbose=0)
    pred_exp_a = pred_exp_a[:, 0, :, :].astype(np.float32)
    pred_exp_s = pred_exp_s[:, 0, :, :].astype(np.float32)
    np.savez(exp_pred_path, pred_mua=pred_exp_a, pred_musp=pred_exp_s)

    # Evaluate sim test (N=500) + high-divergence top 20% + experimental (N=16)
    sim_eval = evaluate_full_split(
        y_test[:, 0, :, :], y_test[:, 1, :, :],
        pred_sim_a, pred_sim_s, mask, include_high_div=True,
    )
    exp_eval = evaluate_experimental_16(
        y_exp_16[:, 0, :, :], y_exp_16[:, 1, :, :],
        pred_exp_a, pred_exp_s, mask,
    )

    metrics_payload = {
        "model_name": model_name,
        "family": meta["family"],
        "mode": meta["mode"],
        "params": {
            "total": total_p,
            "trainable": train_p,
            "non_trainable": nontrain_p,
        },
        "training": {
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "beta_1": beta_1,
            "loss": "mse",
            "loss_weights": loss_weights,
            "best_epoch": best_epoch_idx + 1,
            "best_val_loss": best_val_loss,
            "training_seconds": train_seconds,
        },
        "artifacts": {
            "best_weights": weights_path,
            "history": history_path,
            "sim_test_predictions": sim_pred_path,
            "exp_predictions": exp_pred_path,
        },
        "sim_test_nan_inf": {
            "pred_mua_nan": int(np.isnan(pred_sim_a).sum()),
            "pred_mua_inf": int(np.isinf(pred_sim_a).sum()),
            "pred_musp_nan": int(np.isnan(pred_sim_s).sum()),
            "pred_musp_inf": int(np.isinf(pred_sim_s).sum()),
        },
        "sim_test": sim_eval,
        "experimental_16": exp_eval,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics_payload, f, indent=2)

    dec = sim_eval["decoupling"]
    p11 = exp_eval["phantom_11"]
    print(
        f"[DONE] {model_name} | {train_seconds:.1f}s | best_ep={best_epoch_idx+1} | "
        f"val_loss={best_val_loss:.6f} | "
        f"mu_a SSIM={_fmt_float(sim_eval['mu_a']['SSIM']['mean'])} NRMSE={_fmt_float(sim_eval['mu_a']['NRMSE']['mean'])} CRC={_fmt_float(sim_eval['mu_a']['CRC']['mean'])} | "
        f"mu_sp SSIM={_fmt_float(sim_eval['mu_sp']['SSIM']['mean'])} NRMSE={_fmt_float(sim_eval['mu_sp']['NRMSE']['mean'])} CRC={_fmt_float(sim_eval['mu_sp']['CRC']['mean'])} | "
        f"DSI={_fmt_float(dec['DSI'])} r_log={_fmt_float(dec['contrast_ratio_tracking']['r_log_ratio'])} | "
        f"P11 Ca={_fmt_float(p11['C_a_pred'],2)} Csp={_fmt_float(p11['C_sp_pred'],2)}",
        flush=True,
    )
    del model
    K.clear_session()
    return metrics_payload


def aggregate_summary(out_dir):
    summary = {}
    for name in ALL_T4_BUILDERS.keys():
        mp = os.path.join(out_dir, name, "metrics.json")
        if os.path.exists(mp):
            with open(mp, "r") as f:
                summary[name] = json.load(f)
    out_path = os.path.join(out_dir, "summary_all_models.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    return out_path, summary


def main():
    parser = argparse.ArgumentParser(description="PEL/LF Optical Property Decoupling Pipeline [T4]")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(ALL_T4_BUILDERS.keys()),
        choices=list(ALL_T4_BUILDERS.keys()),
        help="Models to train & evaluate (default: all 8).",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    gpus = configure_gpu()
    print(f"[GPU] {gpus}", flush=True)
    print(f"[LOAD] Loading D2 simulated dataset (exact 8500/1000/500 split)...", flush=True)
    data = load_d2_splits(
        total_samples=10000,
        train_frac=0.85,
        val_frac=0.10,
        test_frac=0.05,
        seed=19,
        rs_test=1,
        rs_val=2,
    )
    _verify_split_disjoint(data["splits"])
    split_path = _save_split_indices(data["splits"], args.out_dir)
    print(f"[SPLIT] Verified disjoint 8500/1000/500 split saved to {split_path}", flush=True)

    print(f"[LOAD] Loading experimental dataset (16 Table A1 phantoms)...", flush=True)
    x_exp_all, y_exp_all, _, selected_idx = load_exp_dataset()
    exp_data = {
        "x_exp_16": x_exp_all[selected_idx],
        "y_exp_16": y_exp_all[selected_idx],
        "selected_idx": selected_idx,
    }
    print(f"[EXP] x_exp_16={exp_data['x_exp_16'].shape}, y_exp_16={exp_data['y_exp_16'].shape}", flush=True)

    for model_name in args.models:
        train_and_evaluate_one(
            model_name=model_name,
            data=data,
            exp_data=exp_data,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            beta_1=args.beta1,
            seed=args.seed,
            overwrite=args.overwrite,
        )

    out_path, summary = aggregate_summary(args.out_dir)
    print(f"\n[SUMMARY] Aggregated {len(summary)}/8 models -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
