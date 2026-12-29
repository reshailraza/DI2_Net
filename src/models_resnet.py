"""
models_resnet.py

Implements molded ImageNet-pretrained ResNet50_PEL and ResNet50_LF matching the
exact parameter counts of PEL_AUNet (3,035,216) and LF_AUNet (3,049,549) while
transferring 100% verbatim ImageNet pretrained weights across Stages 1-3
(conv1_relu .. conv3_block4_out: 48 weighted layers, 1,460,096 parameters).

Paradigms (per Manuscript_PEL.tex Eq. 1):
  - ResNet50_PEL:
      Input (2, 16, 15) -> ZeroPadding2D (2, 16, 16)
      -> UpSampling2D(4, bilinear) (2, 64, 64)
      -> 1x1 Conv2D(3) (3, 64, 64) -> Permute((2,3,1))
      -> ImageNet ResNet50 encoder (truncated at conv3_block4_out -> 8x8x512)
      -> Permute((3,1,2)) -> 3-stage transposed-conv skip decoder -> (1, 64, 64)
      -> Flatten(4096) -> FC cascade (64, 128, 256, 4096) -> Reshape((1, 64, 64))
      -> two masked, independently BN'd heads [mu_a_hat, mu_sp_hat].
  - ResNet50_LF:
      Input (2, 16, 15) -> Flatten(480)
      -> FC cascade (64, 128, 256, 4096) -> Reshape((1, 64, 64))
      -> 1x1 Conv2D(3) (3, 64, 64) -> Permute((2,3,1))
      -> ImageNet ResNet50 encoder (truncated at conv3_block4_out -> 8x8x512)
      -> Permute((3,1,2)) -> 3-stage transposed-conv skip decoder -> (1, 64, 64)
      -> two masked, independently BN'd heads [mu_a_hat, mu_sp_hat].

Every layer in both models is a standard active Keras layer connected to the
forward pass and receiving non-zero gradients (zero dummy/unused weights).
"""
import numpy as np
from tensorflow.keras import backend as K
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50

from models_aunet import (
    CASCADE_WIDTHS_DEFAULT,
    DEFAULT_MASK_PATH,
    CircularMaskLayer,
    fc_cascade,
    masked_heads,
)

# Exact target parameter counts from audited [T2]
TARGET_PEL_TOTAL_PARAMS = 3035216
TARGET_LF_TOTAL_PARAMS = 3049549

# Baseline Run 1: Full 5-stage ResNet50 + manuscript 5-stage FEB skip decoder
BASELINE_FULL_CFG = {
    "mode": "full5",
    "enc_stage": "conv5_block3_out",
    "dec_filters": (256, 128, 64, 32, 16),
    "skip_projs": None,
    "use_bn": True,
}

# Run 2: Truncated 3-stage ResNet50 (conv3_block4_out) + initial compact decoder
RUN2_INIT_CFG = {
    "mode": "trunc3",
    "enc_stage": "conv3_block4_out",
    "dec_filters": (64, 32, 16),
    "skip_projs": (32, 16),
    "use_bn": True,
}

# Final matched configs (Run 3): exact analytical parity with [T2] targets
#   PEL: 2,834,513 (fixed) + 200,703 (decoder) = 3,035,216 (delta = 0)
FINAL_PEL_CFG = {
    "mode": "trunc3",
    "enc_stage": "conv3_block4_out",
    "dec_filters": (58, 31, 16),
    "skip_projs": (33, 15),
    "use_bn": True,
}

#   LF:  2,603,086 (fixed) + 446,463 (decoder) = 3,049,549 (delta = 0)
FINAL_LF_CFG = {
    "mode": "trunc3",
    "enc_stage": "conv3_block4_out",
    "dec_filters": (106, 51, 27),
    "skip_projs": (47, 25),
    "use_bn": True,
}


def _feb_cf(x, filters, prefix):
    """Feature extraction block (channels_first): 2x (Conv2D 3x3 -> BN -> ReLU)."""
    for k in (1, 2):
        x = layers.Conv2D(
            filters, 3, padding="same", data_format="channels_first", name=f"{prefix}_c{k}"
        )(x)
        x = layers.BatchNormalization(axis=1, name=f"{prefix}_bn{k}")(x)
        x = layers.Activation("relu", name=f"{prefix}_relu{k}")(x)
    return x


def _build_resnet50_backbone(input_shape_cl=(64, 64, 3), weights="imagenet"):
    """Instantiate Keras ResNet50 under channels_last and immediately restore
    global image_data_format back to its prior value (channels_first)."""
    prev_fmt = K.image_data_format()
    try:
        K.set_image_data_format("channels_last")
        base = ResNet50(include_top=False, weights=weights, input_shape=input_shape_cl)
    finally:
        K.set_image_data_format(prev_fmt)
    return base


def _resnet_extractor(x_64x64_cf, cfg, weights="imagenet", prefix="resnet"):
    """Maps channels_first (B, C, 64, 64) -> (B, 1, 64, 64) using ImageNet ResNet50
    encoder + skip decoder specified by `cfg`."""
    x3 = layers.Conv2D(
        3, 1, padding="same", data_format="channels_first", name=f"{prefix}_in_proj_3ch"
    )(x_64x64_cf)
    x3_cl = layers.Permute((2, 3, 1), name=f"{prefix}_cf_to_cl")(x3)

    base = _build_resnet50_backbone(input_shape_cl=(64, 64, 3), weights=weights)
    mode = cfg["mode"]

    if mode == "full5":
        stage_names = [
            "conv2_block3_out",  # 16x16x256
            "conv3_block4_out",  # 8x8x512
            "conv4_block6_out",  # 4x4x1024
            "conv5_block3_out",  # 2x2x2048
        ]
        enc_model = models.Model(
            base.input,
            [base.get_layer(n).output for n in stage_names],
            name=f"{prefix}_resnet50_enc",
        )
        skips_cl = enc_model(x3_cl)
        skips_cf = [
            layers.Permute((3, 1, 2), name=f"{prefix}_skip{i}_cl_to_cf")(s)
            for i, s in enumerate(skips_cl)
        ]
        x = skips_cf[-1]  # (2048, 2, 2)
        skip_idx = [2, 1, 0, None, None]
        for i, f in enumerate(cfg["dec_filters"]):
            x = layers.Conv2DTranspose(
                f, 2, strides=2, padding="same",
                data_format="channels_first", name=f"{prefix}_dec{i}_up",
            )(x)
            if skip_idx[i] is not None:
                skip = skips_cf[skip_idx[i]]
                x = layers.Concatenate(axis=1, name=f"{prefix}_dec{i}_concat")([x, skip])
            x = _feb_cf(x, f, prefix=f"{prefix}_dec{i}_feb")
        out = layers.Conv2D(
            1, 1, padding="same", data_format="channels_first", name=f"{prefix}_out_proj_1ch"
        )(x)
        return out

    elif mode == "trunc3":
        stage_names = [
            "conv1_relu",        # 32x32x64
            "conv2_block3_out",  # 16x16x256
            "conv3_block4_out",  # 8x8x512
        ]
        enc_model = models.Model(
            base.input,
            [base.get_layer(n).output for n in stage_names],
            name=f"{prefix}_resnet50_enc",
        )
        s1_cl, s2_cl, s3_cl = enc_model(x3_cl)
        s1 = layers.Permute((3, 1, 2), name=f"{prefix}_s1_cl_to_cf")(s1_cl)  # (64, 32, 32)
        s2 = layers.Permute((3, 1, 2), name=f"{prefix}_s2_cl_to_cf")(s2_cl)  # (256, 16, 16)
        x = layers.Permute((3, 1, 2), name=f"{prefix}_s3_cl_to_cf")(s3_cl)   # (512, 8, 8)

        f0, f1, f2 = cfg["dec_filters"]
        sp2, sp1 = cfg["skip_projs"]
        use_bn = cfg.get("use_bn", True)

        # Stage 0: 8x8 -> 16x16 with projected conv2_block3_out skip
        p2 = layers.Conv2D(
            sp2, 1, padding="same", data_format="channels_first", name=f"{prefix}_skip2_proj"
        )(s2)
        x = layers.Conv2DTranspose(
            f0, 2, strides=2, padding="same",
            data_format="channels_first", name=f"{prefix}_dec0_up",
        )(x)
        x = layers.Concatenate(axis=1, name=f"{prefix}_dec0_concat")([x, p2])
        x = layers.Conv2D(
            f0, 3, padding="same", data_format="channels_first", name=f"{prefix}_dec0_conv"
        )(x)
        if use_bn:
            x = layers.BatchNormalization(axis=1, name=f"{prefix}_dec0_bn")(x)
        x = layers.Activation("relu", name=f"{prefix}_dec0_relu")(x)

        # Stage 1: 16x16 -> 32x32 with projected conv1_relu skip
        p1 = layers.Conv2D(
            sp1, 1, padding="same", data_format="channels_first", name=f"{prefix}_skip1_proj"
        )(s1)
        x = layers.Conv2DTranspose(
            f1, 2, strides=2, padding="same",
            data_format="channels_first", name=f"{prefix}_dec1_up",
        )(x)
        x = layers.Concatenate(axis=1, name=f"{prefix}_dec1_concat")([x, p1])
        x = layers.Conv2D(
            f1, 3, padding="same", data_format="channels_first", name=f"{prefix}_dec1_conv"
        )(x)
        if use_bn:
            x = layers.BatchNormalization(axis=1, name=f"{prefix}_dec1_bn")(x)
        x = layers.Activation("relu", name=f"{prefix}_dec1_relu")(x)

        # Stage 2: 32x32 -> 64x64
        x = layers.Conv2DTranspose(
            f2, 2, strides=2, padding="same",
            data_format="channels_first", name=f"{prefix}_dec2_up",
        )(x)
        x = layers.Conv2D(
            f2, 3, padding="same", data_format="channels_first", name=f"{prefix}_dec2_conv"
        )(x)
        if use_bn:
            x = layers.BatchNormalization(axis=1, name=f"{prefix}_dec2_bn")(x)
        x = layers.Activation("relu", name=f"{prefix}_dec2_relu")(x)

        # Output projection -> (1, 64, 64)
        out = layers.Conv2D(
            1, 1, padding="same", data_format="channels_first", name=f"{prefix}_out_proj_1ch"
        )(x)
        return out

    else:
        raise ValueError(f"Unsupported cfg mode: {mode}")


def build_resnet50_pel(
    weights="imagenet",
    mask_path=DEFAULT_MASK_PATH,
    cfg=None,
    cascade_widths=CASCADE_WIDTHS_DEFAULT,
    name="ResNet50_PEL",
):
    """Build molded ResNet50_PEL matching PEL_AUNet parameter count (3,035,216)."""
    if cfg is None:
        cfg = FINAL_PEL_CFG
    K.set_image_data_format("channels_first")
    inp = layers.Input(shape=(2, 16, 15), name="measurement_input")
    padded = layers.ZeroPadding2D(
        padding=((0, 0), (0, 1)), data_format="channels_first", name="pel_r_pad_16x16"
    )(inp)
    up = layers.UpSampling2D(
        size=4, data_format="channels_first", interpolation="bilinear", name="pel_r_up_64x64"
    )(padded)
    feat = _resnet_extractor(up, cfg=cfg, weights=weights, prefix="pel_r")
    h0 = layers.Flatten(name="pel_r_flatten")(feat)
    s = fc_cascade(h0, widths=cascade_widths, prefix="pel_r_cascade")
    mu_a_hat, mu_sp_hat = masked_heads(s, mask_path=mask_path, prefix="pel_r_head")
    return models.Model(inputs=inp, outputs=[mu_a_hat, mu_sp_hat], name=name)


def build_resnet50_lf(
    weights="imagenet",
    mask_path=DEFAULT_MASK_PATH,
    cfg=None,
    cascade_widths=CASCADE_WIDTHS_DEFAULT,
    name="ResNet50_LF",
):
    """Build molded ResNet50_LF matching LF_AUNet parameter count (3,049,549)."""
    if cfg is None:
        cfg = FINAL_LF_CFG
    K.set_image_data_format("channels_first")
    inp = layers.Input(shape=(2, 16, 15), name="measurement_input")
    h0 = layers.Flatten(name="lf_r_flatten")(inp)
    s = fc_cascade(h0, widths=cascade_widths, prefix="lf_r_cascade")
    feat = _resnet_extractor(s, cfg=cfg, weights=weights, prefix="lf_r")
    mu_a_hat, mu_sp_hat = masked_heads(feat, mask_path=mask_path, prefix="lf_r_head")
    return models.Model(inputs=inp, outputs=[mu_a_hat, mu_sp_hat], name=name)


def verify_imagenet_weight_transfer(model):
    """Compare every weighted layer inside the embedded ResNet50 encoder against:
      1. Official tf.keras.applications.ResNet50(include_top=False, weights='imagenet')
         -> must match exactly (max_abs_diff == 0.0).
      2. Randomly initialized ResNet50(include_top=False, weights=None)
         -> must differ strictly (max_abs_diff > 0.0).
    """
    enc_sub = None
    for layer in model.layers:
        if layer.name.endswith("_resnet50_enc"):
            enc_sub = layer
            break
    if enc_sub is None:
        raise ValueError(f"Embedded ResNet50 encoder sub-model not found in {model.name}")

    ref_imagenet = _build_resnet50_backbone(input_shape_cl=(64, 64, 3), weights="imagenet")
    ref_random = _build_resnet50_backbone(input_shape_cl=(64, 64, 3), weights=None)

    n_weighted_layers = 0
    n_tensors = 0
    n_params = 0
    max_diff_imagenet = 0.0
    max_diff_random = 0.0
    mismatched = []

    for lyr in enc_sub.layers:
        cur_w = lyr.get_weights()
        if not cur_w:
            continue
        n_weighted_layers += 1
        ref_im_w = ref_imagenet.get_layer(lyr.name).get_weights()
        ref_rd_w = ref_random.get_layer(lyr.name).get_weights()
        if len(cur_w) != len(ref_im_w):
            mismatched.append(lyr.name)
            continue
        for cw, iw, rw in zip(cur_w, ref_im_w, ref_rd_w):
            n_tensors += 1
            n_params += int(cw.size)
            d_im = float(np.max(np.abs(cw - iw)))
            d_rd = float(np.max(np.abs(cw - rw)))
            if d_im > max_diff_imagenet:
                max_diff_imagenet = d_im
            if d_rd > max_diff_random:
                max_diff_random = d_rd
            if d_im > 0.0:
                mismatched.append(lyr.name)

    return {
        "model_name": model.name,
        "encoder_submodel_name": enc_sub.name,
        "n_encoder_layers_total": int(len(enc_sub.layers)),
        "n_weighted_layers_verified": int(n_weighted_layers),
        "n_tensors_verified": int(n_tensors),
        "n_params_verified": int(n_params),
        "max_abs_diff_vs_imagenet": float(max_diff_imagenet),
        "max_abs_diff_vs_random": float(max_diff_random),
        "exact_imagenet_match": (len(mismatched) == 0 and max_diff_imagenet == 0.0),
        "strictly_non_random": bool(max_diff_random > 0.0),
        "mismatched_layers": mismatched,
    }
