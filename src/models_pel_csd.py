"""
models_pel_csd.py

Reusable, modular Keras model builders for the 10-Experiment Experimental-CSD
Study across all three PEL architectures (channels_first, input (2, 16, 15),
outputs [mu_a_hat, mu_sp_hat] each (1, 64, 64)):

  1. PEL_ResNet50: Audited [T3] ImageNet Stage 1-3 (conv3_block4_out, 48/48)
                   + matched skip decoder (58, 31, 16) / skips (33, 15).
  2. PEL_AUNet:    - aunet_unlock=False (EXP01): exact [T2] build_pel_aunet
                     (47/47 pretrained layers incl. conv2d_363 sigmoid).
                   - aunet_unlock=True  (EXP02+): 46/47 pretrained backbone
                     layers (exact 0.0 diff) with conv2d_363 sigmoid replaced
                     by Conv2D(1, 1x1, linear) -> BN(axis=1) -> ReLU.
  3. DI2_Net:      Exact manuscript PEL Inception + CAB encoder:
                     FEB(8) -> 3x Inception(4 filters/branch, 16 ch) -> CAB(r=8)
                     -> Flatten(3840) -> FC cascade (64, 128, 256, 4096)
                     -> masked BN heads (~1.37M params).

Supports Wave 2 / Wave 3 architectural toggles without altering audited
models_aunet.py or models_resnet.py:
  - input_calib (bool): per-sample channel z-score concat + 1x1 Conv(2) adapter
  - head_mode ("coupled" | "res_decoupled"): shared s_base + L2-regularized
    residual delta_a, delta_s branches scaled by 0.2
  - post_febs (int): optional residual 3x3 FEB(32) refinement blocks after lift
  - l2_reg (float): optional L2 weight decay on newly added Dense/Conv kernels
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.initializers import Constant

from models_aunet import (
    CASCADE_WIDTHS_DEFAULT,
    DEFAULT_H5_PATH,
    DEFAULT_MASK_PATH,
    PRETRAINED_BACKBONE_LAYER_NAMES,
    CircularMaskLayer,
    build_pel_aunet,
    load_pretrained_aunet_weights,
)
from models_resnet import (
    FINAL_PEL_CFG,
    _resnet_extractor,
    build_resnet50_pel,
)

DF = "channels_first"


class PerSampleChannelZScore(layers.Layer):
    """Per-sample, per-channel z-score normalization on (B, C, H, W)."""

    def __init__(self, eps=1e-6, **kwargs):
        super(PerSampleChannelZScore, self).__init__(**kwargs)
        self.eps = eps

    def call(self, inputs):
        mean = tf.reduce_mean(inputs, axis=[2, 3], keepdims=True)
        std = tf.math.reduce_std(inputs, axis=[2, 3], keepdims=True)
        return (inputs - mean) / (std + self.eps)

    def get_config(self):
        cfg = super(PerSampleChannelZScore, self).get_config()
        cfg.update({"eps": self.eps})
        return cfg


class ScaleLayer(layers.Layer):
    """Serializable constant multiplier layer."""

    def __init__(self, scale=0.2, **kwargs):
        super(ScaleLayer, self).__init__(**kwargs)
        self.scale = float(scale)

    def call(self, inputs):
        return inputs * self.scale

    def get_config(self):
        cfg = super(ScaleLayer, self).get_config()
        cfg.update({"scale": self.scale})
        return cfg


def _reg(l2_reg):
    return regularizers.l2(l2_reg) if (l2_reg and l2_reg > 0.0) else None


def _apply_input_calib(inp, l2_reg=0.0):
    z = PerSampleChannelZScore(name="calib_zscore")(inp)
    cat = layers.Concatenate(axis=1, name="calib_concat")([inp, z])
    return layers.Conv2D(
        2, (1, 1), padding="same", data_format=DF,
        kernel_regularizer=_reg(l2_reg), name="calib_adapter_1x1"
    )(cat)


def _fc_cascade_reg(h0_flat, widths=CASCADE_WIDTHS_DEFAULT, prefix="cascade", l2_reg=0.0, return_reshape=True):
    """FC cascade returning flat vector and optional reshaped (B, 1, 64, 64)."""
    kr = _reg(l2_reg)
    h = h0_flat
    for i, w in enumerate(widths):
        h = layers.Dense(w, kernel_regularizer=kr, name=f"{prefix}_dense_{i}_{w}")(h)
        h = layers.Activation("relu", name=f"{prefix}_relu_{i}_{w}")(h)
        h = layers.BatchNormalization(name=f"{prefix}_bn_{i}_{w}")(h)
    if not return_reshape:
        return h, None
    return h, layers.Reshape((1, 64, 64), name=f"{prefix}_reshape_64x64")(h)


def _residual_feb_block(x, filters=32, prefix="post_feb", l2_reg=0.0):
    """Residual 3x3 FEB block operating on (B, 1, 64, 64) -> (B, 1, 64, 64)."""
    kr = _reg(l2_reg)
    h = layers.Conv2D(
        filters, (3, 3), padding="same", data_format=DF,
        kernel_regularizer=kr, name=f"{prefix}_c1"
    )(x)
    h = layers.BatchNormalization(axis=1, name=f"{prefix}_bn1")(h)
    h = layers.Activation("relu", name=f"{prefix}_relu1")(h)
    h = layers.Conv2D(
        filters, (3, 3), padding="same", data_format=DF,
        kernel_regularizer=kr, name=f"{prefix}_c2"
    )(h)
    h = layers.BatchNormalization(axis=1, name=f"{prefix}_bn2")(h)
    h = layers.Activation("relu", name=f"{prefix}_relu2")(h)
    delta = layers.Conv2D(
        1, (1, 1), padding="same", data_format=DF,
        kernel_regularizer=kr, name=f"{prefix}_proj1"
    )(h)
    return layers.Add(name=f"{prefix}_res_add")([x, delta])


def _build_heads(h_flat, s_64, head_mode="coupled", mask_path=DEFAULT_MASK_PATH, prefix="head", l2_reg=0.0):
    """Build masked double-BN heads in 'coupled', 'res_decoupled', or 'dual_decoupled_feb' mode."""
    if head_mode == "coupled":
        s_a = s_64
        s_s = s_64
    elif head_mode == "res_decoupled":
        kr_res = regularizers.l2(1e-4)
        da = layers.Dense(64, kernel_regularizer=kr_res, name=f"{prefix}_da_d1")(h_flat)
        da = layers.Activation("relu", name=f"{prefix}_da_relu")(da)
        da = layers.Dropout(0.15, name=f"{prefix}_da_drop")(da)
        da = layers.Dense(4096, kernel_regularizer=kr_res, name=f"{prefix}_da_d2")(da)
        da = ScaleLayer(0.2, name=f"{prefix}_da_scale")(da)
        da = layers.Reshape((1, 64, 64), name=f"{prefix}_da_reshape")(da)
        s_a = layers.Add(name=f"{prefix}_add_mua")([s_64, da])

        ds = layers.Dense(64, kernel_regularizer=kr_res, name=f"{prefix}_ds_d1")(h_flat)
        ds = layers.Activation("relu", name=f"{prefix}_ds_relu")(ds)
        ds = layers.Dropout(0.15, name=f"{prefix}_ds_drop")(ds)
        ds = layers.Dense(4096, kernel_regularizer=kr_res, name=f"{prefix}_ds_d2")(ds)
        ds = ScaleLayer(0.2, name=f"{prefix}_ds_scale")(ds)
        ds = layers.Reshape((1, 64, 64), name=f"{prefix}_ds_reshape")(ds)
        s_s = layers.Add(name=f"{prefix}_add_musp")([s_64, ds])
    elif head_mode == "dual_decoupled_feb":
        kr = _reg(l2_reg)

        def _independent_lift_and_feb(feat_vec, branch_tag):
            h = layers.Dense(4096, kernel_regularizer=kr, name=f"{prefix}_{branch_tag}_dense_4096")(feat_vec)
            h = layers.Activation("relu", name=f"{prefix}_{branch_tag}_relu_4096")(h)
            h = layers.BatchNormalization(name=f"{prefix}_{branch_tag}_bn_4096")(h)
            x = layers.Reshape((1, 64, 64), name=f"{prefix}_{branch_tag}_reshape_64x64")(h)
            # Lightweight residual post-cascade spatial refinement FEB:
            # x + Conv2D(1, 1x1)(BN(ReLU(Conv2D(16, 3x3, same)(x))))
            f = layers.Conv2D(
                16, (3, 3), padding="same", data_format=DF,
                kernel_regularizer=kr, name=f"{prefix}_{branch_tag}_feb_c3x3"
            )(x)
            f = layers.Activation("relu", name=f"{prefix}_{branch_tag}_feb_relu")(f)
            f = layers.BatchNormalization(axis=1, name=f"{prefix}_{branch_tag}_feb_bn")(f)
            d = layers.Conv2D(
                1, (1, 1), padding="same", data_format=DF,
                kernel_regularizer=kr, name=f"{prefix}_{branch_tag}_feb_c1x1"
            )(f)
            return layers.Add(name=f"{prefix}_{branch_tag}_feb_res_add")([x, d])

        s_a = _independent_lift_and_feb(h_flat, "mua")
        s_s = _independent_lift_and_feb(h_flat, "musp")
    else:
        raise ValueError(f"Unsupported head_mode: {head_mode}")

    x_a = CircularMaskLayer(mask_path=mask_path, name=f"{prefix}_mask_mua")(s_a)
    x_a = layers.BatchNormalization(
        axis=1,
        gamma_initializer=Constant(0.00217),
        beta_initializer=Constant(0.00635),
        name=f"{prefix}_bn_mua",
    )(x_a)

    x_s = CircularMaskLayer(mask_path=mask_path, name=f"{prefix}_mask_musp")(s_s)
    x_s = layers.BatchNormalization(
        axis=1,
        gamma_initializer=Constant(0.243),
        beta_initializer=Constant(0.723),
        name=f"{prefix}_bn_musp",
    )(x_s)
    return x_a, x_s


def _build_aunet_backbone_unlocked(x_in, prefix="pel_aunet_bb", l2_reg=0.0):
    """Exact 46/47 pretrained Attention U-Net backbone (conv2d_321..conv2d_362 +
    conv2d_transpose_4..7), replacing ONLY the saturated conv2d_363 sigmoid
    with Conv2D(1, 1x1, linear) -> BN(axis=1) -> ReLU.
    """
    def c2d(x, filters, k, name, strides=(1, 1), padding="same", activation="relu"):
        return layers.Conv2D(
            filters, k, strides=strides, padding=padding,
            data_format=DF, activation=activation,
            name=f"{prefix}__{name}",
        )(x)

    def c2dt(x, filters, k, name, strides=(2, 2), padding="same"):
        return layers.Conv2DTranspose(
            filters, k, strides=strides, padding=padding,
            data_format=DF, activation="linear",
            name=f"{prefix}__{name}",
        )(x)

    def mp(x, pool, name):
        return layers.MaxPooling2D(pool_size=(pool, pool), data_format=DF, name=f"{prefix}__{name}")(x)

    # Level 0 + Gate 0
    l0 = c2d(x_in, 32, (3, 3), "conv2d_321")
    l0 = c2d(l0, 32, (3, 3), "conv2d_322")
    g0_in = mp(x_in, 2, "max_pooling2d_10")
    g0 = layers.Add(name=f"{prefix}__add_4")([
        c2d(l0, 128, (1, 1), "conv2d_324", strides=(2, 2), padding="valid"),
        c2d(g0_in, 128, (1, 1), "conv2d_323", strides=(1, 1), padding="valid"),
    ])
    g0 = c2d(g0, 128, (3, 3), "conv2d_325")
    g0 = c2d(g0, 128, (3, 3), "conv2d_326")
    g0 = c2d(g0, 1, (1, 1), "conv2d_327", padding="valid")
    g0 = c2d(g0, 32, (1, 1), "conv2d_328", padding="valid")
    g0 = layers.Activation("sigmoid", name=f"{prefix}__activation_282")(g0)

    # Level 1 + Gate 1
    l1 = c2d(g0, 32, (3, 3), "conv2d_329")
    l1 = c2d(l1, 32, (3, 3), "conv2d_330")
    g1_in = mp(x_in, 4, "max_pooling2d_12")
    g1 = layers.Add(name=f"{prefix}__add_5")([
        c2d(l1, 128, (1, 1), "conv2d_332", strides=(2, 2), padding="valid"),
        c2d(g1_in, 128, (1, 1), "conv2d_331", strides=(1, 1), padding="valid"),
    ])
    g1 = c2d(g1, 128, (3, 3), "conv2d_333")
    g1 = c2d(g1, 128, (3, 3), "conv2d_334")
    g1 = c2d(g1, 1, (1, 1), "conv2d_335", padding="valid")
    g1 = c2d(g1, 32, (1, 1), "conv2d_336", padding="valid")
    g1 = layers.Activation("sigmoid", name=f"{prefix}__activation_283")(g1)

    # Level 2 + Gate 2
    l2 = c2d(g1, 64, (3, 3), "conv2d_337")
    l2 = c2d(l2, 64, (3, 3), "conv2d_338")
    g2_in = mp(x_in, 8, "max_pooling2d_14")
    g2 = layers.Add(name=f"{prefix}__add_6")([
        c2d(l2, 128, (1, 1), "conv2d_340", strides=(2, 2), padding="valid"),
        c2d(g2_in, 128, (1, 1), "conv2d_339", strides=(1, 1), padding="valid"),
    ])
    g2 = c2d(g2, 128, (3, 3), "conv2d_341")
    g2 = c2d(g2, 128, (3, 3), "conv2d_342")
    g2 = c2d(g2, 1, (1, 1), "conv2d_343", padding="valid")
    g2 = c2d(g2, 64, (1, 1), "conv2d_344", padding="valid")
    g2 = layers.Activation("sigmoid", name=f"{prefix}__activation_284")(g2)

    # Level 3 + Gate 3
    l3 = c2d(g2, 64, (3, 3), "conv2d_345")
    l3 = c2d(l3, 64, (3, 3), "conv2d_346")
    g3_in = mp(x_in, 16, "max_pooling2d_16")
    g3 = layers.Add(name=f"{prefix}__add_7")([
        c2d(l3, 128, (1, 1), "conv2d_348", strides=(2, 2), padding="valid"),
        c2d(g3_in, 128, (1, 1), "conv2d_347", strides=(1, 1), padding="valid"),
    ])
    g3 = c2d(g3, 128, (3, 3), "conv2d_349")
    g3 = c2d(g3, 128, (3, 3), "conv2d_350")
    g3 = c2d(g3, 1, (1, 1), "conv2d_351", padding="valid")
    g3 = c2d(g3, 64, (1, 1), "conv2d_352", padding="valid")
    g3 = layers.Activation("sigmoid", name=f"{prefix}__activation_285")(g3)

    # Bottleneck
    b = c2d(g3, 128, (3, 3), "conv2d_353")
    b = c2d(b, 128, (3, 3), "conv2d_354")

    # Decoder L3..L0
    d3 = c2dt(b, 64, (2, 2), "conv2d_transpose_4")
    d3 = layers.Concatenate(axis=1, name=f"{prefix}__merge53")([d3, g2])
    d3 = c2d(d3, 64, (3, 3), "conv2d_355")
    d3 = c2d(d3, 64, (3, 3), "conv2d_356")

    d2 = c2dt(d3, 64, (2, 2), "conv2d_transpose_5")
    d2 = layers.Concatenate(axis=1, name=f"{prefix}__merge62")([d2, g1])
    d2 = c2d(d2, 64, (3, 3), "conv2d_357")
    d2 = c2d(d2, 64, (3, 3), "conv2d_358")

    d1 = c2dt(d2, 32, (2, 2), "conv2d_transpose_6")
    d1 = layers.Concatenate(axis=1, name=f"{prefix}__merge71")([d1, g0])
    d1 = c2d(d1, 32, (3, 3), "conv2d_359")
    d1 = c2d(d1, 32, (3, 3), "conv2d_360")

    d0 = c2dt(d1, 32, (2, 2), "conv2d_transpose_7")
    d0 = layers.Concatenate(axis=1, name=f"{prefix}__merge901")([d0, l0])
    d0 = c2d(d0, 32, (3, 3), "conv2d_361")
    d0 = c2d(d0, 32, (3, 3), "conv2d_362")

    # Unlocked linear -> BN -> ReLU projection replacing saturated conv2d_363 sigmoid
    out = layers.Conv2D(
        1, (1, 1), padding="valid", data_format=DF, activation="linear",
        kernel_regularizer=_reg(l2_reg), name=f"{prefix}__conv2d_363_unlocked"
    )(d0)
    out = layers.BatchNormalization(axis=1, name=f"{prefix}__conv2d_363_bn")(out)
    out = layers.Activation("relu", name=f"{prefix}__conv2d_363_relu")(out)
    return out


def _transfer_aunet_46(model, h5_path=DEFAULT_H5_PATH, prefix="pel_aunet_bb"):
    layers_46 = [n for n in PRETRAINED_BACKBONE_LAYER_NAMES if n != "conv2d_363"]
    wdict = load_pretrained_aunet_weights(h5_path, layer_names=layers_46)
    max_diff = 0.0
    for orig_name, wb in wdict.items():
        layer = model.get_layer(f"{prefix}__{orig_name}")
        layer.set_weights(wb)
        for c_w, r_w in zip(layer.get_weights(), wb):
            d = float(np.max(np.abs(c_w - r_w)))
            if d > max_diff:
                max_diff = d
    return len(layers_46), max_diff


def _di2_feb(x, filters, prefix, l2_reg=0.0):
    kr = _reg(l2_reg)
    h = layers.Conv2D(
        filters, (3, 3), padding="same", data_format=DF,
        kernel_regularizer=kr, name=f"{prefix}_c1"
    )(x)
    h = layers.BatchNormalization(axis=1, name=f"{prefix}_bn1")(h)
    h = layers.Activation("relu", name=f"{prefix}_relu1")(h)
    h = layers.Conv2D(
        filters, (3, 3), padding="same", data_format=DF,
        kernel_regularizer=kr, name=f"{prefix}_c2"
    )(h)
    h = layers.BatchNormalization(axis=1, name=f"{prefix}_bn2")(h)
    h = layers.Activation("relu", name=f"{prefix}_relu2")(h)
    return h


def _di2_inception(x, f=4, prefix="inc", l2_reg=0.0):
    """4-branch Inception block (4 filters/branch -> 16 output channels)."""
    kr = _reg(l2_reg)
    b1 = layers.Conv2D(
        f, (1, 1), padding="same", data_format=DF, activation="relu",
        kernel_regularizer=kr, name=f"{prefix}_b1_1x1"
    )(x)

    b2 = layers.Conv2D(
        f, (1, 1), padding="same", data_format=DF, activation="relu",
        kernel_regularizer=kr, name=f"{prefix}_b2_1x1"
    )(x)
    b2 = layers.Conv2D(
        f, (3, 3), padding="same", data_format=DF, activation="relu",
        kernel_regularizer=kr, name=f"{prefix}_b2_3x3"
    )(b2)

    b3 = layers.Conv2D(
        f, (1, 1), padding="same", data_format=DF, activation="relu",
        kernel_regularizer=kr, name=f"{prefix}_b3_1x1"
    )(x)
    b3 = layers.Conv2D(
        f, (5, 5), padding="same", data_format=DF, activation="relu",
        kernel_regularizer=kr, name=f"{prefix}_b3_5x5"
    )(b3)

    b4 = layers.MaxPooling2D(
        pool_size=(3, 3), strides=(1, 1), padding="same", data_format=DF, name=f"{prefix}_b4_pool"
    )(x)
    b4 = layers.Conv2D(
        f, (1, 1), padding="same", data_format=DF, activation="relu",
        kernel_regularizer=kr, name=f"{prefix}_b4_1x1"
    )(b4)

    out = layers.Concatenate(axis=1, name=f"{prefix}_concat")([b1, b2, b3, b4])
    return layers.BatchNormalization(axis=1, name=f"{prefix}_bn")(out)


def _di2_cab(x, ratio=8, prefix="cab", l2_reg=0.0):
    """Channel Attention Block (squeeze-and-excitation with reduction ratio r)."""
    ch = int(x.shape[1])
    mid = max(1, ch // ratio)
    kr = _reg(l2_reg)
    gap = layers.GlobalAveragePooling2D(data_format=DF, name=f"{prefix}_gap")(x)
    se = layers.Dense(mid, activation="relu", kernel_regularizer=kr, name=f"{prefix}_fc1")(gap)
    se = layers.Dense(ch, activation="sigmoid", kernel_regularizer=kr, name=f"{prefix}_fc2")(se)
    se = layers.Reshape((ch, 1, 1), name=f"{prefix}_reshape")(se)
    return layers.Multiply(name=f"{prefix}_scale")([x, se])


def build_pel_model(
    model_name,
    aunet_unlock=False,
    input_calib=False,
    head_mode="coupled",
    post_febs=0,
    l2_reg=0.0,
    mask_path=DEFAULT_MASK_PATH,
    h5_path=DEFAULT_H5_PATH,
):
    """Unified builder for PEL_ResNet50, PEL_AUNet, and DI2_Net."""
    K.set_image_data_format(DF)

    # Exact audited [T2] / [T3] shortcuts when no architectural modifications are requested
    if (not input_calib) and head_mode == "coupled" and post_febs == 0 and l2_reg == 0.0:
        if model_name == "PEL_ResNet50":
            return build_resnet50_pel(weights="imagenet", mask_path=mask_path, name="PEL_ResNet50")
        if model_name == "PEL_AUNet" and (not aunet_unlock):
            return build_pel_aunet(h5_path=h5_path, mask_path=mask_path, load_pretrained=True, name="PEL_AUNet")

    inp = layers.Input(shape=(2, 16, 15), name="measurement_input")
    x_in = _apply_input_calib(inp, l2_reg=l2_reg) if input_calib else inp

    is_dual = (head_mode == "dual_decoupled_feb")
    casc_widths = (64, 128, 256) if is_dual else CASCADE_WIDTHS_DEFAULT

    if model_name == "PEL_ResNet50":
        padded = layers.ZeroPadding2D(padding=((0, 0), (0, 1)), data_format=DF, name="pel_r_pad_16x16")(x_in)
        up = layers.UpSampling2D(size=4, data_format=DF, interpolation="bilinear", name="pel_r_up_64x64")(padded)
        feat = _resnet_extractor(up, cfg=FINAL_PEL_CFG, weights="imagenet", prefix="pel_r")
        h0 = layers.Flatten(name="pel_r_flatten")(feat)
        h_flat, s_64 = _fc_cascade_reg(
            h0, widths=casc_widths, prefix="pel_r_cascade", l2_reg=l2_reg, return_reshape=(not is_dual)
        )
        if not is_dual:
            for k in range(post_febs):
                s_64 = _residual_feb_block(s_64, filters=32, prefix=f"pel_r_post_feb_{k}", l2_reg=l2_reg)
        mu_a, mu_sp = _build_heads(
            h_flat, s_64, head_mode=head_mode, mask_path=mask_path, prefix="pel_r_head", l2_reg=l2_reg
        )
        return models.Model(inputs=inp, outputs=[mu_a, mu_sp], name="PEL_ResNet50")

    elif model_name == "PEL_AUNet":
        padded = layers.ZeroPadding2D(padding=((0, 0), (0, 1)), data_format=DF, name="pel_pad_16x16")(x_in)
        proj = layers.Conv2D(
            1, (1, 1), padding="same", data_format=DF,
            kernel_regularizer=_reg(l2_reg), name="pel_in_proj_1ch"
        )(padded)
        if aunet_unlock:
            feat = _build_aunet_backbone_unlocked(proj, prefix="pel_aunet_bb", l2_reg=l2_reg)
        else:
            from models_aunet import build_pretrained_aunet_backbone, transfer_aunet_backbone_weights
            feat = build_pretrained_aunet_backbone(proj, prefix="pel_aunet_bb")
        h0 = layers.Flatten(name="pel_flatten")(feat)
        h_flat, s_64 = _fc_cascade_reg(
            h0, widths=casc_widths, prefix="pel_cascade", l2_reg=l2_reg, return_reshape=(not is_dual)
        )
        if not is_dual:
            for k in range(post_febs):
                s_64 = _residual_feb_block(s_64, filters=32, prefix=f"pel_post_feb_{k}", l2_reg=l2_reg)
        mu_a, mu_sp = _build_heads(
            h_flat, s_64, head_mode=head_mode, mask_path=mask_path, prefix="pel_head", l2_reg=l2_reg
        )
        model = models.Model(inputs=inp, outputs=[mu_a, mu_sp], name="PEL_AUNet")
        if aunet_unlock:
            _transfer_aunet_46(model, h5_path=h5_path, prefix="pel_aunet_bb")
        else:
            transfer_aunet_backbone_weights(model, h5_path=h5_path, prefix="pel_aunet_bb")
        return model

    elif model_name == "DI2_Net":
        h = _di2_feb(x_in, filters=8, prefix="di2_feb0", l2_reg=l2_reg)
        h = _di2_inception(h, f=4, prefix="di2_inc1", l2_reg=l2_reg)
        h = _di2_inception(h, f=4, prefix="di2_inc2", l2_reg=l2_reg)
        h = _di2_inception(h, f=4, prefix="di2_inc3", l2_reg=l2_reg)
        h = _di2_cab(h, ratio=8, prefix="di2_cab", l2_reg=l2_reg)
        h0 = layers.Flatten(name="di2_flatten")(h)  # 16 * 16 * 15 = 3840
        h_flat, s_64 = _fc_cascade_reg(
            h0, widths=casc_widths, prefix="di2_cascade", l2_reg=l2_reg, return_reshape=(not is_dual)
        )
        if not is_dual:
            for k in range(post_febs):
                s_64 = _residual_feb_block(s_64, filters=32, prefix=f"di2_post_feb_{k}", l2_reg=l2_reg)
        mu_a, mu_sp = _build_heads(
            h_flat, s_64, head_mode=head_mode, mask_path=mask_path, prefix="di2_head", l2_reg=l2_reg
        )
        return models.Model(inputs=inp, outputs=[mu_a, mu_sp], name="DI2_Net")

    else:
        raise ValueError(f"Unknown model_name: {model_name}")


if __name__ == "__main__":
    import os
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    for name in ("PEL_ResNet50", "PEL_AUNet", "DI2_Net"):
        for unlock in ([False, True] if name == "PEL_AUNet" else [False]):
            m = build_pel_model(name, aunet_unlock=unlock)
            print(f"{name} (unlock={unlock}): params={m.count_params():,}")
            tf.keras.backend.clear_session()
