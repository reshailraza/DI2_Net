"""
models_aunet.py

Implements PEL_AUNet and LF_AUNet built faithfully around the real pretrained
Attention U-Net backbone extracted from models/pretrained/aunet1516_150.h5.

Architecture discovered in aunet1516_150.h5 (Keras 2.4.0, channels_first):
  - Full model: 76 layers, 122 weight tensors, 2,910,501 parameters (0 NaN/Inf).
  - Stem (1,003,920 params): conv1d_4 -> BN -> Flatten -> dense_21(4096) -> BN -> Reshape(1,64,64).
  - Resolution-agnostic Attention U-Net Backbone (1,906,565 params, 47 weighted layers):
      * 4 encoder levels (32 / 32 / 64 / 64), each with 2x Conv2D(3x3, ReLU)
      * 4 maxpool-gated additive-residual attention branches on the raw input
        (MaxPool 2/4/8/16 -> 1x1x128 + stride-2 1x1x128 -> 2x 3x3x128 -> 1x1x1 -> 1x1xF -> sigmoid)
      * Bottleneck: 2x Conv2D(3x3, 128, ReLU)
      * 4-level decoder: Conv2DTranspose(2x2, stride=2) + skip concat + 2x Conv2D(3x3, F, ReLU)
      * Projection: Conv2D(1x1, 1, sigmoid)  [conv2d_363]
  - Heads (16 params): 2 masked double-BN heads [mu_a_hat, mu_sp_hat].

Because the 47-layer Attention U-Net backbone is purely spatial and expects 1 input
channel with spatial dimensions divisible by 16:
  - PEL_AUNet: Input (2,16,15) -> ZeroPadding2D to (2,16,16) -> 1x1 Conv(1) projection
    -> EXACT aunet1516_150.h5 backbone (16x16) -> Flatten (256) -> FC cascade (64,128,256,4096)
    -> Reshape (1,64,64) -> two masked, independently BN'd heads [mu_a_hat, mu_sp_hat].
  - LF_AUNet: Input (2,16,15) -> Flatten (480) -> FC cascade (64,128,256,4096)
    -> Reshape (1,64,64) -> EXACT aunet1516_150.h5 backbone (64x64)
    -> two masked, independently BN'd heads [mu_a_hat, mu_sp_hat].

ALL 47 backbone layers (94 weight tensors, 1,906,565 parameters) transfer EXACTLY
(max_abs_diff == 0.0) from aunet1516_150.h5 into BOTH PEL_AUNet and LF_AUNet.
"""
import os
import h5py
import numpy as np
import tensorflow as tf
from scipy.io import loadmat
from tensorflow.keras import backend as K
from tensorflow.keras import layers, models
from tensorflow.keras.initializers import Constant

DEFAULT_PROJECT_ROOT = r"C:\Users\123\.gemini\antigravity\scratch\pel_pipeline"
DEFAULT_H5_PATH = os.path.join(DEFAULT_PROJECT_ROOT, "models", "pretrained", "aunet1516_150.h5")
DEFAULT_MASK_PATH = r"C:\Users\123\Desktop\New_Coding\Periodic_net\mask.mat"

CASCADE_WIDTHS_DEFAULT = (64, 128, 256, 4096)

# Ordered list of all 47 weighted backbone layers inside aunet1516_150.h5
PRETRAINED_BACKBONE_LAYER_NAMES = [
    # Level 0 + Gate 0
    "conv2d_321", "conv2d_322",
    "conv2d_323", "conv2d_324", "conv2d_325", "conv2d_326", "conv2d_327", "conv2d_328",
    # Level 1 + Gate 1
    "conv2d_329", "conv2d_330",
    "conv2d_331", "conv2d_332", "conv2d_333", "conv2d_334", "conv2d_335", "conv2d_336",
    # Level 2 + Gate 2
    "conv2d_337", "conv2d_338",
    "conv2d_339", "conv2d_340", "conv2d_341", "conv2d_342", "conv2d_343", "conv2d_344",
    # Level 3 + Gate 3
    "conv2d_345", "conv2d_346",
    "conv2d_347", "conv2d_348", "conv2d_349", "conv2d_350", "conv2d_351", "conv2d_352",
    # Bottleneck
    "conv2d_353", "conv2d_354",
    # Decoder L3..L0
    "conv2d_transpose_4", "conv2d_355", "conv2d_356",
    "conv2d_transpose_5", "conv2d_357", "conv2d_358",
    "conv2d_transpose_6", "conv2d_359", "conv2d_360",
    "conv2d_transpose_7", "conv2d_361", "conv2d_362",
    # 1x1 sigmoid output projection
    "conv2d_363",
]


class CircularMaskLayer(layers.Layer):
    """Serializable Keras layer that multiplies a (B, 1, 64, 64) tensor by the
    circular domain mask loaded from mask.mat (replaces fragile Lambda(fn_mask))."""

    def __init__(self, mask_array=None, mask_path=DEFAULT_MASK_PATH, **kwargs):
        super(CircularMaskLayer, self).__init__(**kwargs)
        self.mask_path = mask_path
        if mask_array is not None:
            m = np.asarray(mask_array, dtype=np.float32)
        else:
            m = loadmat(mask_path)["mask"].astype(np.float32)
        if m.ndim == 2:
            m = m.reshape(1, 1, m.shape[0], m.shape[1])
        self._mask_init = m
        self.mask_tf = tf.constant(m, dtype=tf.float32)

    def call(self, inputs):
        return inputs * self.mask_tf

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super(CircularMaskLayer, self).get_config()
        cfg.update({"mask_path": self.mask_path})
        return cfg


def load_pretrained_aunet_weights(h5_path=DEFAULT_H5_PATH, layer_names=None):
    """Extract [kernel, bias] numpy arrays for each backbone layer from aunet1516_150.h5."""
    if layer_names is None:
        layer_names = PRETRAINED_BACKBONE_LAYER_NAMES
    weights_dict = {}
    with h5py.File(h5_path, "r") as f:
        mw = f["model_weights"]
        for name in layer_names:
            if name not in mw:
                raise KeyError(f"Layer '{name}' not found in model_weights of {h5_path}")
            grp = mw[name]
            # Keras H5 stores tensors under model_weights/<layer_name>/<layer_name>/{kernel:0,bias:0}
            inner = grp[name] if name in grp else grp
            kernel = np.array(inner["kernel:0"], dtype=np.float32)
            bias = np.array(inner["bias:0"], dtype=np.float32)
            weights_dict[name] = [kernel, bias]
    return weights_dict


def _backbone_layer_name(orig_name, prefix):
    return f"{prefix}__{orig_name}"


def build_pretrained_aunet_backbone(x_in, prefix="aunet_bb"):
    """Exact replica of the 47-weighted-layer Attention U-Net backbone from aunet1516_150.h5.
    Operates channels_first on any (B, 1, H, W) input with H, W divisible by 16."""
    df = "channels_first"

    def c2d(x, filters, k, name, strides=(1, 1), padding="same", activation="relu"):
        return layers.Conv2D(
            filters, k, strides=strides, padding=padding,
            data_format=df, activation=activation,
            name=_backbone_layer_name(name, prefix),
        )(x)

    def c2dt(x, filters, k, name, strides=(2, 2), padding="same"):
        return layers.Conv2DTranspose(
            filters, k, strides=strides, padding=padding,
            data_format=df, activation="linear",
            name=_backbone_layer_name(name, prefix),
        )(x)

    def mp(x, pool, name):
        return layers.MaxPooling2D(pool_size=(pool, pool), data_format=df, name=f"{prefix}__{name}")(x)

    # Level 0 (filters=32) + Gate 0 (pool=2)
    l0 = c2d(x_in, 32, (3, 3), "conv2d_321")
    l0 = c2d(l0, 32, (3, 3), "conv2d_322")  # skip for decoder L0
    g0_in = mp(x_in, 2, "max_pooling2d_10")
    g0 = layers.Add(name=f"{prefix}__add_4")([
        c2d(l0, 128, (1, 1), "conv2d_324", strides=(2, 2), padding="valid"),
        c2d(g0_in, 128, (1, 1), "conv2d_323", strides=(1, 1), padding="valid"),
    ])
    g0 = c2d(g0, 128, (3, 3), "conv2d_325")
    g0 = c2d(g0, 128, (3, 3), "conv2d_326")
    g0 = c2d(g0, 1, (1, 1), "conv2d_327", padding="valid")
    g0 = c2d(g0, 32, (1, 1), "conv2d_328", padding="valid")
    g0 = layers.Activation("sigmoid", name=f"{prefix}__activation_282")(g0)  # skip for decoder L1

    # Level 1 (filters=32) + Gate 1 (pool=4)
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
    g1 = layers.Activation("sigmoid", name=f"{prefix}__activation_283")(g1)  # skip for decoder L2

    # Level 2 (filters=64) + Gate 2 (pool=8)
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
    g2 = layers.Activation("sigmoid", name=f"{prefix}__activation_284")(g2)  # skip for decoder L3

    # Level 3 (filters=64) + Gate 3 (pool=16)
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

    # Bottleneck (128 filters)
    b = c2d(g3, 128, (3, 3), "conv2d_353")
    b = c2d(b, 128, (3, 3), "conv2d_354")

    # Decoder L3 (filters=64)
    d3 = c2dt(b, 64, (2, 2), "conv2d_transpose_4")
    d3 = layers.Concatenate(axis=1, name=f"{prefix}__merge53")([d3, g2])
    d3 = c2d(d3, 64, (3, 3), "conv2d_355")
    d3 = c2d(d3, 64, (3, 3), "conv2d_356")

    # Decoder L2 (filters=64)
    d2 = c2dt(d3, 64, (2, 2), "conv2d_transpose_5")
    d2 = layers.Concatenate(axis=1, name=f"{prefix}__merge62")([d2, g1])
    d2 = c2d(d2, 64, (3, 3), "conv2d_357")
    d2 = c2d(d2, 64, (3, 3), "conv2d_358")

    # Decoder L1 (filters=32)
    d1 = c2dt(d2, 32, (2, 2), "conv2d_transpose_6")
    d1 = layers.Concatenate(axis=1, name=f"{prefix}__merge71")([d1, g0])
    d1 = c2d(d1, 32, (3, 3), "conv2d_359")
    d1 = c2d(d1, 32, (3, 3), "conv2d_360")

    # Decoder L0 (filters=32)
    d0 = c2dt(d1, 32, (2, 2), "conv2d_transpose_7")
    d0 = layers.Concatenate(axis=1, name=f"{prefix}__merge901")([d0, l0])
    d0 = c2d(d0, 32, (3, 3), "conv2d_361")
    d0 = c2d(d0, 32, (3, 3), "conv2d_362")

    # 1x1 sigmoid output projection -> (B, 1, H, W)
    out = c2d(d0, 1, (1, 1), "conv2d_363", padding="valid", activation="sigmoid")
    return out


def transfer_aunet_backbone_weights(model, h5_path=DEFAULT_H5_PATH, prefix="aunet_bb"):
    """Load and copy all 47 pretrained backbone layer weights into model."""
    wdict = load_pretrained_aunet_weights(h5_path)
    transferred = []
    for orig_name, wb in wdict.items():
        lname = _backbone_layer_name(orig_name, prefix)
        layer = model.get_layer(lname)
        layer.set_weights(wb)
        transferred.append(orig_name)
    return transferred


def verify_weight_transfer(model, h5_path=DEFAULT_H5_PATH, prefix="aunet_bb"):
    """Independently compare every backbone layer's weights in model against aunet1516_150.h5."""
    wdict = load_pretrained_aunet_weights(h5_path)
    transferred_layers = []
    missing_or_mismatched = []
    n_tensors = 0
    n_params = 0
    max_abs_diff = 0.0

    for orig_name, ref_wb in wdict.items():
        lname = _backbone_layer_name(orig_name, prefix)
        try:
            layer = model.get_layer(lname)
        except ValueError:
            missing_or_mismatched.append({"layer": orig_name, "reason": "missing_in_model"})
            continue
        cur_wb = layer.get_weights()
        if len(cur_wb) != len(ref_wb):
            missing_or_mismatched.append({"layer": orig_name, "reason": "tensor_count_mismatch"})
            continue
        layer_ok = True
        for c_arr, r_arr in zip(cur_wb, ref_wb):
            if c_arr.shape != r_arr.shape:
                missing_or_mismatched.append({
                    "layer": orig_name,
                    "reason": f"shape_mismatch: {c_arr.shape} vs {r_arr.shape}",
                })
                layer_ok = False
                break
            diff = float(np.max(np.abs(c_arr - r_arr)))
            if diff > max_abs_diff:
                max_abs_diff = diff
            n_tensors += 1
            n_params += int(r_arr.size)
        if layer_ok:
            transferred_layers.append(orig_name)

    return {
        "h5_path": h5_path,
        "prefix": prefix,
        "n_layers_expected": len(wdict),
        "n_layers_transferred": len(transferred_layers),
        "n_tensors_transferred": int(n_tensors),
        "n_params_transferred": int(n_params),
        "max_abs_diff": float(max_abs_diff),
        "exact_match": (len(missing_or_mismatched) == 0 and max_abs_diff == 0.0),
        "transferred_layers": transferred_layers,
        "missing_or_mismatched": missing_or_mismatched,
    }


def fc_cascade(h0_flat, widths=CASCADE_WIDTHS_DEFAULT, prefix="cascade"):
    """Terminal/Lift-First FC cascade: Dense(w) -> ReLU -> BatchNormalization()."""
    h = h0_flat
    for i, w in enumerate(widths):
        h = layers.Dense(w, name=f"{prefix}_dense_{i}_{w}")(h)
        h = layers.Activation("relu", name=f"{prefix}_relu_{i}_{w}")(h)
        h = layers.BatchNormalization(name=f"{prefix}_bn_{i}_{w}")(h)
    return layers.Reshape((1, 64, 64), name=f"{prefix}_reshape_64x64")(h)


def masked_heads(s, mask_path=DEFAULT_MASK_PATH, prefix="head"):
    """Two masked, independently batch-normalized heads [mu_a_hat, mu_sp_hat].
    BN initializations per PEL manuscript Table 'model-params':
      - mu_a:  gamma=0.00217, beta=0.00635
      - mu_sp: gamma=0.243,   beta=0.723
    """
    m_layer_a = CircularMaskLayer(mask_path=mask_path, name=f"{prefix}_mask_mua")
    x_a = m_layer_a(s)
    x_a = layers.BatchNormalization(
        axis=1,
        gamma_initializer=Constant(0.00217),
        beta_initializer=Constant(0.00635),
        name=f"{prefix}_bn_mua",
    )(x_a)

    m_layer_s = CircularMaskLayer(mask_path=mask_path, name=f"{prefix}_mask_musp")
    x_s = m_layer_s(s)
    x_s = layers.BatchNormalization(
        axis=1,
        gamma_initializer=Constant(0.243),
        beta_initializer=Constant(0.723),
        name=f"{prefix}_bn_musp",
    )(x_s)
    return x_a, x_s


def build_pel_aunet(
    h5_path=DEFAULT_H5_PATH,
    mask_path=DEFAULT_MASK_PATH,
    cascade_widths=CASCADE_WIDTHS_DEFAULT,
    load_pretrained=True,
    name="PEL_AUNet",
):
    """Build PEL_AUNet: measurement-domain Attention U-Net (16x16) -> terminal FC cascade -> heads."""
    K.set_image_data_format("channels_first")
    inp = layers.Input(shape=(2, 16, 15), name="measurement_input")
    padded = layers.ZeroPadding2D(
        padding=((0, 0), (0, 1)), data_format="channels_first", name="pel_pad_16x16"
    )(inp)
    proj = layers.Conv2D(
        1, (1, 1), padding="same", data_format="channels_first", name="pel_in_proj_1ch"
    )(padded)
    feat = build_pretrained_aunet_backbone(proj, prefix="pel_aunet_bb")
    h0 = layers.Flatten(name="pel_flatten")(feat)
    s = fc_cascade(h0, widths=cascade_widths, prefix="pel_cascade")
    mu_a_hat, mu_sp_hat = masked_heads(s, mask_path=mask_path, prefix="pel_head")
    model = models.Model(inputs=inp, outputs=[mu_a_hat, mu_sp_hat], name=name)
    if load_pretrained:
        transfer_aunet_backbone_weights(model, h5_path=h5_path, prefix="pel_aunet_bb")
    return model


def build_lf_aunet(
    h5_path=DEFAULT_H5_PATH,
    mask_path=DEFAULT_MASK_PATH,
    cascade_widths=CASCADE_WIDTHS_DEFAULT,
    load_pretrained=True,
    name="LF_AUNet",
):
    """Build LF_AUNet: Lift-First FC cascade -> image-domain Attention U-Net (64x64) -> heads."""
    K.set_image_data_format("channels_first")
    inp = layers.Input(shape=(2, 16, 15), name="measurement_input")
    h0 = layers.Flatten(name="lf_flatten")(inp)
    s = fc_cascade(h0, widths=cascade_widths, prefix="lf_cascade")
    feat = build_pretrained_aunet_backbone(s, prefix="lf_aunet_bb")
    mu_a_hat, mu_sp_hat = masked_heads(feat, mask_path=mask_path, prefix="lf_head")
    model = models.Model(inputs=inp, outputs=[mu_a_hat, mu_sp_hat], name=name)
    if load_pretrained:
        transfer_aunet_backbone_weights(model, h5_path=h5_path, prefix="lf_aunet_bb")
    return model
