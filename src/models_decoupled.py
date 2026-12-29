"""
models_decoupled.py

Implements all 8 [T4] model builders comparing Coupled Baseline vs
Decoupled Dual-Branch architectures across all 4 parameter-matched backbones:
  - Coupled Baselines (wrapping audited [T2]/[T3] builders verbatim):
      1. PEL_AUNet_coupled      (3,035,216 params)
      2. LF_AUNet_coupled       (3,049,549 params)
      3. ResNet50_PEL_coupled   (3,035,216 params)
      4. ResNet50_LF_coupled    (3,049,549 params)
  - Decoupled Dual-Branch Models (independent mu_a and mu_sp spatial recovery):
      5. PEL_AUNet_decoupled    (4,104,272 params; +1,069,056 vs coupled)
      6. LF_AUNet_decoupled     (3,058,959 params; dual residual spatial heads on d0)
      7. ResNet50_PEL_decoupled (4,104,272 params; exact parity with PEL_AUNet_decoupled)
      8. ResNet50_LF_decoupled  (3,057,519 params; dual residual spatial heads on dec2_relu)

Registry `ALL_T4_BUILDERS` exposes all 8 builders by exact model name for
independent instantiation and checkpoint verification.
"""
from tensorflow.keras import backend as K
from tensorflow.keras import layers, models
from tensorflow.keras.initializers import Constant

from models_aunet import (
    DEFAULT_H5_PATH,
    DEFAULT_MASK_PATH,
    CircularMaskLayer,
    build_lf_aunet,
    build_pel_aunet,
)
from models_resnet import (
    build_resnet50_lf,
    build_resnet50_pel,
)

# Manuscript training-set BN initialization constants
MUA_GAMMA_INIT = 0.00217
MUA_BETA_INIT = 0.00635
MUSP_GAMMA_INIT = 0.243
MUSP_BETA_INIT = 0.723

# Exact inverse-variance weight for decoupled MSE loss balancing:
#   (sigma_s / sigma_a)^2 = (0.243 / 0.00217)^2
DECOUPLED_MUA_LOSS_WEIGHT = (MUSP_GAMMA_INIT / MUA_GAMMA_INIT) ** 2
DECOUPLED_LOSS_WEIGHTS = [DECOUPLED_MUA_LOSS_WEIGHT, 1.0]
COUPLED_LOSS_WEIGHTS = [1.0, 1.0]


def _masked_single_head(s, mask_path, gamma_init, beta_init, name_prefix):
    """Apply circular domain mask + independent BatchNorm affine head."""
    x = CircularMaskLayer(mask_path=mask_path, name=f"{name_prefix}_mask")(s)
    x = layers.BatchNormalization(
        axis=1,
        gamma_initializer=Constant(gamma_init),
        beta_initializer=Constant(beta_init),
        name=f"{name_prefix}_bn",
    )(x)
    return x


def _dual_fc_lifting_heads(bottleneck, mask_path=DEFAULT_MASK_PATH, prefix="dec_fc"):
    """Two independent spatial lifting branches from shared 256-dim bottleneck:
    Branch -> Dense(4096) -> ReLU -> BN -> Reshape((1,64,64)) -> Mask -> BN_prop.
    Each branch adds 1,069,056 parameters (256*4096 + 4096 + 4*4096).
    """
    # Absorption (mu_a) lifting branch
    ha = layers.Dense(4096, name=f"{prefix}_mua_dense_4096")(bottleneck)
    ha = layers.Activation("relu", name=f"{prefix}_mua_relu_4096")(ha)
    ha = layers.BatchNormalization(name=f"{prefix}_mua_bn_4096")(ha)
    sa = layers.Reshape((1, 64, 64), name=f"{prefix}_mua_reshape_64x64")(ha)
    mu_a_hat = _masked_single_head(
        sa, mask_path, MUA_GAMMA_INIT, MUA_BETA_INIT, f"{prefix}_head_mua"
    )

    # Reduced scattering (mu_s') lifting branch
    hs = layers.Dense(4096, name=f"{prefix}_musp_dense_4096")(bottleneck)
    hs = layers.Activation("relu", name=f"{prefix}_musp_relu_4096")(hs)
    hs = layers.BatchNormalization(name=f"{prefix}_musp_bn_4096")(hs)
    ss = layers.Reshape((1, 64, 64), name=f"{prefix}_musp_reshape_64x64")(hs)
    mu_sp_hat = _masked_single_head(
        ss, mask_path, MUSP_GAMMA_INIT, MUSP_BETA_INIT, f"{prefix}_head_musp"
    )
    return mu_a_hat, mu_sp_hat


def _dual_residual_spatial_heads(
    s_base,
    dec_feat,
    mask_path=DEFAULT_MASK_PATH,
    res_channels=16,
    prefix="dec_res",
):
    """Two independent spatial residual decoupling branches tapped from the
    pre-collapse high-resolution (C, 64, 64) decoder feature map:
      delta_p = Conv2D(16, 3x3, same, ReLU) -> BN(axis=1) -> Conv2D(1, 1x1, same)(dec_feat)
      s_p = Add()([s_base, delta_p]) -> CircularMaskLayer -> BN_p
    """
    # Absorption (mu_a) residual branch
    da = layers.Conv2D(
        res_channels,
        (3, 3),
        padding="same",
        data_format="channels_first",
        activation="relu",
        name=f"{prefix}_mua_conv3x3",
    )(dec_feat)
    da = layers.BatchNormalization(axis=1, name=f"{prefix}_mua_res_bn")(da)
    da = layers.Conv2D(
        1,
        (1, 1),
        padding="same",
        data_format="channels_first",
        name=f"{prefix}_mua_conv1x1",
    )(da)
    sa = layers.Add(name=f"{prefix}_mua_add")([s_base, da])
    mu_a_hat = _masked_single_head(
        sa, mask_path, MUA_GAMMA_INIT, MUA_BETA_INIT, f"{prefix}_head_mua"
    )

    # Reduced scattering (mu_s') residual branch
    ds = layers.Conv2D(
        res_channels,
        (3, 3),
        padding="same",
        data_format="channels_first",
        activation="relu",
        name=f"{prefix}_musp_conv3x3",
    )(dec_feat)
    ds = layers.BatchNormalization(axis=1, name=f"{prefix}_musp_res_bn")(ds)
    ds = layers.Conv2D(
        1,
        (1, 1),
        padding="same",
        data_format="channels_first",
        name=f"{prefix}_musp_conv1x1",
    )(ds)
    ss = layers.Add(name=f"{prefix}_musp_add")([s_base, ds])
    mu_sp_hat = _masked_single_head(
        ss, mask_path, MUSP_GAMMA_INIT, MUSP_BETA_INIT, f"{prefix}_head_musp"
    )
    return mu_a_hat, mu_sp_hat


# ---------------------------------------------------------------------------
# 4 Coupled Baselines (verbatim wrappers around audited [T2]/[T3] builders)
# ---------------------------------------------------------------------------

def build_pel_aunet_coupled(h5_path=DEFAULT_H5_PATH, mask_path=DEFAULT_MASK_PATH, load_pretrained=True):
    return build_pel_aunet(
        h5_path=h5_path,
        mask_path=mask_path,
        load_pretrained=load_pretrained,
        name="PEL_AUNet_coupled",
    )


def build_lf_aunet_coupled(h5_path=DEFAULT_H5_PATH, mask_path=DEFAULT_MASK_PATH, load_pretrained=True):
    return build_lf_aunet(
        h5_path=h5_path,
        mask_path=mask_path,
        load_pretrained=load_pretrained,
        name="LF_AUNet_coupled",
    )


def build_resnet50_pel_coupled(weights="imagenet", mask_path=DEFAULT_MASK_PATH):
    return build_resnet50_pel(
        weights=weights,
        mask_path=mask_path,
        name="ResNet50_PEL_coupled",
    )


def build_resnet50_lf_coupled(weights="imagenet", mask_path=DEFAULT_MASK_PATH):
    return build_resnet50_lf(
        weights=weights,
        mask_path=mask_path,
        name="ResNet50_LF_coupled",
    )


# ---------------------------------------------------------------------------
# 4 Decoupled Dual-Branch Models
# ---------------------------------------------------------------------------

def build_pel_aunet_decoupled(
    h5_path=DEFAULT_H5_PATH,
    mask_path=DEFAULT_MASK_PATH,
    load_pretrained=True,
):
    """PEL_AUNet with independent dual Dense(4096) spatial lifting branches."""
    K.set_image_data_format("channels_first")
    base = build_pel_aunet(
        h5_path=h5_path,
        mask_path=mask_path,
        load_pretrained=load_pretrained,
        name="PEL_AUNet_base_for_dec",
    )
    bottleneck = base.get_layer("pel_cascade_bn_2_256").output
    mu_a_hat, mu_sp_hat = _dual_fc_lifting_heads(
        bottleneck, mask_path=mask_path, prefix="pel_aunet_dec"
    )
    return models.Model(
        inputs=base.input,
        outputs=[mu_a_hat, mu_sp_hat],
        name="PEL_AUNet_decoupled",
    )


def build_resnet50_pel_decoupled(
    weights="imagenet",
    mask_path=DEFAULT_MASK_PATH,
):
    """ResNet50_PEL with independent dual Dense(4096) spatial lifting branches.
    Exact parameter parity with PEL_AUNet_decoupled: 4,104,272 == 4,104,272.
    """
    K.set_image_data_format("channels_first")
    base = build_resnet50_pel(
        weights=weights,
        mask_path=mask_path,
        name="ResNet50_PEL_base_for_dec",
    )
    bottleneck = base.get_layer("pel_r_cascade_bn_2_256").output
    mu_a_hat, mu_sp_hat = _dual_fc_lifting_heads(
        bottleneck, mask_path=mask_path, prefix="resnet_pel_dec"
    )
    return models.Model(
        inputs=base.input,
        outputs=[mu_a_hat, mu_sp_hat],
        name="ResNet50_PEL_decoupled",
    )


def build_lf_aunet_decoupled(
    h5_path=DEFAULT_H5_PATH,
    mask_path=DEFAULT_MASK_PATH,
    load_pretrained=True,
):
    """LF_AUNet keeping s_base (conv2d_363) and adding dual spatial residual
    decoupling branches from pre-collapse decoder feature d0 (conv2d_362, 32ch).
    """
    K.set_image_data_format("channels_first")
    base = build_lf_aunet(
        h5_path=h5_path,
        mask_path=mask_path,
        load_pretrained=load_pretrained,
        name="LF_AUNet_base_for_dec",
    )
    s_base = base.get_layer("lf_aunet_bb__conv2d_363").output
    dec_feat = base.get_layer("lf_aunet_bb__conv2d_362").output
    mu_a_hat, mu_sp_hat = _dual_residual_spatial_heads(
        s_base, dec_feat, mask_path=mask_path, res_channels=16, prefix="lf_aunet_dec"
    )
    return models.Model(
        inputs=base.input,
        outputs=[mu_a_hat, mu_sp_hat],
        name="LF_AUNet_decoupled",
    )


def build_resnet50_lf_decoupled(
    weights="imagenet",
    mask_path=DEFAULT_MASK_PATH,
):
    """ResNet50_LF keeping s_base (lf_r_out_proj_1ch) and adding dual spatial
    residual decoupling branches from pre-collapse decoder feature lf_r_dec2_relu (27ch).
    """
    K.set_image_data_format("channels_first")
    base = build_resnet50_lf(
        weights=weights,
        mask_path=mask_path,
        name="ResNet50_LF_base_for_dec",
    )
    s_base = base.get_layer("lf_r_out_proj_1ch").output
    dec_feat = base.get_layer("lf_r_dec2_relu").output
    mu_a_hat, mu_sp_hat = _dual_residual_spatial_heads(
        s_base, dec_feat, mask_path=mask_path, res_channels=16, prefix="resnet_lf_dec"
    )
    return models.Model(
        inputs=base.input,
        outputs=[mu_a_hat, mu_sp_hat],
        name="ResNet50_LF_decoupled",
    )


# Ordered registry: 4 decoupled first, then 4 coupled baselines
ALL_T4_BUILDERS = {
    "PEL_AUNet_decoupled": build_pel_aunet_decoupled,
    "LF_AUNet_decoupled": build_lf_aunet_decoupled,
    "ResNet50_PEL_decoupled": build_resnet50_pel_decoupled,
    "ResNet50_LF_decoupled": build_resnet50_lf_decoupled,
    "PEL_AUNet_coupled": build_pel_aunet_coupled,
    "LF_AUNet_coupled": build_lf_aunet_coupled,
    "ResNet50_PEL_coupled": build_resnet50_pel_coupled,
    "ResNet50_LF_coupled": build_resnet50_lf_coupled,
}

MODEL_METADATA = {
    "PEL_AUNet_decoupled": {"family": "PEL_AUNet", "mode": "decoupled", "loss_weights": DECOUPLED_LOSS_WEIGHTS},
    "LF_AUNet_decoupled": {"family": "LF_AUNet", "mode": "decoupled", "loss_weights": DECOUPLED_LOSS_WEIGHTS},
    "ResNet50_PEL_decoupled": {"family": "ResNet50_PEL", "mode": "decoupled", "loss_weights": DECOUPLED_LOSS_WEIGHTS},
    "ResNet50_LF_decoupled": {"family": "ResNet50_LF", "mode": "decoupled", "loss_weights": DECOUPLED_LOSS_WEIGHTS},
    "PEL_AUNet_coupled": {"family": "PEL_AUNet", "mode": "coupled", "loss_weights": COUPLED_LOSS_WEIGHTS},
    "LF_AUNet_coupled": {"family": "LF_AUNet", "mode": "coupled", "loss_weights": COUPLED_LOSS_WEIGHTS},
    "ResNet50_PEL_coupled": {"family": "ResNet50_PEL", "mode": "coupled", "loss_weights": COUPLED_LOSS_WEIGHTS},
    "ResNet50_LF_coupled": {"family": "ResNet50_LF", "mode": "coupled", "loss_weights": COUPLED_LOSS_WEIGHTS},
}
