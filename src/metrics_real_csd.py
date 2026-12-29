"""
metrics_real_csd.py

Clean, fast, silent, self-contained port of the official K-means-based
Contrast-Size-Detail metric (`ground_truth_vs_estimated`: R_csd, R_cont,
R_size, R_sep) from:
  - C:\\Users\\123\\Desktop\\CAFNet-main\\helper1516_d2.py (lines 470-500, 647-807)
  - C:\\Users\\123\\Desktop\\CAFNet-main\\real_csd.py

All external source datasets (param_samples1516.mat, exp_data_rev_16.mat,
mask.mat) are strictly READ-ONLY. No deprecated np.float/np.bool/np.int aliases
are used and no stdout noise is printed.
"""
import os
import warnings
import numpy as np
import pandas as pd
from scipy.io import loadmat
from skimage.metrics import structural_similarity
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error

DEFAULT_PERIODIC_NET_DIR = r"C:\Users\123\Desktop\New_Coding\Periodic_net"
DEFAULT_PARAMS_PATH = os.path.join(DEFAULT_PERIODIC_NET_DIR, "param_samples1516.mat")
DEFAULT_EXP_PATH = os.path.join(DEFAULT_PERIODIC_NET_DIR, "exp_data_rev_16.mat")
DEFAULT_MASK_PATH = os.path.join(DEFAULT_PERIODIC_NET_DIR, "mask.mat")

MAX_INC = 3
C1_KMEANS = 1
C2_KMEANS = 100
STATS_INC_KEYS = ("mean", "max", "min", "std", "median", "q_p90", "q_p10", "tr_range", "tr_mean")
CHANNEL_KEYS = ("mu_a", "mu_sp")
FINAL_STATS_KEYS = ("R_cont", "Ro_size", "R_size", "Ro_sep", "R_sep", "R_csd", "ssim")


def _build_grid_and_mask(mask_path=DEFAULT_MASK_PATH):
    mask = loadmat(mask_path)["mask"].astype(bool)
    temp = np.linspace(-31.5, 31.5, 64) / 32.0
    X, Y = np.meshgrid(temp, temp)
    Xf = np.floor(np.abs(X * 32.0))
    Yf = np.floor(np.abs(Y * 32.0))
    boundary_mask = (Xf ** 2 + Yf ** 2 <= 32.0 ** 2) & ((Xf + 1.0) ** 2 + (Yf + 1.0) ** 2 >= 32.0 ** 2)
    X_kmeans = (X[mask].reshape(-1, 1) + 1.0) * C1_KMEANS
    Y_kmeans = (Y[mask].reshape(-1, 1) + 1.0) * C1_KMEANS
    boundary_kmeans = (mask & boundary_mask)[mask]
    return {
        "mask": mask,
        "X_kmeans": X_kmeans,
        "Y_kmeans": Y_kmeans,
        "boundary_kmeans": boundary_kmeans,
    }


def _sort_inc_desc(d_arr):
    """Sort inclusion parameter arrays along axis 1 by descending radius."""
    order = np.flip(np.argsort(d_arr["r"], axis=1), axis=1)
    out = {}
    for k, arr in d_arr.items():
        if k == "d":
            out[k] = arr
        else:
            out[k] = np.take_along_axis(arr, order, axis=1)
    return out


def load_sim_geometry(params_path=DEFAULT_PARAMS_PATH):
    """Load simulated phantom inclusion geometry matching helper1516_d2.py Dataset."""
    params = loadmat(params_path, squeeze_me=True)
    d = np.asarray(params["d"], dtype=float).reshape(-1, 1)
    data_size = len(d)
    r = np.asarray(params["r"], dtype=float)
    roc = np.asarray(params["roc"], dtype=float)
    theta = np.asarray(params["theta"], dtype=float)
    ca = np.asarray(params["ca"], dtype=float)
    csp = np.asarray(params["csp"], dtype=float)
    count_inc_label = np.asarray(params["count_inc_label"], dtype=int)
    group_inc_label = np.asarray(params["group_inc_label"], dtype=int)
    count_label = count_inc_label[group_inc_label == 1]

    roc_data = np.zeros((data_size, MAX_INC), dtype=float)
    theta_data = np.zeros((data_size, MAX_INC), dtype=float)
    r_data = np.zeros((data_size, MAX_INC), dtype=float)
    ca_data = np.zeros((data_size, MAX_INC), dtype=float)
    csp_data = np.zeros((data_size, MAX_INC), dtype=float)

    m1 = (count_inc_label != 0) & (group_inc_label == 1)
    m2 = (count_inc_label == 2) & (group_inc_label == 2)
    c1 = count_label != 0
    c2 = count_label == 2

    roc_data[c1, 0] = roc[m1]
    roc_data[c2, 1] = roc[m2]
    theta_data[c1, 0] = theta[m1]
    theta_data[c2, 1] = theta[m2]
    r_data[c1, 0] = r[m1]
    r_data[c2, 1] = r[m2]
    ca_data[c1, 0] = ca[m1]
    ca_data[c2, 1] = ca[m2]
    csp_data[c1, 0] = csp[m1]
    csp_data[c2, 1] = csp[m2]

    return _sort_inc_desc({
        "d": d.astype(np.float16),
        "r": r_data,
        "roc": roc_data,
        "theta": theta_data,
        "ca": ca_data,
        "csp": csp_data,
    })


def load_exp_geometry(exp_path=DEFAULT_EXP_PATH):
    """Load experimental phantom inclusion geometry matching helper1516_d2.py."""
    exp = loadmat(exp_path, squeeze_me=True)
    temp_len = len(exp["MUa"])
    d = np.asarray(exp["d"], dtype=np.float16).reshape(-1, 1)

    roc_data = np.zeros((temp_len, MAX_INC), dtype=float)
    theta_data = np.zeros((temp_len, MAX_INC), dtype=float)
    r_data = np.zeros((temp_len, MAX_INC), dtype=float)
    ca_data = np.zeros((temp_len, MAX_INC), dtype=float)
    csp_data = np.zeros((temp_len, MAX_INC), dtype=float)

    for i, (t_roc, t_theta, t_r, t_ca, t_csp) in enumerate(
        zip(exp["roc"], exp["theta"], exp["r"], exp["ca"], exp["csp"])
    ):
        a_roc = np.asarray(t_roc, dtype=float).flatten()
        a_theta = np.asarray(t_theta, dtype=float).flatten()
        a_r = np.asarray(t_r, dtype=float).flatten()
        a_ca = np.asarray(t_ca, dtype=float).flatten()
        a_csp = np.asarray(t_csp, dtype=float).flatten()
        l = len(a_roc)
        roc_data[i, :l] = a_roc
        theta_data[i, :l] = a_theta
        r_data[i, :l] = a_r
        ca_data[i, :l] = a_ca
        csp_data[i, :l] = a_csp

    return _sort_inc_desc({
        "d": d,
        "r": r_data,
        "roc": roc_data,
        "theta": theta_data,
        "ca": ca_data,
        "csp": csp_data,
    })


def ground_truth_vs_estimated(data, data_est, centers, geom_grid):
    """Exact silent port of helper1516_d2.ground_truth_vs_estimated(..., plot=False)."""
    mask = geom_grid["mask"]
    X_kmeans = geom_grid["X_kmeans"]
    Y_kmeans = geom_grid["Y_kmeans"]
    boundary_kmeans = geom_grid["boundary_kmeans"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)

        centers = np.concatenate([np.array([[0.0, 0.0, 1.0, 1.0]]), centers], axis=0)
        centers_ = np.zeros_like(centers, dtype=float)
        centers_[:, 0] = centers[:, 0] * np.cos(centers[:, 1] * (np.pi / 180.0))
        centers_[:, 1] = centers[:, 0] * np.sin(centers[:, 1] * (np.pi / 180.0))
        centers_[:, :2] = (centers_[:, :2] + 1.0) * C1_KMEANS

        data_ = np.asarray(data, dtype=float).transpose((1, 2, 0))[mask]
        l = data_.shape[-1]
        data_ = data_.reshape(-1, l)
        temp_min = np.min(data_, axis=0)
        data_kmeans = data_ - temp_min
        centers_[:, 2:] *= temp_min
        centers_[:, 2:] -= temp_min
        temp = np.max(data_kmeans, axis=0)
        temp[temp == 0] = 1.0
        data_kmeans *= C2_KMEANS / temp
        centers_[:, 2:] *= C2_KMEANS / temp

        data_est_ = np.asarray(data_est, dtype=float).transpose((1, 2, 0))[mask]
        data_est_ = data_est_.reshape(-1, data_est_.shape[-1])

        n_clusters = len(centers_)
        kmeans = KMeans(n_clusters=n_clusters, init=centers_, n_init=1).fit(
            np.concatenate([X_kmeans, Y_kmeans, data_kmeans], axis=-1)
        )
        labels = kmeans.labels_
        clusters = np.unique(labels)
        bg_label = int(np.argmax(np.bincount(labels[boundary_kmeans])))
        if bg_label != 0:
            temp_flag = labels == bg_label
            labels[labels < bg_label] += 1
            labels[temp_flag] = 0

        stats_inc_orig = pd.DataFrame(
            index=clusters,
            columns=pd.MultiIndex.from_product([STATS_INC_KEYS, CHANNEL_KEYS]),
        )
        stats_inc_est = stats_inc_orig.copy()
        d0 = None
        d0_est = None
        for i in clusters:
            d_i = data_[labels == i]
            d_i_est = data_est_[labels == i]
            if i == 0:
                d0 = d_i
                d0_est = d_i_est
            stats_inc_orig.loc[i, "mean"] = np.mean(d_i, axis=0)
            stats_inc_est.loc[i, "mean"] = np.mean(d_i_est, axis=0)
            q_p90 = np.quantile(d_i, 0.9, interpolation="nearest", axis=0)
            q_p90_est = np.quantile(d_i_est, 0.9, interpolation="nearest", axis=0)
            q_p10 = np.quantile(d_i, 0.1, interpolation="nearest", axis=0)
            q_p10_est = np.quantile(d_i_est, 0.1, interpolation="nearest", axis=0)
            stats_inc_orig.loc[i, "q_p90"] = q_p90
            stats_inc_est.loc[i, "q_p90"] = q_p90_est
            stats_inc_orig.loc[i, "q_p10"] = q_p10
            stats_inc_est.loc[i, "q_p10"] = q_p10_est

        d_base = stats_inc_orig.loc[0, "q_p10"].to_numpy(dtype=float)
        d_Base = stats_inc_orig.loc[int(len(clusters) > 1):, "q_p90"].to_numpy(dtype=float)
        div = stats_inc_est.loc[0, "q_p10"].to_numpy(dtype=float)

        Ro_cont = ((stats_inc_est.loc[int(len(clusters) > 1):, "q_p90"].to_numpy(dtype=float) - div) / div) / (
            (d_Base - d_base) / d_base
        )
        Ro_cont[np.isinf(Ro_cont)] = 1.0
        R_cont = Ro_cont.copy()
        R_cont[R_cont > 1.0] = 2.0 - R_cont[R_cont > 1.0]

        Ro_sep = np.zeros_like(R_cont)
        for i in range(len(Ro_sep)):
            ref = np.ones_like(d0) * d_Base[i]
            Ro_sep[i] = 1.0 - (
                np.sqrt(mean_squared_error(d0, d0_est, multioutput="raw_values"))
                / np.sqrt(mean_squared_error(ref, d0, multioutput="raw_values"))
            )
        Ro_sep[np.isinf(Ro_sep)] = 1.0
        sign = np.sign(Ro_sep)
        R_sep = Ro_sep * (1.0 - sign + sign * R_cont)
        R_sep = np.sign(R_sep) * np.sqrt(np.abs(R_sep))

        Ro_size = np.zeros_like(R_cont)
        for j, i in enumerate(range(int(len(clusters) > 1), len(clusters))):
            di = data_[labels == i]
            di_est = data_est_[labels == i]
            ref = np.ones_like(di) * d_base
            Ro_size[j] = 1.0 - (
                np.sqrt(mean_squared_error(di, di_est, multioutput="raw_values"))
                / np.sqrt(mean_squared_error(ref, di, multioutput="raw_values"))
            )
        Ro_size[np.isinf(Ro_size)] = 1.0
        sign = np.sign(Ro_size)
        R_size = Ro_size * (1.0 - sign + sign * R_cont)
        sign = np.sign(R_size)
        R_size = sign * np.sqrt(np.abs(R_size))

        R_csd = R_size * (1.0 - sign + sign * R_cont)
        R_csd = np.sign(R_csd) * np.sqrt(np.abs(R_csd))

        sz = data.shape[0]
        ssim = np.zeros(sz, dtype=float)
        for i in range(sz):
            data_range = float(np.max([data[i], data_est[i]]) - np.min([data[i], data_est[i]]))
            if data_range <= 0:
                data_range = 1e-8
            ssim[i] = structural_similarity(
                data[i], data_est[i], data_range=data_range, gaussian_weights=True
            )

        stats = pd.Series(
            index=pd.MultiIndex.from_product([FINAL_STATS_KEYS, CHANNEL_KEYS]), dtype=float
        )
        stats["R_cont"] = np.mean(R_cont, axis=0)
        stats["Ro_size"] = np.mean(Ro_size, axis=0)
        stats["R_size"] = np.mean(R_size, axis=0)
        stats["Ro_sep"] = np.mean(Ro_sep, axis=0)
        stats["R_sep"] = np.mean(R_sep, axis=0)
        stats["R_csd"] = np.mean(R_csd, axis=0)
        stats["ssim"] = ssim
        return stats


class RealCSDEvaluator:
    """Cached, silent evaluator for official REAL_CSD on both sim and exp sets."""

    def __init__(
        self,
        params_path=DEFAULT_PARAMS_PATH,
        exp_path=DEFAULT_EXP_PATH,
        mask_path=DEFAULT_MASK_PATH,
    ):
        self.geom_grid = _build_grid_and_mask(mask_path)
        self.sim_geom = load_sim_geometry(params_path)
        self.exp_geom = load_exp_geometry(exp_path)

    def _compute_batch(self, geom, true_mua, true_musp, pred_mua, pred_musp, global_indices):
        r_arr = geom["r"]
        roc_arr = geom["roc"]
        theta_arr = geom["theta"]
        ca_arr = geom["ca"]
        csp_arr = geom["csp"]
        d_arr = geom["d"]

        n = len(global_indices)
        out = {
            "R_csd_mua": np.full(n, np.nan, dtype=np.float64),
            "R_csd_musp": np.full(n, np.nan, dtype=np.float64),
            "R_cont_mua": np.full(n, np.nan, dtype=np.float64),
            "R_cont_musp": np.full(n, np.nan, dtype=np.float64),
            "R_size_mua": np.full(n, np.nan, dtype=np.float64),
            "R_size_musp": np.full(n, np.nan, dtype=np.float64),
            "R_sep_mua": np.full(n, np.nan, dtype=np.float64),
            "R_sep_musp": np.full(n, np.nan, dtype=np.float64),
        }

        for i in range(n):
            gidx = int(global_indices[i])
            t_r = r_arr[gidx]
            sel = t_r > 0
            if int(sel.sum()) == 0:
                continue
            t_roc = roc_arr[gidx]
            t_theta = theta_arr[gidx]
            t_ca = ca_arr[gidx]
            t_csp = csp_arr[gidx]
            t_d = float(d_arr[gidx][0] if hasattr(d_arr[gidx], "__len__") else d_arr[gidx])
            centers = np.array([t_roc / (t_d / 2.0), t_theta, t_ca, t_csp], dtype=float)
            centers = centers.reshape(np.flip(centers.shape))[sel]

            data_true = np.stack([true_mua[i], true_musp[i]], axis=0)
            data_est = np.stack([pred_mua[i], pred_musp[i]], axis=0)
            try:
                stats = ground_truth_vs_estimated(data_true, data_est, centers, self.geom_grid)
                out["R_csd_mua"][i] = float(stats["R_csd"]["mu_a"])
                out["R_csd_musp"][i] = float(stats["R_csd"]["mu_sp"])
                out["R_cont_mua"][i] = float(stats["R_cont"]["mu_a"])
                out["R_cont_musp"][i] = float(stats["R_cont"]["mu_sp"])
                out["R_size_mua"][i] = float(stats["R_size"]["mu_a"])
                out["R_size_musp"][i] = float(stats["R_size"]["mu_sp"])
                out["R_sep_mua"][i] = float(stats["R_sep"]["mu_a"])
                out["R_sep_musp"][i] = float(stats["R_sep"]["mu_sp"])
            except Exception:
                continue
        return out

    @staticmethod
    def _summarize(arr):
        a = np.asarray(arr, dtype=np.float64)
        valid = a[np.isfinite(a)]
        return {
            "n_samples": int(a.size),
            "n_valid": int(valid.size),
            "mean": float(np.mean(valid)) if valid.size else None,
            "std": float(np.std(valid)) if valid.size else None,
            "median": float(np.median(valid)) if valid.size else None,
        }

    def evaluate(self, domain, true_mua, true_musp, pred_mua, pred_musp, global_indices, return_per_sample=False):
        geom = self.sim_geom if domain == "sim" else self.exp_geom
        raw = self._compute_batch(geom, true_mua, true_musp, pred_mua, pred_musp, global_indices)
        mua_s = self._summarize(raw["R_csd_mua"])
        musp_s = self._summarize(raw["R_csd_musp"])
        avg_csd = (
            float(0.5 * (mua_s["mean"] + musp_s["mean"]))
            if (mua_s["mean"] is not None and musp_s["mean"] is not None)
            else None
        )
        res = {
            "R_csd": {
                "mu_a": mua_s,
                "mu_sp": musp_s,
                "avg_csd": avg_csd,
            },
            "R_cont": {
                "mu_a": self._summarize(raw["R_cont_mua"]),
                "mu_sp": self._summarize(raw["R_cont_musp"]),
            },
            "R_size": {
                "mu_a": self._summarize(raw["R_size_mua"]),
                "mu_sp": self._summarize(raw["R_size_musp"]),
            },
            "R_sep": {
                "mu_a": self._summarize(raw["R_sep_mua"]),
                "mu_sp": self._summarize(raw["R_sep_musp"]),
            },
        }
        if return_per_sample:
            res["R_csd"]["mu_a_per_sample"] = [
                float(v) if np.isfinite(v) else None for v in raw["R_csd_mua"]
            ]
            res["R_csd"]["mu_sp_per_sample"] = [
                float(v) if np.isfinite(v) else None for v in raw["R_csd_musp"]
            ]
        return res


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data_utils import load_exp_dataset

    pred_path = (
        r"C:\Users\123\.gemini\antigravity\scratch\pel_pipeline"
        r"\runs\decoupling\ResNet50_PEL_coupled\exp_predictions.npz"
    )
    _, y_exp, _, exp16_idx = load_exp_dataset()
    pr = np.load(pred_path)
    y16 = y_exp[exp16_idx]

    ev = RealCSDEvaluator()
    res = ev.evaluate("exp", y16[:, 0], y16[:, 1], pr["pred_mua"], pr["pred_musp"], exp16_idx)
    print("Self-check on ResNet50_PEL_coupled (exp16):")
    print(f"  mu_a  mean={res['R_csd']['mu_a']['mean']:.6f}  std={res['R_csd']['mu_a']['std']:.6f}  med={res['R_csd']['mu_a']['median']:.6f}  valid={res['R_csd']['mu_a']['n_valid']}/16")
    print(f"  mu_sp mean={res['R_csd']['mu_sp']['mean']:.6f}  std={res['R_csd']['mu_sp']['std']:.6f}  med={res['R_csd']['mu_sp']['median']:.6f}  valid={res['R_csd']['mu_sp']['n_valid']}/16")
    print(f"  avg_csd={res['R_csd']['avg_csd']:.6f}")
    print(f"  R_cont mean: mu_a={res['R_cont']['mu_a']['mean']:.4f}, mu_sp={res['R_cont']['mu_sp']['mean']:.4f}")
    print(f"  R_size mean: mu_a={res['R_size']['mu_a']['mean']:.4f}, mu_sp={res['R_size']['mu_sp']['mean']:.4f}")
