import numpy as np
from typing import Sequence, Optional, Union
import matplotlib.pyplot as plt
import os
from datetime import datetime 
try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

def ihht_from_prototypes(
    prototypes: np.ndarray,
    weights: np.ndarray,
    patch_size: int,
    n_channels: int,
    return_analytic: bool = False,
) -> np.ndarray:
    prototypes = np.asarray(prototypes, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    combined = (weights[:, None] * prototypes).sum(axis=0)
    half = patch_size * n_channels
    real_flat = combined[:half]
    imag_flat = combined[half:]
    analytic_signal = (real_flat + 1j * imag_flat).reshape((patch_size, n_channels))
    return analytic_signal if return_analytic else analytic_signal.real

def ihht_time_domain_recon(recon_analytic_all,orig_sample):
    recon_time, ls_weights = ls_combine_imfs(
        recon_analytic_all,
        orig_sample,
        use_shared_weights=False,  # 或 True
    )
    return recon_time, ls_weights


def ihht_time_domain_recon_lasso(
    recon_analytic_all,
    orig_sample,
    alpha: float = 1e-3,
    use_shared_weights: bool = False,
    max_iter: int = 10000,
    tol: float = 1e-4,
):
    """
    使用Lasso回归合并重构后的IMF，得到时域重构信号
    """
    recon_time, lasso_weights = lasso_combine_imfs(
        recon_analytic_all,
        orig_sample,
        alpha=alpha,
        use_shared_weights=use_shared_weights,
        max_iter=max_iter,
        tol=tol,
    )
    return recon_time, lasso_weights

ArrayLike = Union[np.ndarray, "torch.Tensor"]


def _to_numpy(x: ArrayLike) -> np.ndarray:
    if _HAS_TORCH and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def ls_combine_imfs(
    imf_signals: np.ndarray,
    original_signal,
    use_shared_weights: bool = False,
):
    imfs = np.asarray(imf_signals)
    if np.iscomplexobj(imfs):
        imfs_real = imfs.real
    else:
        imfs_real = imfs
    if _HAS_TORCH and isinstance(original_signal, torch.Tensor):
        orig = original_signal.detach().cpu().numpy()
    else:
        orig = np.asarray(original_signal)

    if orig.ndim != 2:
        raise ValueError(
            f"original_signal 必须是 (T, C)，但得到 {orig.shape}"
        )

    n_imfs, T, C = imfs_real.shape
    if orig.shape != (T, C):
        raise ValueError(
            f"维度不匹配：imf_signals 里 T,C = ({T}, {C})，"
            f"但 original_signal 形状为 {orig.shape}"
        )
    if use_shared_weights:
        A = imfs_real.transpose(1, 2, 0).reshape(T * C, n_imfs)
        b = orig.reshape(T * C)  # (T*C,)
        w, *_ = np.linalg.lstsq(A, b, rcond=None)
        recon_flat = A @ w  # (T*C,)
        recon = recon_flat.reshape(T, C)
        return recon, w

    weights = np.zeros((C, n_imfs), dtype=np.float64)
    recon = np.zeros_like(orig, dtype=np.float64)

    for c in range(C):
        A_c = imfs_real[:, :, c].T  # (T, n_imfs)
        b_c = orig[:, c]           # (T,)
        w_c, *_ = np.linalg.lstsq(A_c, b_c, rcond=None)
        weights[c] = w_c
        recon[:, c] = A_c @ w_c    # (T,)

    return recon, weights


def lasso_combine_imfs(
    imf_signals: np.ndarray,
    original_signal,
    alpha: float = 1e-3,
    use_shared_weights: bool = False,
    max_iter: int = 10000,
    tol: float = 1e-4,
):
    if alpha <= 0:
        raise ValueError(f"alpha必须大于0，但得到 {alpha}")
    if max_iter <= 0:
        raise ValueError(f"max_iter必须大于0，但得到 {max_iter}")
    if tol <= 0:
        raise ValueError(f"tol必须大于0，但得到 {tol}")

    try:
        from sklearn.linear_model import Lasso
    except ImportError as exc:
        raise ImportError(
            "使用Lasso重构需要安装scikit-learn。现有最小二乘重构不受影响。"
        ) from exc

    imfs = np.asarray(imf_signals)
    if imfs.ndim != 3:
        raise ValueError(
            f"imf_signals必须是(n_imfs, T, C)，但得到 {imfs.shape}"
        )
    imfs_real = imfs.real if np.iscomplexobj(imfs) else imfs
    imfs_real = np.asarray(imfs_real, dtype=np.float64)

    orig = _to_numpy(original_signal)
    if orig.ndim != 2:
        raise ValueError(f"original_signal必须是(T, C)，但得到 {orig.shape}")
    orig = np.asarray(orig, dtype=np.float64)

    n_imfs, T, C = imfs_real.shape
    if n_imfs == 0:
        raise ValueError("imf_signals至少需要包含一个IMF")
    if orig.shape != (T, C):
        raise ValueError(
            f"维度不匹配：imf_signals里T,C=({T}, {C})，"
            f"但original_signal形状为 {orig.shape}"
        )

    if use_shared_weights:
        A = imfs_real.transpose(1, 2, 0).reshape(T * C, n_imfs)
        b = orig.reshape(T * C)
        model = Lasso(
            alpha=float(alpha),
            fit_intercept=False,
            max_iter=int(max_iter),
            tol=float(tol),
            selection="cyclic",
        )
        model.fit(A, b)
        weights = np.asarray(model.coef_, dtype=np.float64)
        recon = (A @ weights).reshape(T, C)
        return recon, weights

    weights = np.zeros((C, n_imfs), dtype=np.float64)
    recon = np.zeros((T, C), dtype=np.float64)

    for c in range(C):
        A_c = imfs_real[:, :, c].T
        b_c = orig[:, c]
        model = Lasso(
            alpha=float(alpha),
            fit_intercept=False,
            max_iter=int(max_iter),
            tol=float(tol),
            selection="cyclic",
        )
        model.fit(A_c, b_c)
        weights[c] = np.asarray(model.coef_, dtype=np.float64)
        recon[:, c] = A_c @ weights[c]

    return recon, weights


def plot_time_reconstruction(
    original: ArrayLike,
    reconstructed: ArrayLike,
    fs: float = 1.0,
    channels: Optional[Sequence[int]] = None,
    sample_idx: Optional[int] = None,
    title: Optional[str] = None,
    base_dir: str = "./figures",
    run_id: Optional[str] = None,
    show: bool = False,
) -> str:
    orig = _to_numpy(original)
    recon = _to_numpy(reconstructed)

    # 处理 batch 维度
    if orig.ndim == 3:
        if sample_idx is None:
            sample_idx = 0
        orig = orig[sample_idx]
    if recon.ndim == 3:
        if sample_idx is None:
            sample_idx = 0
        recon = recon[sample_idx]

    if orig.shape != recon.shape:
        raise ValueError(
            f"Original and reconstructed shapes must match, got {orig.shape} vs {recon.shape}."
        )

    T, C = orig.shape
    if channels is None:
        channels = [0]
    else:
        channels = list(channels)

    # 合法性检查
    channels = [c for c in channels if 0 <= c < C]
    if not channels:
        raise ValueError("No valid channels to plot.")

    t = np.arange(T) / float(fs)

    n_ch = len(channels)
    fig, axes = plt.subplots(n_ch, 1, figsize=(10, 3 * n_ch), sharex=True)
    if n_ch == 1:
        axes = [axes]

    for ax, ch in zip(axes, channels):
        ax.plot(t, orig[:, ch], label="Original", linewidth=1.2)
        ax.plot(t, recon[:, ch], label="Reconstructed", linestyle="--", linewidth=1.2)
        ax.set_ylabel(f"Channel {ch}")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time" if fs != 1.0 else "Index")

    if title is None:
        title = "Time-domain reconstruction"
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    time_recon_dir = os.path.join(base_dir, "time_recon")
    os.makedirs(time_recon_dir, exist_ok=True)

    if sample_idx is None:
        sample_tag = "single"
    else:
        sample_tag = str(sample_idx)

    ch_str = "-".join(str(c) for c in channels)
    filename = f"{run_id}_sample-{sample_tag}_ch-{ch_str}.png"
    save_path = os.path.join(time_recon_dir, filename)

    fig.savefig(save_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    print(f"[plot_time_reconstruction] saved to: {save_path}")
    return save_path


def plot_imfs_single_channel(
    analytic_imfs: np.ndarray,
    channel: int = 0,
    max_imfs: int = 5,
    fs: float = 1.0,
    base_dir: str = "./figures",
    run_id: Optional[str] = None,
) -> str:
    n_imfs, n_samples, n_channels = analytic_imfs.shape
    if not (0 <= channel < n_channels):
        raise ValueError(f"channel 索引超出范围 0~{n_channels-1}, got {channel}")

    n_to_plot = min(n_imfs, max_imfs)
    imfs_real = analytic_imfs[:, :, channel].real  # (n_imfs, T)

    t = np.arange(n_samples) / float(fs)

    fig = plt.figure(figsize=(12, 2 * (n_to_plot + 1)))
    ax0 = fig.add_subplot(n_to_plot + 1, 1, 1)
    approx_orig = imfs_real.sum(axis=0)
    ax0.plot(t, approx_orig, color="black", label="Sum of IMFs (approx)")
    ax0.set_title(f"Original-like (sum of IMFs) - Channel {channel}")
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Amplitude")
    ax0.grid(True, linestyle=":", alpha=0.5)
    ax0.legend(loc="upper right")

    for i in range(n_to_plot):
        ax = fig.add_subplot(n_to_plot + 1, 1, i + 2)
        ax.plot(t, imfs_real[i, :], label=f"IMF {i + 1}")
        ax.set_title(f"IMF {i + 1} - Channel {channel}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right")

    fig.tight_layout()
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    imfs_dir = os.path.join(base_dir, "imfs")
    os.makedirs(imfs_dir, exist_ok=True)

    filename = f"imfs-{run_id}_ch-{channel}.png"
    save_path = os.path.join(imfs_dir, filename)

    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    print(f"[plot_imfs_single_channel] saved to: {save_path}")
    return save_path
