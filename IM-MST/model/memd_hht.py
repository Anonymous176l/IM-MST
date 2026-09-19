import contextlib
import io
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from pysdkit import MEMD
import concurrent.futures as cf
import multiprocessing as mp
from scipy.signal import hilbert
import matplotlib.pyplot as plt
import os
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
_MEMD_POOL: Optional[cf.ProcessPoolExecutor] = None
_MEMD_POOL_WORKERS: int = 0


def _init_worker(cpu_ids, pin_mode: str):
    try:
        if pin_mode == "none":
            return

        cpu_ids = list(cpu_ids)
        if not cpu_ids:
            return

        if pin_mode == "all":
            os.sched_setaffinity(0, set(cpu_ids))

        elif pin_mode == "round_robin":
            # multiprocessing 会给进程一个 identity: (1..N)
            ident = mp.current_process()._identity
            idx = (ident[0] - 1) if ident else (os.getpid() % len(cpu_ids))
            os.sched_setaffinity(0, {cpu_ids[idx % len(cpu_ids)]})
        aff = sorted(os.sched_getaffinity(0))
        print(f"[hht-worker] pid={os.getpid()} affinity={aff}")

    except Exception as e:
        print(f"[hht-worker] pid={os.getpid()} setaffinity failed: {e}")

def _memd_one_sample(x_np: np.ndarray, fs: float, max_imf: int):
    x_np = x_np.T
    C = x_np.shape[0]
    memd = MEMD(n_dir=max(6, 2 * C))
    with contextlib.redirect_stdout(io.StringIO()):
        imfs = memd.fit_transform(x_np)
    if max_imf is not None and max_imf > 0 and imfs.shape[0] > max_imf:
        imfs = imfs[:max_imf]

    analytic = hilbert(imfs, axis=1)
    inst_amp = np.abs(analytic)
    phase = np.unwrap(np.angle(analytic), axis=1)
    dphi = np.diff(phase, axis=1)
    inst_freq = np.concatenate([dphi[:, :1, :] / (2*np.pi) * fs,
                                dphi / (2*np.pi) * fs], axis=1)
    return imfs, analytic, inst_amp, inst_freq

# ======== 全局进程池（长驻） ========
def get_memd_pool(num_workers: int) -> cf.ProcessPoolExecutor:
    global _MEMD_POOL, _MEMD_POOL_WORKERS

    num_workers = max(1, int(num_workers))
    if _MEMD_POOL is not None and _MEMD_POOL_WORKERS == num_workers:
        return _MEMD_POOL
    if _MEMD_POOL is not None:
        _MEMD_POOL.shutdown(wait=True)
        _MEMD_POOL = None

    ctx = mp.get_context("fork")
    _MEMD_POOL = cf.ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=ctx,
    )
    _MEMD_POOL_WORKERS = num_workers
    return _MEMD_POOL

def _memd_hht_worker(
    args: Tuple[np.ndarray, float, Optional[int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    signals, fs, max_imf = args
    print(f"[worker] pid={os.getpid()}")
    C = signals.shape[0]
    memd_model = MEMD(n_dir=max(6, 2 * C))
    with contextlib.redirect_stdout(io.StringIO()):
        imfs_raw = memd_model.fit_transform(signals)
    n_imfs_raw, n_samples, n_channels = imfs_raw.shape
    if max_imf is not None and 0 < max_imf < n_imfs_raw:
        imfs = imfs_raw[:max_imf, :, :]
        n_imfs = max_imf
    else:
        imfs = imfs_raw
        n_imfs = n_imfs_raw

    analytic_imfs = np.empty((n_imfs, n_samples, n_channels), dtype=np.complex128)
    inst_amp = np.empty((n_imfs, n_samples, n_channels), dtype=np.float64)
    inst_freq = np.empty((n_imfs, n_samples, n_channels), dtype=np.float64)

    for i in range(n_imfs):
        for ch in range(n_channels):
            imf_1d = imfs[i, :, ch]
            analytic = hilbert(imf_1d)
            analytic_imfs[i, :, ch] = analytic
            inst_amp[i, :, ch] = np.abs(analytic)
            phase = np.unwrap(np.angle(analytic))
            dphi = np.diff(phase, prepend=phase[0])
            inst_freq[i, :, ch] = dphi * (fs / (2.0 * np.pi))

    return imfs, analytic_imfs, inst_amp, inst_freq


class MemdHHT(nn.Module):
    def __init__(self, fs=1.0, max_imf=3, num_workers=0,
                 cpu_ids=None, pin_mode="round_robin", mp_start="fork"):
        self.fs = fs
        self.max_imf = max_imf
        self.num_workers = int(num_workers) if num_workers else 0
        self.cpu_ids = list(cpu_ids) if cpu_ids is not None else list(range(os.cpu_count() or 1))
        self.pin_mode = pin_mode
        self.mp_start = mp_start
        self.pool = None
        if self.num_workers > 0:
            ctx = mp.get_context(self.mp_start)
            self.pool = ctx.Pool(
                processes=self.num_workers,
                initializer=_init_worker,
                initargs=(self.cpu_ids, self.pin_mode),
                maxtasksperchild=50,
            )

    def __call__(self, batch_x):
        if hasattr(batch_x, "detach"):
            x = batch_x.detach().cpu().numpy()
        else:
            x = np.asarray(batch_x)

        B = x.shape[0]
        tasks = [(x[i], self.fs, self.max_imf) for i in range(B)]

        if self.pool is None:
            return [_memd_one_sample(*t) for t in tasks]
        return self.pool.starmap(_memd_one_sample, tasks)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def forward(
        self, x: torch.Tensor
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        if x.ndim != 3:
            raise ValueError(
                f"Input tensor must be 3D (batch, seq_len, channels); got shape {x.shape}."
            )

        batch_size, seq_len, n_channels = x.shape
        windows = [x[i].detach().cpu().numpy().T for i in range(batch_size)]
        if self.num_workers <= 1 or batch_size == 1:
            results = [
                _memd_hht_worker((w, self.fs, self.max_imf))
                for w in windows
            ]
            return results

        # ===== 多进程模式：使用全局长驻进程池 =====
        pool = get_memd_pool(self.num_workers)
        tasks = [(w, self.fs, self.max_imf) for w in windows]
        results = list(pool.map(_memd_hht_worker, tasks, chunksize=1))

        return results

    def _process_window(
        self, signals: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        C = signals.shape[0]
        memd_model = MEMD(n_dir=max(6, 2 * C))
        with contextlib.redirect_stdout(io.StringIO()):
            imfs_raw = memd_model.fit_transform(signals)
        n_imfs_raw, n_samples, n_channels= imfs_raw.shape
        # print("imfs_raw的形状:", imfs_raw.shape)

        if self.max_imf is not None and 0 < self.max_imf < n_imfs_raw:
            imfs = imfs_raw[:self.max_imf, :, :]
            n_imfs = self.max_imf
        else:
            imfs = imfs_raw
            n_imfs = n_imfs_raw
        analytic_imfs = np.empty((n_imfs, n_samples, n_channels), dtype=np.complex128)
        inst_amp = np.empty((n_imfs, n_samples, n_channels), dtype=np.float64)
        inst_freq = np.empty((n_imfs, n_samples, n_channels), dtype=np.float64)

        for i in range(n_imfs):
            for ch in range(n_channels):
                imf_1d = imfs[i, :, ch]
                analytic = hilbert(imf_1d)
                analytic_imfs[i, :, ch] = analytic
                inst_amp[i, :, ch] = np.abs(analytic)
                phase = np.unwrap(np.angle(analytic))
                dphi = np.diff(phase, prepend=phase[0])
                inst_freq[i, :, ch] = dphi * (self.fs / (2.0 * np.pi))

        return imfs, analytic_imfs, inst_amp, inst_freq

def plot_imf_all_channels(imfs: np.ndarray, imf_index: int = 0) -> None:
    import matplotlib.pyplot as plt

    n_channels = imfs.shape[2]
    plt.figure(figsize=(12, 2 * n_channels))
    for ch in range(n_channels):
        plt.subplot(n_channels, 1, ch + 1)
        plt.plot(imfs[imf_index, :, ch])
        plt.title(f"IMF {imf_index + 1} - Channel {ch}")
    plt.tight_layout()
    plt.show()

def plot_imfs_single_channel(
    signals: np.ndarray, imfs: np.ndarray, channel: int = 0, max_imfs: int = 5
) -> None:
    total_imfs = imfs.shape[0]
    n_to_plot = min(total_imfs, max_imfs)
    n_samples = signals.shape[1]
    plt.figure(figsize=(12, 2 * (n_to_plot + 1)))
    plt.subplot(n_to_plot + 1, 1, 1)
    plt.plot(signals[channel], color="black")
    plt.title(f"Original Signal - Channel {channel}")
    for k in range(n_to_plot):
        plt.subplot(n_to_plot + 1, 1, k + 2)
        plt.plot(imfs[k, :, channel])
        plt.title(f"IMF {k + 1}")

    plt.tight_layout()
    plt.show()

def plot_hilbert_spectrum(
    inst_amp: np.ndarray,
    inst_freq: np.ndarray,
    fs: float,
    channel: int = 0,
    fmax: Optional[float] = None,
    cmap: str = "jet",
) -> None:
    
    import matplotlib.pyplot as plt

    n_imfs, n_samples, _ = inst_amp.shape
    t = np.arange(n_samples) / fs
    if fmax is None:
        fmax = fs / 4.0
    freq_bins = 400
    freq_grid = np.linspace(0.0, fmax, freq_bins)
    H = np.zeros((freq_bins, n_samples))
    for k in range(n_imfs):
        f = inst_freq[k, :, channel]
        a = inst_amp[k, :, channel]
        mask = (f >= 0.0) & (f <= fmax)
        f_valid = f[mask]
        a_valid = a[mask]
        t_idx = np.where(mask)[0]
        bin_idx = np.minimum(
            (f_valid / fmax * (freq_bins - 1)).astype(int), freq_bins - 1
        )
        H[bin_idx, t_idx] += a_valid
    plt.figure(figsize=(12, 6))
    plt.imshow(
        H,
        extent=[t[0], t[-1], 0.0, fmax],
        aspect="auto",
        origin="lower",
        cmap=cmap,
    )
    plt.colorbar(label="Instantaneous Amplitude")
    plt.ylabel("Frequency (Hz)")
    plt.xlabel("Time (s)")
    plt.title(f"Hilbert Spectrum (Channel {channel})")
    plt.tight_layout()
    plt.show()
