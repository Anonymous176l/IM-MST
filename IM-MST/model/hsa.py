"""
Hilbert Spectral Analysis (HSA) for window-level patches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class HSAResult:
    """Window-level output of the local HSA filter."""

    entropies: np.ndarray
    trusted_mask: np.ndarray
    local_means: np.ndarray
    local_stds: np.ndarray
    context_starts: np.ndarray
    context_ends: np.ndarray


class HilbertSpectralAnalysis:
    def __init__(
        self,
        fs: float = 1.0,
        context_size: int = 11,
        sigma_threshold: float = 3.0,
        freq_bins: int = 128,
        eps: float = 1e-12,
    ) -> None:
        if fs <= 0:
            raise ValueError(f"fs must be positive, got {fs}.")
        if context_size < 11:
            raise ValueError(
                "context_size must be at least 11 (target patch + 10 neighbours)."
            )
        if sigma_threshold <= 0:
            raise ValueError(
                f"sigma_threshold must be positive, got {sigma_threshold}."
            )
        if freq_bins < 2:
            raise ValueError(f"freq_bins must be at least 2, got {freq_bins}.")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}.")

        self.fs = float(fs)
        self.context_size = int(context_size)
        self.sigma_threshold = float(sigma_threshold)
        self.freq_bins = int(freq_bins)
        self.eps = float(eps)

    def build_hilbert_spectrum(
        self,
        inst_amp: np.ndarray,
        inst_freq: np.ndarray,
    ) -> np.ndarray:
        amp = np.asarray(inst_amp, dtype=np.float64)
        freq = np.asarray(inst_freq, dtype=np.float64)
        if amp.shape != freq.shape:
            raise ValueError(
                "inst_amp and inst_freq must have identical shapes; "
                f"got {amp.shape} and {freq.shape}."
            )
        if amp.ndim != 3:
            raise ValueError(
                "inst_amp and inst_freq must have shape (n_imfs, patch_size, "
                f"n_channels); got {amp.shape}."
            )

        _, patch_size, _ = amp.shape
        spectrum = np.zeros((self.freq_bins, patch_size), dtype=np.float64)
        if amp.size == 0:
            return spectrum

        freq_max = self.fs / 2.0
        valid = (
            np.isfinite(amp)
            & np.isfinite(freq)
            & (amp >= 0.0)
            & (freq >= 0.0)
        )
        if not np.any(valid):
            return spectrum

        imf_idx, time_idx, channel_idx = np.nonzero(valid)
        valid_freq = np.clip(
            freq[imf_idx, time_idx, channel_idx], 0.0, freq_max
        )
        valid_energy = np.square(amp[imf_idx, time_idx, channel_idx])
        bin_idx = np.floor(valid_freq / freq_max * self.freq_bins).astype(np.int64)
        bin_idx = np.clip(bin_idx, 0, self.freq_bins - 1)
        np.add.at(spectrum, (bin_idx, time_idx), valid_energy)
        return spectrum

    def spectral_entropy(
        self,
        inst_amp: np.ndarray,
        inst_freq: np.ndarray,
    ) -> float:

        spectrum = self.build_hilbert_spectrum(inst_amp, inst_freq)
        total_energy = float(np.sum(spectrum))
        if not np.isfinite(total_energy) or total_energy <= self.eps:
            return 0.0

        normalized = spectrum.reshape(-1) / total_energy
        positive = normalized > 0.0
        probabilities = normalized[positive]
        return float(-np.sum(probabilities * np.log(probabilities + self.eps)))

    def entropies_from_hht_results(self, results: Sequence[Tuple]) -> np.ndarray:

        entropies = []
        for result in results:
            if len(result) != 4:
                raise ValueError(
                    "Each HHT result must be (imfs, analytic_imfs, inst_amp, "
                    "inst_freq)."
                )
            _imfs, _analytic_imfs, inst_amp, inst_freq = result
            entropies.append(self.spectral_entropy(inst_amp, inst_freq))
        return np.asarray(entropies, dtype=np.float64)

    def trusted_patches(
        self,
        entropies: Sequence[float],
        segment_ids: Optional[Sequence[int]] = None,
    ) -> HSAResult:

        values = np.asarray(entropies, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"entropies must be one-dimensional, got {values.shape}.")
        num_patches = int(values.size)
        if num_patches == 0:
            raise ValueError("entropies must contain at least one patch.")

        if segment_ids is None:
            segments = np.zeros(num_patches, dtype=np.int64)
        else:
            segments = np.asarray(segment_ids)
            if segments.shape != values.shape:
                raise ValueError(
                    "segment_ids must have the same shape as entropies; "
                    f"got {segments.shape} and {values.shape}."
                )

        trusted = np.zeros(num_patches, dtype=bool)
        means = np.full(num_patches, np.nan, dtype=np.float64)
        stds = np.full(num_patches, np.nan, dtype=np.float64)
        starts = np.full(num_patches, -1, dtype=np.int64)
        ends = np.full(num_patches, -1, dtype=np.int64)

        run_start = 0
        while run_start < num_patches:
            run_end = run_start + 1
            while run_end < num_patches and segments[run_end] == segments[run_start]:
                run_end += 1
            run_length = run_end - run_start
            if run_length < self.context_size:
                raise ValueError(
                    "Each contiguous sequence must contain at least "
                    f"context_size={self.context_size} patches; found {run_length} "
                    f"at indices [{run_start}, {run_end})."
                )

            for index in range(run_start, run_end):
                local_index = index - run_start
                half_left = (self.context_size - 1) // 2
                local_start = local_index - half_left
                local_start = max(0, min(local_start, run_length - self.context_size))
                start = run_start + local_start
                end = start + self.context_size

                context = values[start:end]
                finite_context = context[np.isfinite(context)]
                starts[index] = start
                ends[index] = end
                if finite_context.size < 2 or not np.isfinite(values[index]):
                    continue

                mean = float(np.mean(finite_context))
                std = float(np.std(finite_context, ddof=0))
                means[index] = mean
                stds[index] = std
                trusted[index] = (
                    abs(float(values[index]) - mean)
                    <= self.sigma_threshold * std + self.eps
                )

            run_start = run_end

        return HSAResult(
            entropies=values,
            trusted_mask=trusted,
            local_means=means,
            local_stds=stds,
            context_starts=starts,
            context_ends=ends,
        )
