"""Prototype-based reconstruction components for the IMR branch."""

import torch
import torch.nn as nn
import numpy as np
from torch.nn import functional as F
from typing import Optional

class IntrinsicModePrototypeBank(nn.Module):
    def __init__(self, num_prototypes, input_dim, memory_size, gate_lambda=0.01):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.prototype_memory = nn.Parameter(torch.randn(num_prototypes, input_dim).float())
        self.gate_lambda = gate_lambda

    def forward(self, inputs, update=False):
        distances = self.compute_distances(inputs)
        nearest_prototypes = torch.argmin(distances, dim=-1)
        reconstructed_inputs = self.prototype_memory[nearest_prototypes]
        if update:
            self.update_prototypes(inputs, nearest_prototypes)
        return reconstructed_inputs

    def compute_distances(self, inputs):
        inputs = inputs.to(self.prototype_memory.dtype)
        distances = torch.cdist(inputs, self.prototype_memory)
        return distances

    def update_prototypes(self, inputs, nearest_prototypes):
        for i in range(self.num_prototypes):
            assigned_inputs = inputs[nearest_prototypes == i]
            if assigned_inputs.shape[0] > 0:
                new_prototype = assigned_inputs.mean(dim=0)
                gate_value = torch.sigmoid(self.gate_lambda * (new_prototype - self.prototype_memory[i])).mean()
                self.prototype_memory.data[i] = self.prototype_memory[i].data * (1 - gate_value) + new_prototype * gate_value

    def compute_attention(self, queries: torch.Tensor, top_k: Optional[int] = None) -> tuple:
        if queries.ndim == 1:
            queries = queries.unsqueeze(0)
        queries = queries.to(self.prototype_memory.dtype)
        queries_norm = F.normalize(queries, p=2, dim=-1)
        prototypes_norm = F.normalize(self.prototype_memory, p=2, dim=-1)
        sims = torch.mm(queries_norm, prototypes_norm.t())
        if top_k is not None and top_k < self.num_prototypes:
            values, indices = torch.topk(sims, k=top_k, dim=-1)
        else:
            values = sims
            indices = torch.argsort(sims, dim=-1, descending=True)

        weights = F.softmax(values, dim=-1)
        return indices, weights

class IMRPrototypeReconstructor(nn.Module):
    def __init__(self, input_dim, num_prototypes, memory_size):
        super().__init__()

        self.prototype_library = IntrinsicModePrototypeBank(num_prototypes, input_dim, memory_size)

        self.decoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)  # Reconstructing to the input dimension
        )

    def forward(self, inputs, update=False):
        reconstructed_inputs = self.prototype_library(inputs, update)
        reconstructed_inputs = self.decoder(reconstructed_inputs)
        return reconstructed_inputs

    def attention_reconstruct(self, inputs: torch.Tensor, top_k: Optional[int] = None) -> tuple:
        idxs, weights = self.prototype_library.compute_attention(inputs, top_k=top_k)
        selected = self.prototype_library.prototype_memory[idxs]
        recon = (weights.unsqueeze(-1) * selected).sum(dim=1)
        return recon, idxs, weights

    def train_prototype_library(self, inputs, update=True):
        self.prototype_library(inputs, update)

    def reconstruct_analytic_signal(
        self, query_flat: torch.Tensor, top_k: int, patch_size: int, n_channels: int
    ) -> tuple:
        weighted, indices, weights = self.attention_reconstruct(query_flat, top_k)
        half = patch_size * n_channels
        real_flat = weighted[:, :half]
        imag_flat = weighted[:, half:]
        real_np = real_flat.detach().cpu().numpy()
        imag_np = imag_flat.detach().cpu().numpy()
        analytic_np = real_np + 1j * imag_np
        analytic_np = analytic_np.reshape((-1, patch_size, n_channels))
        return analytic_np, indices, weights
