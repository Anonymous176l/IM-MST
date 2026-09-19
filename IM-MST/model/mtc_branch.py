from __future__ import annotations

import copy
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MarkovStateTransition(nn.Module):

    def __init__(self, n_states: int, feature_dim: int, temperature: float = 0.1, eps: float = 1e-8):
        super().__init__()
        if n_states < 2:
            raise ValueError("n_states must be at least 2")
        if temperature <= 0:
            raise ValueError("temperature must be positive")

        self.n_states = int(n_states)
        self.feature_dim = int(feature_dim)
        self.temperature = float(temperature)
        self.eps = float(eps)

        self.prototypes = nn.Parameter(torch.empty(self.n_states, self.feature_dim))
        self.transition_logits = nn.Parameter(
            2.0 * torch.eye(self.n_states) + 0.1 * torch.randn(self.n_states, self.n_states)
        )
        nn.init.normal_(self.prototypes, mean=0.0, std=1.0 / math.sqrt(self.feature_dim))

    def initialize_prototypes(self, prototypes: Optional[torch.Tensor]) -> None:
        if prototypes is None or tuple(prototypes.shape) != tuple(self.prototypes.shape):
            return
        with torch.no_grad():
            self.prototypes.copy_(prototypes.detach().to(self.prototypes.device, self.prototypes.dtype))

    def forward(self, queries: torch.Tensor) -> Dict[str, torch.Tensor]:
        if queries.ndim != 3:
            raise ValueError(f"queries must have shape [B, N, C], got {tuple(queries.shape)}")

        transition = F.softmax(self.transition_logits, dim=-1)
        observation = F.softmax(
            torch.matmul(queries, self.prototypes.t()) / self.temperature,
            dim=-1,
        )

        batch_size, sequence_length, _ = queries.shape
        uniform = queries.new_full((batch_size, self.n_states), 1.0 / self.n_states)
        previous_posterior = uniform
        priors = []
        posteriors = []
        transition_scores = []

        for patch_index in range(sequence_length):
            prior = uniform if patch_index == 0 else torch.matmul(previous_posterior, transition)
            prior = prior.clamp_min(self.eps)
            prior = prior / prior.sum(dim=-1, keepdim=True)

            posterior = observation[:, patch_index, :] * prior
            posterior = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(self.eps)

            if patch_index == 0:
                kl_score = queries.new_zeros(batch_size)
            else:
                kl_score = torch.sum(
                    posterior
                    * (
                        torch.log(posterior.clamp_min(self.eps))
                        - torch.log(prior.clamp_min(self.eps))
                    ),
                    dim=-1,
                )

            priors.append(prior)
            posteriors.append(posterior)
            transition_scores.append(kl_score)
            previous_posterior = posterior

        prior_sequence = torch.stack(priors, dim=1)
        posterior_sequence = torch.stack(posteriors, dim=1)
        transition_score = torch.stack(transition_scores, dim=1)
        state_readout = torch.matmul(posterior_sequence, self.prototypes)

        return {
            "observation": observation,
            "prior": prior_sequence,
            "posterior": posterior_sequence,
            "state_readout": state_readout,
            "transition_score": transition_score,
            "transition_matrix": transition,
            "prototypes": self.prototypes,
        }


class PatchMTCBranch(nn.Module):
    """Independent MTC branch initialized from, but not shared with, base modules."""

    def __init__(
        self,
        *,
        base_embedding: nn.Module,
        base_encoder: nn.Module,
        base_decoder: nn.Module,
        base_detrender: nn.Module,
        feature_dim: int,
        n_states: int,
        n_heads: int = 8,
        inter_layers: int = 1,
        dropout: float = 0.0,
        temperature: float = 0.1,
        base_prototypes: Optional[torch.Tensor] = None,
        freeze_copied_backbone: bool = False,
    ) -> None:
        super().__init__()
        if inter_layers < 1:
            raise ValueError("inter_layers must be at least 1")
        self.embedding = copy.deepcopy(base_embedding)
        self.encoder = copy.deepcopy(base_encoder)
        self.decoder = copy.deepcopy(base_decoder)
        self.detrender = copy.deepcopy(base_detrender)

        self.patch_norm = nn.LayerNorm(feature_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=n_heads,
            dim_feedforward=feature_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.inter_patch_encoder = nn.TransformerEncoder(layer, num_layers=inter_layers)
        self.inter_patch_norm = nn.LayerNorm(feature_dim)
        self.mst = MarkovStateTransition(n_states, feature_dim, temperature=temperature)
        self.mst.initialize_prototypes(base_prototypes)

        self.set_copied_backbone_trainable(not freeze_copied_backbone)

    @staticmethod
    def _sinusoidal_position(length: int, dim: int, reference: torch.Tensor) -> torch.Tensor:
        position = torch.arange(length, device=reference.device, dtype=reference.dtype).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, device=reference.device, dtype=reference.dtype)
            * (-math.log(10000.0) / dim)
        )
        encoding = reference.new_zeros((1, length, dim))
        encoding[:, :, 0::2] = torch.sin(position * div_term)
        if dim > 1:
            encoding[:, :, 1::2] = torch.cos(position * div_term[: encoding[:, :, 1::2].shape[-1]])
        return encoding

    def set_copied_backbone_trainable(self, trainable: bool) -> None:
        for module in (self.embedding, self.encoder, self.decoder):
            for parameter in module.parameters():
                parameter.requires_grad = bool(trainable)

    def initialize_from_base(
        self,
        *,
        embedding: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        detrender: nn.Module,
        prototypes: Optional[torch.Tensor] = None,
    ) -> None:
        self.embedding.load_state_dict(embedding.state_dict())
        self.encoder.load_state_dict(encoder.state_dict())
        self.decoder.load_state_dict(decoder.state_dict())
        self.detrender.load_state_dict(detrender.state_dict())
        self.mst.initialize_prototypes(prototypes)

    @staticmethod
    def _select(sequence: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        batch_indices = torch.arange(sequence.size(0), device=sequence.device)
        return sequence[batch_indices, positions]

    def forward(self, context: torch.Tensor, target_positions: torch.Tensor) -> Dict[str, torch.Tensor]:
        if context.ndim != 4:
            raise ValueError(f"context must have shape [B, N, L, D], got {tuple(context.shape)}")

        batch_size, patch_count, patch_length, feature_count = context.shape
        positions = target_positions.to(device=context.device, dtype=torch.long).reshape(-1)
        if positions.numel() == 1 and batch_size > 1:
            positions = positions.expand(batch_size)
        if positions.numel() != batch_size:
            raise ValueError("target_positions must contain one index per batch sample")
        if torch.any(positions < 0) or torch.any(positions >= patch_count):
            raise ValueError("target_positions contains an index outside the patch context")

        flat_context = context.reshape(batch_size * patch_count, patch_length, feature_count)
        self.detrender._update_statistics(flat_context)
        normalized = self.detrender(flat_context, "norm")
        time_queries = self.encoder(self.embedding(normalized))
        time_queries = time_queries.reshape(batch_size, patch_count, patch_length, -1)

        patch_tokens = self.patch_norm(time_queries.mean(dim=2))
        patch_tokens = patch_tokens + self._sinusoidal_position(
            patch_count, patch_tokens.size(-1), patch_tokens
        )
        patch_queries = self.inter_patch_norm(self.inter_patch_encoder(patch_tokens))
        state = self.mst(patch_queries)

        target_time_queries = self._select(time_queries, positions)
        target_state = self._select(state["state_readout"], positions)
        target_transition_score = self._select(state["transition_score"], positions)
        state_context = target_state.unsqueeze(1).expand(-1, patch_length, -1)

        reconstruction = self.decoder(torch.cat((target_time_queries, state_context), dim=-1))
        reconstruction = self.detrender(reconstruction, "denorm")

        return {
            "out": reconstruction,
            "queries": patch_queries,
            "target_queries": self._select(patch_queries, positions),
            "transition_score": target_transition_score,
            "transition_score_sequence": state["transition_score"],
            "observation": state["observation"],
            "prior": state["prior"],
            "posterior": state["posterior"],
            "state_readout": state["state_readout"],
            "transition_matrix": state["transition_matrix"],
            "prototypes": state["prototypes"],
        }
