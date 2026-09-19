import torch
import torch.nn as nn
import torch.nn.functional as F

from .attn_layer import AttentionLayer
from .embedding import TokenEmbedding, InputEmbedding

from .TransitionMemoryModule import TransitionMemoryModule
from .Normalizer import Detrender
from .mtc_branch import PatchMTCBranch


"""Transformer reconstruction backbone and MTC state-transition modules."""

class EncoderLayer(nn.Module):

    def __init__(self, attn, d_model, d_ff=None, dropout=0.1, activation='relu'):
        super(EncoderLayer, self).__init__()

        d_ff = d_ff if d_ff is not None else 4 * d_model

        self.attn_layer = attn

        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)

        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)

        self.norm1 = nn.LayerNorm(d_model)

        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(p=dropout)

        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(self, x):
        out = self.attn_layer(x)

        x = x + self.dropout(out)

        y = x = self.norm1(x)

        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))

        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y)  

class Encoder(nn.Module):

    def __init__(self, attn_layers, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)

        self.norm = norm_layer

    def forward(self, x):
        for attn_layer in self.attn_layers:
            x = attn_layer(x)

        if self.norm is not None:
            x = self.norm(x)

        return x

class Decoder(nn.Module):

    def __init__(self, d_model, c_out, d_ff=None, activation='relu', dropout=0.1):
        super(Decoder, self).__init__()

        self.out_linear = nn.Linear(d_model, c_out)

        d_ff = d_ff if d_ff is not None else 4 * d_model

        self.decoder_layer1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)

        self.decoder_layer2 = nn.Conv1d(in_channels=d_ff, out_channels=c_out, kernel_size=1)

        self.activation = F.relu if activation == 'relu' else F.gelu
        self.dropout = nn.Dropout(p=dropout)
        self.batchnorm = nn.BatchNorm1d(d_ff)

    def forward(self, x):
        out = self.out_linear(x)
        return out      # N x L x c_out

class TransformerVar(nn.Module):
    def __init__(self, patch_size, enc_in, c_out, n_memory, shrink_thres=0, \
                 d_model=512, n_heads=8, e_layers=3, d_ff=512, dropout=0.0, activation='gelu', \
                 device=None, memory_init_embedding=None, memory_initial=False, phase_type=None, dataset_name=None,
                 enable_transition=False, mtc_branch_weight=0.0, mtc_inter_layers=1,
                 mtc_temperature=0.1, mtc_freeze_copied_backbone=False,
                 mtc_freeze_base=False):
        super(TransformerVar, self).__init__()

        self.detrender = Detrender(num_features=enc_in, gamma=0.99)
        if device is not None:
            self.detrender = self.detrender.to(device)

        self.memory_initial = memory_initial
        self.enable_transition = enable_transition
        if not self.enable_transition:
            raise ValueError("IM-MST requires enable_transition=True")
        self.mtc_branch_weight = float(mtc_branch_weight)
        self.mtc_freeze_base = bool(mtc_freeze_base and self.mtc_branch_weight > 0)
        if self.mtc_branch_weight < 0:
            raise ValueError("mtc_branch_weight must be non-negative")

        self.embedding = InputEmbedding(in_dim=enc_in, d_model=d_model, dropout=dropout, device=device)   # N x L x C(=d_model)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(patch_size, d_model, n_heads, dropout=dropout), d_model, d_ff, dropout=dropout, activation=activation
                ) for _ in range(e_layers)
            ],
            norm_layer = nn.LayerNorm(d_model)
        )

        self.mem_module = TransitionMemoryModule(
            n_memory=n_memory,
            fea_dim=d_model,
            shrink_thres=shrink_thres,
            phase_type=phase_type,
            temp=0.1
        )
        if phase_type == 'second_train' and memory_init_embedding is not None:
             with torch.no_grad():
                if self.mem_module.mem.shape == memory_init_embedding.shape:
                    self.mem_module.mem.data.copy_(memory_init_embedding)
        if device is not None:
            self.mem_module = self.mem_module.to(device)

        self.weak_decoder = Decoder(2* d_model, c_out, d_ff=d_ff, activation='gelu', dropout=0.1)

        self.mtc_branch = None
        if self.mtc_branch_weight > 0:
            base_prototypes = getattr(self.mem_module, 'mem', None)
            self.mtc_branch = PatchMTCBranch(
                base_embedding=self.embedding,
                base_encoder=self.encoder,
                base_decoder=self.weak_decoder,
                base_detrender=self.detrender,
                feature_dim=d_model,
                n_states=n_memory,
                n_heads=n_heads,
                inter_layers=mtc_inter_layers,
                dropout=dropout,
                temperature=mtc_temperature,
                base_prototypes=base_prototypes,
                freeze_copied_backbone=mtc_freeze_copied_backbone,
            )
            if self.mtc_freeze_base:
                self._freeze_base_branch()

    def _freeze_base_branch(self):
        for module in (self.embedding, self.encoder, self.mem_module, self.weak_decoder):
            for parameter in module.parameters():
                parameter.requires_grad = False
        if hasattr(self.mem_module, 'phase_type'):
            self.mem_module.phase_type = 'test'

    def initialize_mtc_from_base(self):
        if self.mtc_branch is None:
            return
        self.mtc_branch.initialize_from_base(
            embedding=self.embedding,
            encoder=self.encoder,
            decoder=self.weak_decoder,
            detrender=self.detrender,
            prototypes=getattr(self.mem_module, 'mem', None),
        )

    def forward(self, x, compute_mtc=True):
        mtc_context = None
        mtc_target_position = None
        if isinstance(x, dict):
            mtc_context = x['context']
            mtc_target_position = x['target_position']
            x = x['target']

        if not self.mtc_freeze_base:
            self.detrender._update_statistics(x)
        x = self.detrender(x, 'norm')
        x = self.embedding(x)   
        queries = out = self.encoder(x) 
        outputs = self.mem_module(out)

        out = outputs['output']
        attn = outputs['attn']

        if 'memory' in outputs:
            memory_item_embedding = outputs['memory']
            mem = outputs['memory']
        else:
            memory_item_embedding = outputs.get('memory_init_embedding')
            mem = self.mem_module.mem

        trans_matrix = outputs.get('trans_matrix', None)

        if self.memory_initial:
            return {"out":out, "memory_item_embedding":None, "queries":queries, "mem":mem}
        else:
            out = self.weak_decoder(out)
            out = self.detrender(out, 'denorm')

            result = {
                "out": out,
                "memory_item_embedding": memory_item_embedding,
                "queries": queries,
                "mem": mem,
                "attn": attn,
                "trans_matrix": trans_matrix
            }
            if self.mtc_branch is not None and compute_mtc:
                if mtc_context is None or mtc_target_position is None:
                    raise ValueError(
                        "The patch-level MTC branch requires contextual input. "
                        "Build loaders with mtc_context_size > 0."
                    )
                result['mtc'] = self.mtc_branch(mtc_context, mtc_target_position)
            return result
