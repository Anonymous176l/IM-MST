from __future__ import absolute_import, print_function
import torch
import torch.nn as nn
from torch.nn import functional as F
import math

class TransitionMemoryModule(nn.Module):
    def __init__(self, n_memory, fea_dim, shrink_thres=0.0025, phase_type=None, temp=0.1):
        super(TransitionMemoryModule, self).__init__()
        self.n_memory = n_memory
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        self.phase_type = phase_type
        self.temp = temp

        self.mem = nn.Parameter(torch.empty(n_memory, fea_dim))
        self.U = nn.Linear(fea_dim, fea_dim)
        self.W = nn.Linear(fea_dim, fea_dim)

        self.trans_logits = nn.Parameter(torch.eye(n_memory) * 2.0 + torch.randn(n_memory, n_memory) * 0.1)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.mem.size(1))
        self.mem.data.uniform_(-stdv, stdv)

    def get_transition_matrix(self):
        return F.softmax(self.trans_logits, dim=1)

    def hard_shrink_relu(self, input, lambd=0, epsilon=1e-12):
        output = (F.relu(input - lambd) * input) / (torch.abs(input - lambd) + epsilon)
        return output

    def get_attn_score(self, query, memory):
        score = torch.matmul(query, memory.t()) / self.temp

        attn = F.softmax(score, dim=1)

        if self.shrink_thres > 0:
            attn = self.hard_shrink_relu(attn, lambd=self.shrink_thres)
            attn = F.normalize(attn, p=1, dim=1)

        return attn

    def read(self, query):
        attn = self.get_attn_score(query, self.mem)

        mem_readout = torch.matmul(attn, self.mem)  # (B*L, C)

        output = torch.cat((query, mem_readout), dim=1)

        return output, attn

    def update(self, query, attn):
        query_detached = query.detach()
        attn_detached = attn.detach() # (B*L, N)

        candidate_mem = torch.matmul(attn_detached.t(), query_detached) # (N, C)

        denom = torch.sum(attn_detached, dim=0, keepdim=True).t() + 1e-6 # (N, 1)
        candidate_mem = candidate_mem / denom

        update_gate = torch.sigmoid(self.U(self.mem) + self.W(candidate_mem))

        self.mem.data = (1 - update_gate) * self.mem.data + update_gate * candidate_mem

    def forward(self, query, x_lengths=None):
        batch_size, seq_len, dim = query.size()

        query_flat = query.contiguous().view(-1, dim)

        if self.training and self.phase_type!= 'test':
             attn_for_update = self.get_attn_score(query_flat, self.mem)
             self.update(query_flat, attn_for_update)

        output_flat, attn_flat = self.read(query_flat)

        output = output_flat.view(batch_size, seq_len, 2 * dim)
        attn = attn_flat.view(batch_size, seq_len, self.n_memory)

        return {
            "output": output,          
            "attn": attn,              
            "memory": self.mem,        
            "trans_matrix": self.get_transition_matrix()
        }
