"""Tiny interview-level attention, with a matched mean-pooling MLP control."""
import math
import torch
from torch import nn

class InterviewModel(nn.Module):
    def __init__(self, stats_dim, attention=True, width=64, layers=2, heads=2, dropout=0.1, input_dim=384, hidden=32):
        super().__init__()
        self.attention = attention
        self.project = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, width), nn.GELU())
        if attention:
            block = nn.TransformerEncoderLayer(width, heads, dim_feedforward=128,
                                               dropout=dropout, batch_first=True,
                                               activation='gelu', norm_first=True)
            self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
            self.score = nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1))
            self.final_norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width + stats_dim, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, answers, padding, stats, return_weights=False):
        """padding=True marks padding, never a real answer."""
        x = self.project(answers)
        if self.attention:
            length, width = x.shape[1:]
            position = torch.arange(length, device=x.device, dtype=x.dtype).unsqueeze(1)
            frequency = torch.exp(torch.arange(0, width, 2, device=x.device, dtype=x.dtype)
                                  * (-math.log(10000.0) / width))
            pos = torch.zeros(length, width, device=x.device, dtype=x.dtype)
            pos[:, 0::2], pos[:, 1::2] = torch.sin(position*frequency), torch.cos(position*frequency)
            x = self.final_norm(self.encoder(x + pos, src_key_padding_mask=padding))
            logits = self.score(x).squeeze(-1).masked_fill(padding, float('-inf'))
            weights = torch.softmax(logits, dim=1)
        else:
            weights = (~padding).to(x.dtype)
            weights = weights / weights.sum(dim=1, keepdim=True)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)
        prediction = self.head(torch.cat([pooled, stats], dim=1)).squeeze(-1)
        return (prediction, weights) if return_weights else prediction
