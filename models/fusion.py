"""Experimental Transformer fusion for aligned feature sequences."""

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000) / d_model))
        angles = position * frequencies
        pe[:, 0::2] = angles.sin()
        pe[:, 1::2] = angles[:, :d_model // 2].cos()
        self.register_buffer("pe", pe.unsqueeze(1))

    def forward(self, x):
        return self.dropout(x + self.pe[:x.size(0)])


class TransformerModel(nn.Module):
    """Map (time, batch, input_dim) to (batch, output_dim)."""

    def __init__(self, input_dim, hidden_dim, output_dim, nhead, num_layers):
        super().__init__()
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim)
        layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, src):
        if src.ndim != 3:
            raise ValueError("Expected (time, batch, input_dim)")
        encoded = self.pos_encoder(self.embedding(src))
        return self.fc(self.transformer_encoder(encoded)[-1])


if __name__ == "__main__":
    visual = torch.randn(10, 1, 72)
    audio = torch.randn(10, 1, 72)
    model = TransformerModel(144, 64, 144, nhead=4, num_layers=4)
    print(model(torch.cat((visual, audio), dim=-1)).shape)
