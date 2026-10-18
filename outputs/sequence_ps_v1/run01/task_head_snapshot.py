"""Small task head for frozen real protein embeddings; optional PyTorch runtime.

Never imported by the rule-based customer path. A randomly initialized instance
cannot emit a customer score through predict(). Training uses forward() explicitly.
"""
from __future__ import annotations

import torch
from torch import nn


class SequenceHead(nn.Module):
    def __init__(self, input_dim: int = 480, hidden_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.task_trained = False

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> torch.Tensor:
        if not self.task_trained:
            raise RuntimeError("No fitted task weights: refusing random customer scores")
        self.eval()
        return self(features).sigmoid()
