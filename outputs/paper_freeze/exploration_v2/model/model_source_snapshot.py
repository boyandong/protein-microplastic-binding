"""Conditional latent interaction heads for an isolated simulation pilot."""
import torch
from torch import nn


class InteractionHead(nn.Module):
    def __init__(self, input_dim=480, n_materials=4, state_dim=32, material_dim=8, global_encoder=False, dropout=0.1):
        super().__init__()
        self.projection = nn.Linear(input_dim, state_dim)
        self.material = nn.Embedding(n_materials, material_dim)
        self.condition = nn.Linear(material_dim, state_dim * 2)
        self.global_encoder = global_encoder
        if global_encoder:
            self.cls = nn.Parameter(torch.randn(1, 1, state_dim) * 0.02)
            layer = nn.TransformerEncoderLayer(state_dim, 4, 64, dropout=dropout, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.readout = nn.Sequential(nn.Linear(state_dim + material_dim, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))
        self.task_trained = False

    def forward(self, tokens, material):
        if self.global_encoder:
            projected = self.projection(tokens)
            sequence = torch.cat([self.cls.expand(len(tokens), -1, -1), projected], dim=1)
            protein = self.encoder(sequence)[:, 0]
        else:
            protein = self.projection(tokens.mean(dim=1))
        material_state = self.material(material)
        gamma, beta = self.condition(material_state).chunk(2, dim=-1)
        interaction = torch.tanh(protein * (1 + torch.tanh(gamma)) + beta)
        return self.readout(torch.cat([interaction, material_state], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def predict(self, tokens, material):
        if not self.task_trained:
            raise RuntimeError("Refusing an untrained simulation score")
        self.eval()
        return self(tokens, material)
