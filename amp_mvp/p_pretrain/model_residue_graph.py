"""Edge-Biased Residue-Graph Transformer for real peptides (sequence blocks + chemical mods + crosslink edges)."""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class EdgeBiasedTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        # Pairwise edge biases per attention head
        self.dist_bias = nn.Embedding(10, n_heads)
        self.bond_bias = nn.Embedding(4, n_heads)
        self.chiral_bias = nn.Embedding(4, n_heads)

        # Direct chemical crosslink residual gate (non-backbone covalent shortcuts)
        self.crosslink_msg = nn.Linear(d_model, d_model)
        self.crosslink_gate = nn.Parameter(torch.zeros(1))

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        dist_bucket: torch.Tensor,
        bond_type: torch.Tensor,
        chiral_pair: torch.Tensor,
    ) -> torch.Tensor:
        # x: (B, L, D), pad_mask: (B, L) True where valid token
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, L, H, d_head)
        q = q.transpose(1, 2)  # (B, H, L, d_head)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        pair_b = (
            self.dist_bias(dist_bucket)
            + self.bond_bias(bond_type)
            + self.chiral_bias(chiral_pair)
        ).permute(0, 3, 1, 2)  # (B, H, L, L)
        scores = scores + pair_b

        key_invalid = (~pad_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
        scores = scores.masked_fill(key_invalid, -1e4)
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.out_proj(out)

        # Direct covalent crosslink message passing (bond_type > 0)
        cross_adj = (bond_type > 0).float()
        deg = cross_adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        cross_agg = torch.bmm(cross_adj / deg, self.crosslink_msg(h))
        x = x + torch.tanh(self.crosslink_gate) * cross_agg

        x = x + self.ffn(self.norm2(x))
        return x * pad_mask.unsqueeze(-1).float()


class PeptideWorldEncoder(nn.Module):
    """Residue-block + chemical modification + edge-biased Transformer outputting z_P (dim=256)."""

    def __init__(
        self,
        vocab_size: int = 28,
        d_mod: int = 5,
        d_chem: int = 12,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        z_dim: int = 256,
        max_len: int = 100,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.z_dim = z_dim

        self.monomer_emb = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, 64)
        self.mod_proj = nn.Linear(d_mod, 32)
        self.chem_proj = nn.Linear(d_chem, 64)
        self.in_proj = nn.Sequential(
            nn.Linear(128 + 64 + 32 + 64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.blocks = nn.ModuleList(
            [EdgeBiasedTransformerBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Multi-scale readout: CLS + attention pool + max-peak pool (detects local toxic/active hotspots)
        self.pool_attn = nn.Linear(d_model, 1)
        self.z_proj = nn.Sequential(
            nn.Linear(d_model * 3, z_dim),
            nn.LayerNorm(z_dim),
        )

    def encode_tokens(
        self,
        monomer_ids: torch.Tensor,
        mod_flags: torch.Tensor,
        monomer_chem: torch.Tensor,
        pad_mask: torch.Tensor,
        dist_bucket: torch.Tensor,
        bond_type: torch.Tensor,
        chiral_pair: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L = monomer_ids.shape
        pos = torch.arange(L, device=monomer_ids.device).unsqueeze(0).expand(B, L)
        h = torch.cat(
            [
                self.monomer_emb(monomer_ids),
                self.pos_emb(pos),
                self.mod_proj(mod_flags),
                self.chem_proj(monomer_chem),
            ],
            dim=-1,
        )
        x = self.in_proj(h) * pad_mask.unsqueeze(-1).float()
        for blk in self.blocks:
            x = blk(x, pad_mask, dist_bucket, bond_type, chiral_pair)
        x = self.final_norm(x)

        # Residue tokens only (index >= 1, excluding CLS at 0 and padding)
        res_mask = pad_mask.clone()
        res_mask[:, 0] = False
        has_res = res_mask.any(dim=1, keepdim=True)
        safe_mask = torch.where(has_res, res_mask, pad_mask)

        w = self.pool_attn(x).squeeze(-1).masked_fill(~safe_mask, -1e4)
        w = F.softmax(w, dim=-1).unsqueeze(-1)
        attn_pool = (x * w).sum(dim=1)

        x_masked = x.masked_fill(~safe_mask.unsqueeze(-1), -1e4)
        max_pool = x_masked.max(dim=1).values
        cls_vec = x[:, 0]

        z_p = self.z_proj(torch.cat([cls_vec, attn_pool, max_pool], dim=-1))
        return z_p, x


class PeptidePretrainModel(nn.Module):
    """Multi-task pretraining wrapper for PeptideWorldEncoder (reconstruction + physics + 3D + real properties)."""

    def __init__(
        self,
        encoder: PeptideWorldEncoder,
        vocab_size: int = 28,
        d_chem: int = 12,
        n_free_phys: int = 16,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        d_m = encoder.d_model
        z_d = encoder.z_dim

        # Token-level self-supervision heads
        self.mlm_aa = nn.Linear(d_m, vocab_size)
        self.mlm_d_aa = nn.Linear(d_m, 1)
        self.mlm_nme = nn.Linear(d_m, 1)
        self.mlm_chem = nn.Linear(d_m, d_chem)

        # Pairwise crosslink prediction head (predicts whether residue i and j form a chemical bond)
        self.edge_proj = nn.Linear(d_m, 64)
        self.edge_cls = nn.Linear(128, 1)

        # Global physical + 3D geometry + experimental intrinsic property heads
        self.phys_head = nn.Sequential(nn.Linear(z_d, 128), nn.GELU(), nn.Linear(128, n_free_phys))
        self.perm_head = nn.Sequential(nn.Linear(z_d, 64), nn.GELU(), nn.Linear(64, 1))
        self.dg_head = nn.Sequential(nn.Linear(z_d, 64), nn.GELU(), nn.Linear(64, 1))
        self.trypsin_head = nn.Sequential(nn.Linear(z_d, 64), nn.GELU(), nn.Linear(64, 1))
        self.chymo_head = nn.Sequential(nn.Linear(z_d, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        z_p, tok_h = self.encoder.encode_tokens(
            batch["monomer_ids"],
            batch["mod_flags"],
            batch["monomer_chem"],
            batch["pad_mask"],
            batch["dist_bucket"],
            batch["bond_type"],
            batch["chiral_pair"],
        )
        e = self.edge_proj(tok_h)
        B, L, E = e.shape
        pair_feat = torch.cat([e.unsqueeze(2).expand(B, L, L, E), e.unsqueeze(1).expand(B, L, L, E)], dim=-1)
        return {
            "z_p": z_p,
            "logits_aa": self.mlm_aa(tok_h),
            "logits_d": self.mlm_d_aa(tok_h).squeeze(-1),
            "logits_nme": self.mlm_nme(tok_h).squeeze(-1),
            "pred_chem": self.mlm_chem(tok_h),
            "logits_edge": self.edge_cls(pair_feat).squeeze(-1),
            "pred_phys": self.phys_head(z_p),
            "pred_perm": self.perm_head(z_p).squeeze(-1),
            "pred_dg": self.dg_head(z_p).squeeze(-1),
            "pred_trypsin": self.trypsin_head(z_p).squeeze(-1),
            "pred_chymo": self.chymo_head(z_p).squeeze(-1),
        }
