"""P v2 Disentangled Residue-Graph Transformer with explicit terminal cap readout,
per-residue amphipathic heads, matched-variant delta projection, and task-routed bio heads.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class EdgeBiasedTransformerBlockV2(nn.Module):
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

        self.dist_bias = nn.Embedding(10, n_heads)
        self.bond_bias = nn.Embedding(4, n_heads)
        self.chiral_bias = nn.Embedding(4, n_heads)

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
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        pair_b = (
            self.dist_bias(dist_bucket)
            + self.bond_bias(bond_type)
            + self.chiral_bias(chiral_pair)
        ).permute(0, 3, 1, 2)
        scores = scores + pair_b

        key_invalid = (~pad_mask).unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(key_invalid, -1e4)
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.out_proj(out)

        cross_adj = (bond_type > 0).float()
        deg = cross_adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        cross_agg = torch.bmm(cross_adj / deg, self.crosslink_msg(h))
        x = x + torch.tanh(self.crosslink_gate) * cross_agg

        x = x + self.ffn(self.norm2(x))
        return x * pad_mask.unsqueeze(-1).float()


class PeptideWorldEncoderV2(nn.Module):
    """P v2 encoder outputting BOTH residue embeddings tok_h (B, L, 256) and
    disentangled 256-d latent z_P = [z_chem(64) | z_struct(96) | z_bio(96)].
    """

    def __init__(
        self,
        vocab_size: int = 29,
        d_mod: int = 6,
        d_chem: int = 48,
        d_model: int = 256,
        n_layers: int = 8,
        n_heads: int = 8,
        z_dim: int = 256,
        max_len: int = 104,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.z_dim = z_dim

        self.monomer_emb = nn.Embedding(vocab_size, 112, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, 48)
        self.mod_proj = nn.Linear(d_mod, 32)
        self.chem_proj = nn.Linear(d_chem, 64)
        self.in_proj = nn.Sequential(
            nn.Linear(112 + 48 + 32 + 64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.blocks = nn.ModuleList(
            [EdgeBiasedTransformerBlockV2(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Subspace 1: z_chem (64-d) preserves explicit N-cap (pos=1), C-cap (last valid node), and mean chemistry
        self.chem_attn = nn.Linear(d_model, 1)
        self.z_chem_proj = nn.Sequential(nn.Linear(d_model * 4, 64), nn.LayerNorm(64))

        # Subspace 2: z_struct (96-d) captures helical/amphipathic 3D motif + hotspot max-pool
        self.struct_attn = nn.Linear(d_model, 1)
        self.z_struct_proj = nn.Sequential(nn.Linear(d_model * 3, 96), nn.LayerNorm(96))

        # Subspace 3: z_bio (96-d) summarizes bio-context cleanly separated from local terminal edits
        self.bio_attn = nn.Linear(d_model, 1)
        self.z_bio_proj = nn.Sequential(nn.Linear(d_model * 3, 96), nn.LayerNorm(96))

    def _masked_attn_pool(self, x: torch.Tensor, mask: torch.Tensor, scorer: nn.Linear) -> torch.Tensor:
        w = scorer(x).squeeze(-1).masked_fill(~mask, -1e4)
        w = F.softmax(w, dim=-1).unsqueeze(-1)
        return (x * w).sum(dim=1)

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

        # Valid sequence nodes excluding CLS=0 (pos 1 is N-cap, last valid pos is C-cap)
        node_mask = pad_mask.clone()
        node_mask[:, 0] = False
        safe_mask = torch.where(node_mask.any(dim=1, keepdim=True), node_mask, pad_mask)

        # C-cap index = last True position in pad_mask
        lengths = pad_mask.long().sum(dim=1)  # (B,)
        c_pos = torch.clamp(lengths - 1, min=1, max=L - 1)
        b_ar = torch.arange(B, device=x.device)

        cls_vec = x[:, 0]
        h_ncap = x[:, 1]
        h_ccap = x[b_ar, c_pos]

        # Residue-only mask (exclude CLS=0, N-cap=1, C-cap=c_pos) when possible
        res_only = node_mask.clone()
        res_only[:, 1] = False
        res_only[b_ar, c_pos] = False
        res_safe = torch.where(res_only.any(dim=1, keepdim=True), res_only, safe_mask)

        x_res_max = x.masked_fill(~safe_mask.unsqueeze(-1), -1e4).max(dim=1).values
        chem_pool = self._masked_attn_pool(x, safe_mask, self.chem_attn)
        struct_pool = self._masked_attn_pool(x, res_safe, self.struct_attn)
        bio_pool = self._masked_attn_pool(x, res_safe, self.bio_attn)

        z_chem = self.z_chem_proj(torch.cat([h_ncap, h_ccap, chem_pool, cls_vec], dim=-1))
        z_struct = self.z_struct_proj(torch.cat([cls_vec, struct_pool, x_res_max], dim=-1))
        z_bio = self.z_bio_proj(torch.cat([cls_vec, bio_pool, x_res_max], dim=-1))

        z_p = torch.cat([z_chem, z_struct, z_bio], dim=-1)  # (B, 256)
        return z_p, x


class TaskAttentionHead(nn.Module):
    """Private task-routed attention over tok_h so experimental bio targets never fight over z_chem/z_struct."""

    def __init__(self, d_model: int = 256, d_sub: int = 96) -> None:
        super().__init__()
        self.attn = nn.Linear(d_model, 1)
        self.mlp = nn.Sequential(
            nn.Linear(d_model + d_sub, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, tok_h: torch.Tensor, mask: torch.Tensor, z_sub: torch.Tensor) -> torch.Tensor:
        w = self.attn(tok_h).squeeze(-1).masked_fill(~mask, -1e4)
        w = F.softmax(w, dim=-1).unsqueeze(-1)
        ctx = (tok_h * w).sum(dim=1)
        return self.mlp(torch.cat([ctx, z_sub], dim=-1)).squeeze(-1)


class PeptidePretrainModelV2(nn.Module):
    """Multi-task P v2 pretraining model with terminal cap MLM, per-residue amphipathic supervision,
    disentangled subspaces, paired variant delta loss, and homoscedastic task uncertainty weights.
    """

    def __init__(
        self,
        encoder: PeptideWorldEncoderV2,
        vocab_size: int = 29,
        d_chem: int = 48,
        n_cap_classes: int = 12,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        d_m = encoder.d_model

        # Token-level self-supervision heads
        self.mlm_aa = nn.Linear(d_m, vocab_size)
        self.mlm_d = nn.Linear(d_m, 1)
        self.mlm_nme = nn.Linear(d_m, 1)
        self.mlm_chem = nn.Linear(d_m, d_chem)
        self.mlm_ncap = nn.Linear(d_m, n_cap_classes)
        self.mlm_ccap = nn.Linear(d_m, n_cap_classes)

        # Pairwise crosslink prediction
        self.edge_proj = nn.Linear(d_m, 64)
        self.edge_cls = nn.Linear(128, 1)

        # Per-residue 4-d amphipathic / chiral structural supervision
        self.res_phys_head = nn.Sequential(nn.Linear(d_m, 64), nn.GELU(), nn.Linear(64, 4))

        # Disentangled global heads reading their assigned latent blocks ONLY
        self.phys2d_head = nn.Sequential(nn.Linear(64, 96), nn.GELU(), nn.Linear(96, 13))
        self.amph_head = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 16))
        self.phys3d_head = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 3))

        # Contrastive matched-variant delta head: [z_chem_B - z_chem_A | z_struct_B - z_struct_A] -> 6 deltas
        self.pair_delta_head = nn.Sequential(nn.Linear(160, 96), nn.GELU(), nn.Linear(96, 6))

        # Task-routed biological heads reading private attention over tok_h + z_bio/z_struct
        self.perm_head = TaskAttentionHead(d_m, d_sub=96)
        self.dg_head = TaskAttentionHead(d_m, d_sub=96)
        self.trypsin_head = TaskAttentionHead(d_m, d_sub=96)
        self.chymo_head = TaskAttentionHead(d_m, d_sub=96)

        # Learned log-variance uncertainty weights for the 4 noisy bio tasks (prevents negative transfer collapse)
        self.bio_log_vars = nn.Parameter(torch.zeros(4))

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
        z_chem = z_p[:, :64]
        z_struct = z_p[:, 64:160]
        z_bio = z_p[:, 160:256]

        pad_mask = batch["pad_mask"]
        B, L, _ = tok_h.shape
        lengths = pad_mask.long().sum(dim=1)
        c_pos = torch.clamp(lengths - 1, min=1, max=L - 1)
        b_ar = torch.arange(B, device=tok_h.device)

        node_mask = pad_mask.clone()
        node_mask[:, 0] = False
        safe_mask = torch.where(node_mask.any(dim=1, keepdim=True), node_mask, pad_mask)

        e = self.edge_proj(tok_h)
        E = e.shape[-1]
        pair_feat = torch.cat([e.unsqueeze(2).expand(B, L, L, E), e.unsqueeze(1).expand(B, L, L, E)], dim=-1)

        return {
            "z_p": z_p,
            "z_chem": z_chem,
            "z_struct": z_struct,
            "z_bio": z_bio,
            "tok_h": tok_h,
            "logits_aa": self.mlm_aa(tok_h),
            "logits_d": self.mlm_d(tok_h).squeeze(-1),
            "logits_nme": self.mlm_nme(tok_h).squeeze(-1),
            "pred_chem": self.mlm_chem(tok_h),
            "logits_ncap": self.mlm_ncap(tok_h[:, 1]),
            "logits_ccap": self.mlm_ccap(tok_h[b_ar, c_pos]),
            "logits_edge": self.edge_cls(pair_feat).squeeze(-1),
            "pred_res_phys": self.res_phys_head(tok_h),
            "pred_phys2d": self.phys2d_head(z_chem),
            "pred_amph": self.amph_head(z_struct),
            "pred_phys3d": self.phys3d_head(z_struct),
            "pred_perm": self.perm_head(tok_h, safe_mask, z_bio),
            "pred_dg": self.dg_head(tok_h, safe_mask, z_struct),
            "pred_trypsin": self.trypsin_head(tok_h, safe_mask, z_bio),
            "pred_chymo": self.chymo_head(tok_h, safe_mask, z_bio),
        }

    def predict_pair_delta(self, out_a: dict[str, torch.Tensor], out_b: dict[str, torch.Tensor]) -> torch.Tensor:
        d_feat = torch.cat([out_b["z_chem"] - out_a["z_chem"], out_b["z_struct"] - out_a["z_struct"]], dim=-1)
        return self.pair_delta_head(d_feat)
