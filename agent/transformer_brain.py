# war_simulation/agent/transformer_brain.py
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config

# --- Transformer Building Blocks ---

class CrossAttentionBlock(nn.Module):
    """A single block of Cross-Attention followed by a Feed-Forward network."""
    def __init__(self, embed_dim: int, num_heads: int = 1):
        super().__init__()
        self.embed_dim = embed_dim
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2), nn.GELU(), nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        attn_output, _ = self.attn(query, key_value, key_value, need_weights=False)
        x = self.norm1(query + attn_output)
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        return x

class SelfAttentionBlock(nn.Module):
    """A single block of Self-Attention followed by a Feed-Forward network."""
    def __init__(self, embed_dim: int, num_heads: int = 1):
        super().__init__()
        self.embed_dim = embed_dim
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2), nn.GELU(), nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_output, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + attn_output)
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        return x

# --- The Main Transformer Brain with Memory ---

class TransformerBrain(nn.Module):
    """Transformer-based brain with a GRUCell for memory across ticks."""
    def __init__(self, obs_dim: int, act_dim: int, embed_dim: int = 32, mlp_hidden: int = 128, gru_hidden: int = 128):
        super().__init__()
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)
        self.embed_dim, self.gru_hidden_dim = int(embed_dim), int(gru_hidden)

        self.num_rays, self.ray_feat_dim = 64, 8
        self.rich_feat_dim = self.obs_dim - (self.num_rays * self.ray_feat_dim)
        if self.rich_feat_dim <= 0:
            raise ValueError(f"obs_dim ({obs_dim}) is not large enough for ray features.")

        self.ray_embed_norm = nn.LayerNorm(self.ray_feat_dim)
        self.ray_embed_proj = nn.Linear(self.ray_feat_dim, self.embed_dim)
        self.rich_embed_norm = nn.LayerNorm(self.rich_feat_dim)
        self.rich_embed_proj = nn.Linear(self.rich_feat_dim, self.embed_dim)
        self.positional_encoding = nn.Parameter(torch.randn(1, self.num_rays, self.embed_dim))
        self.cross_attention = CrossAttentionBlock(self.embed_dim)
        self.self_attention = SelfAttentionBlock(self.embed_dim)

        transformer_out_dim = self.embed_dim * 2
        self.gru = nn.GRUCell(transformer_out_dim, self.gru_hidden_dim)
        self.fc_in = nn.Linear(self.gru_hidden_dim, mlp_hidden)
        self.fc1 = nn.Linear(mlp_hidden, mlp_hidden)
        self.actor = nn.Linear(mlp_hidden, self.act_dim)
        self.critic = nn.Linear(mlp_hidden, 1)
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    # In _embed_rays
    def _embed_rays(self, rays_raw: torch.Tensor) -> torch.Tensor:
        x_norm = self.ray_embed_norm(rays_raw)
        # Cast the float32 tensor back to the model's dtype BEFORE the linear layer
        return self.ray_embed_proj(x_norm.to(dtype=self.ray_embed_proj.weight.dtype))

    # In _embed_rich
    def _embed_rich(self, rich_raw: torch.Tensor) -> torch.Tensor:
        x_norm = self.rich_embed_norm(rich_raw)
        # Cast the float32 tensor back to the model's dtype BEFORE the linear layer
        return self.rich_embed_proj(x_norm.to(dtype=self.rich_embed_proj.weight.dtype))

    def forward(self, obs: torch.Tensor, hidden_state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = obs.shape[0]
        # --- FIX: Handle optional hidden_state for stateless training calls ---
        if hidden_state is None:
            model_dtype = self.gru.weight_ih.dtype
            hidden_state = torch.zeros(B, self.gru_hidden_dim, device=obs.device, dtype=obs.dtype)

        rays_raw = obs[:, :self.num_rays * self.ray_feat_dim].view(B, self.num_rays, self.ray_feat_dim)
        rich_raw = obs[:, self.num_rays * self.ray_feat_dim:]
        ray_tokens = self._embed_rays(rays_raw)
        rich_token = self._embed_rich(rich_raw).unsqueeze(1)
        ray_tokens = ray_tokens + self.positional_encoding
        contextual_ray_tokens = self.cross_attention(query=ray_tokens, key_value=rich_token)
        processed_ray_tokens = self.self_attention(contextual_ray_tokens)
        pooled_ray_summary = processed_ray_tokens.mean(dim=1)
        transformer_output = torch.cat([pooled_ray_summary, rich_token.squeeze(1)], dim=-1)
        new_hidden_state = self.gru(transformer_output, hidden_state)
        h = F.gelu(self.fc_in(new_hidden_state))
        h = F.gelu(self.fc1(h))
        logits = self.actor(h)
        value = self.critic(h)
        return logits, value, new_hidden_state

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def scripted_transformer_brain(obs_dim: int, act_dim: int) -> torch.jit.ScriptModule:
    model = TransformerBrain(obs_dim, act_dim)
    model.to(dtype=config.TORCH_DTYPE)
    return torch.jit.script(model)
