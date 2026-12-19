import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional
from torch.utils.checkpoint import checkpoint

try:
    from .utils import diffusion_noising, RMSNorm, ReLUSquared, apply_rope_stream
except ImportError:
    from utils import diffusion_noising, RMSNorm, ReLUSquared, apply_rope_stream


class CautiousWeightDecay:
    def __init__(self, weight_decay: float = 0.01):
        self.weight_decay = weight_decay

    def apply(self, params, grads, updates, lr: float = 1.0):
        for param, _, update in zip(params, grads, updates):
            if param.ndim < 2:
                continue
            mask = (update * param > 0).to(param.dtype)
            param.data.mul_(1 - self.weight_decay * lr * mask)


class BlockDiffusionAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        block_size: int,
        dropout: float = 0.1,
        qk_norm: bool = True,
        num_sinks: int = 4,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.block_size = block_size
        self.head_dim = hidden_size // num_heads
        self.num_sinks = num_sinks
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.fin_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None

    def create_vectorized_mask(self, q_len: int, k_len: int, device: torch.device):
        return torch.ones(q_len, k_len, device=device, dtype=torch.bool)

    def forward(self, x, context=None, is_causal: bool = False):
        B, L, D = x.shape
        if context is not None:
            full_inp = torch.cat([x, context], dim=1)
            total_L = full_inp.shape[1]
            q, k, v = (
                proj(full_inp)
                .view(B, total_L, self.num_heads, self.head_dim)
                .transpose(1, 2)
                for proj in (self.q_proj, self.k_proj, self.v_proj)
            )
            if self.q_norm is not None:
                q, k = self.q_norm(q), self.k_norm(k)
            q, k = (
                torch.cat(
                    [
                        apply_rope_stream(x[:, :, :L], self.num_sinks),
                        apply_rope_stream(x[:, :, L:], self.num_sinks),
                    ],
                    dim=2,
                )
                for x in (q, k)
            )
            is_causal = False
        else:
            q, k, v = (
                proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
                for proj in (self.q_proj, self.k_proj, self.v_proj)
            )
            if self.q_norm is not None:
                q, k = self.q_norm(q), self.k_norm(k)
            q = apply_rope_stream(q, self.num_sinks)
            k = apply_rope_stream(k, self.num_sinks)

        out = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=is_causal,
        )
        out = self.fin_proj(out.transpose(1, 2).reshape(B, -1, D))

        if context is not None:
            return out[:, :L], out[:, L:]
        return out


class RecursiveProcessing(nn.Module):
    def __init__(self, hidden_size: int, depth: int = 2):
        super().__init__()
        self.depth = depth
        self.gate = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.Sigmoid())
        self.transform = nn.Linear(hidden_size, hidden_size)
        self.agg = nn.Linear(hidden_size * 2, hidden_size)
        self.ln = nn.LayerNorm(hidden_size)
        self.time_gate = nn.Linear(hidden_size, hidden_size)
        self.beta = nn.Parameter(torch.full((1,), -2.0))

    def forward(self, x, context, t_emb: Optional[torch.Tensor] = None):
        if self.depth <= 0:
            return x
        res = x
        h = x
        c_norm = self.ln(context)
        step_size = 1.0 / self.depth

        for _ in range(self.depth):
            h_norm = self.ln(h)
            g = self.gate(torch.cat([h_norm, c_norm], dim=-1))
            cand = F.silu(self.transform(h_norm))
            delta = self.agg(torch.cat([cand, c_norm], dim=-1))
            h = h + step_size * g * delta

        beta_mod = 1.0
        if t_emb is not None:
            beta_mod = 2.0 * torch.sigmoid(self.time_gate(t_emb)).unsqueeze(1)
        beta = torch.sigmoid(self.beta) * beta_mod
        return res + beta * (h - res)


class TransformerLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        block_size: int,
        dropout: float = 0.1,
        qk_norm: bool = True,
        relu_squared: bool = True,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = BlockDiffusionAttention(
            hidden_size, num_heads, block_size, dropout, qk_norm=qk_norm
        )
        self.ln2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            ReLUSquared() if relu_squared else nn.GELU(),
            nn.Linear(intermediate_size, hidden_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context=None, is_causal: bool = False):
        if context is not None:
            res_x, res_c = x, context
            x, context = self.attn(self.ln1(x), self.ln1(context))
            x = res_x + self.dropout(x)
            context = res_c + self.dropout(context)
            x = x + self.dropout(self.ffn(self.ln2(x)))
            context = context + self.dropout(self.ffn(self.ln2(context)))
            return x, context
        else:
            x = x + self.dropout(self.attn(self.ln1(x), is_causal=is_causal))
            x = x + self.dropout(self.ffn(self.ln2(x)))
            return x


class Crux(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32000,
        max_seq_len: int = 512,
        hidden_size: int = 384,
        intermediate_size: int = 768,
        num_layers: int = 10,
        num_heads: int = 8,
        diffusion_steps: int = 16,
        dropout: float = 0.1,
        snr_min: float = -9.0,
        snr_max: float = 9.0,
        use_mask_token: bool = False,
        recursive_depth: int = 4,
        num_middle_loops: int = 8,
        gradient_checkpointing: bool = False,
        span_mask_prob: float = 0.5,
        qk_norm: bool = True,
        relu_squared: bool = True,
        tied_value_skip: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.gradient_checkpointing = gradient_checkpointing
        self.span_mask_prob = span_mask_prob
        self.tied_value_skip = tied_value_skip
        self.use_mask_token = use_mask_token
        self.mask_token_id = vocab_size if use_mask_token else None
        self.actual_vocab_size = vocab_size + 1 if use_mask_token else vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.diffusion_steps = diffusion_steps
        self.token_embedding = nn.Embedding(self.actual_vocab_size, hidden_size)
        self.positional_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.SiLU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.attention_sinks = nn.Parameter(torch.zeros(4, hidden_size))
        layer_kwargs = dict(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_heads=num_heads,
            block_size=64,
            dropout=dropout,
            qk_norm=qk_norm,
            relu_squared=relu_squared,
        )
        self.entry_layer = TransformerLayer(**layer_kwargs)
        self.shared_middle = TransformerLayer(**layer_kwargs)
        self.exit_layer = TransformerLayer(**layer_kwargs)
        self.value_skip_gate = nn.Parameter(torch.full((1,), 0.05))
        self.num_middle_loops = num_middle_loops
        self.loop_embedding = nn.Embedding(num_middle_loops, hidden_size)

        self.recursive = RecursiveProcessing(hidden_size, depth=recursive_depth)
        self.output_norm = nn.LayerNorm(hidden_size)

        self.diffusion_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.adapter = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size * 4, hidden_size, bias=True),
        )

        self.colbert_dim = 128
        self.colbert_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size * 4, self.colbert_dim, bias=True),
        )

        self.dropout = nn.Dropout(dropout)
        self.register_diffusion_schedule(snr_min=snr_min, snr_max=snr_max)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding.weight, std=0.02)
        nn.init.normal_(self.loop_embedding.weight, std=0.02)
        nn.init.normal_(self.attention_sinks, std=0.02)
        nn.init.normal_(self.time_embed[0].weight, std=0.02)
        nn.init.zeros_(self.time_embed[0].bias)
        nn.init.normal_(self.time_embed[2].weight, std=0.02 / 2)
        nn.init.zeros_(self.time_embed[2].bias)

        for _, layer in [
            ("entry", self.entry_layer),
            ("shared", self.shared_middle),
            ("exit", self.exit_layer),
        ]:
            depth_scale = 1.0 / math.sqrt(2 * (1 + self.num_middle_loops + 1))
            # Attn
            nn.init.normal_(layer.attn.q_proj.weight, std=0.02)
            nn.init.normal_(layer.attn.k_proj.weight, std=0.02)
            nn.init.normal_(layer.attn.v_proj.weight, std=0.02)
            nn.init.zeros_(layer.attn.q_proj.bias)
            nn.init.zeros_(layer.attn.k_proj.bias)
            nn.init.zeros_(layer.attn.v_proj.bias)
            nn.init.normal_(layer.attn.fin_proj.weight, std=0.02 * depth_scale)
            nn.init.zeros_(layer.attn.fin_proj.bias)
            # FFN
            nn.init.normal_(layer.ffn[0].weight, std=0.02)
            nn.init.zeros_(layer.ffn[0].bias)
            nn.init.normal_(layer.ffn[2].weight, std=0.02 * depth_scale)
            nn.init.zeros_(layer.ffn[2].bias)
            # LayerNorms
            nn.init.ones_(layer.ln1.weight)
            nn.init.zeros_(layer.ln1.bias)
            nn.init.ones_(layer.ln2.weight)
            nn.init.zeros_(layer.ln2.bias)

        # Recursive propagation
        agg_scale = 0.02 / math.sqrt(max(1, self.num_middle_loops))
        nn.init.normal_(self.recursive.gate[0].weight, std=0.02)
        nn.init.zeros_(self.recursive.gate[0].bias)
        nn.init.normal_(self.recursive.transform.weight, std=0.02)
        nn.init.zeros_(self.recursive.transform.bias)
        nn.init.normal_(self.recursive.agg.weight, std=agg_scale)
        nn.init.zeros_(self.recursive.agg.bias)
        nn.init.normal_(self.recursive.time_gate.weight, std=0.02)
        nn.init.zeros_(self.recursive.time_gate.bias)
        nn.init.ones_(self.recursive.ln.weight)
        nn.init.zeros_(self.recursive.ln.bias)
        # Output norm
        nn.init.ones_(self.output_norm.weight)
        nn.init.zeros_(self.output_norm.bias)
        # Diffusion
        nn.init.normal_(self.diffusion_head[0].weight, std=0.02)
        nn.init.zeros_(self.diffusion_head[0].bias)
        nn.init.normal_(self.diffusion_head[2].weight, std=0.01)
        nn.init.zeros_(self.diffusion_head[2].bias)
        # Adapter
        nn.init.normal_(self.adapter[0].weight, std=0.02)
        nn.init.zeros_(self.adapter[0].bias)
        nn.init.normal_(self.adapter[2].weight, std=0.02 / 2)
        nn.init.zeros_(self.adapter[2].bias)
        # ColBERT
        nn.init.normal_(self.colbert_head[0].weight, std=0.02)
        nn.init.zeros_(self.colbert_head[0].bias)
        nn.init.normal_(self.colbert_head[2].weight, std=0.02)
        nn.init.zeros_(self.colbert_head[2].bias)

    def register_diffusion_schedule(self, snr_min: float, snr_max: float):
        # Keeping snr params in signature for future use, currently using cosine schedule
        t = torch.arange(self.diffusion_steps, dtype=torch.float32)
        alphas = torch.clamp(
            torch.cos(0.5 * math.pi * (t + 0.5) / self.diffusion_steps).pow(2),
            min=1e-4,
            max=1 - 1e-4,
        )
        self.register_buffer("alphas_cumprod", alphas)

    def get_timestep_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.hidden_size // 2
        emb = (
            timesteps[:, None]
            * torch.exp(
                torch.arange(half_dim, device=timesteps.device)
                * -(math.log(10000) / (half_dim - 1))
            )[None, :]
        )
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    def backbone(
        self, input_ids: torch.Tensor, timesteps: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, L = input_ids.shape
        token_emb = self.token_embedding(input_ids)
        x = token_emb + self.positional_embedding(
            torch.arange(L, device=token_emb.device).unsqueeze(0)
        )

        t_emb = None
        if timesteps is not None:
            t_emb = self.time_embed(self.get_timestep_embedding(timesteps).to(x.dtype))
            x = x + t_emb.unsqueeze(1)

        sinks = self.attention_sinks.unsqueeze(0).expand(B, -1, -1)
        x_input = torch.cat([sinks, x], dim=1)
        value_skip = (
            torch.cat([sinks.new_zeros(B, 4, self.hidden_size), token_emb], dim=1)
            if self.tied_value_skip
            else None
        )

        # Entry
        if self.gradient_checkpointing and self.training:
            x = checkpoint(self.entry_layer, x_input, use_reentrant=False)
        else:
            x = self.entry_layer(x_input)

        context = x_input

        # Looped Middle Block
        for i in range(self.num_middle_loops):
            loop_emb = self.loop_embedding.weight[i].to(x.dtype)
            loop_step = loop_emb.view(1, 1, -1)
            x_step = x + loop_step
            context_step = context + loop_step
            if self.gradient_checkpointing and self.training:
                x, context = checkpoint(
                    self.shared_middle, x_step, context_step, use_reentrant=False
                )
            else:
                x, context = self.shared_middle(x_step, context_step)
            x = x - loop_step
            context = context - loop_step

            # Recursive processing conditioned on both diffusion timestep and loop index
            if t_emb is not None:
                rec_cond = t_emb + loop_emb.unsqueeze(0)
            else:
                rec_cond = loop_emb.unsqueeze(0).expand(B, -1)

            if self.gradient_checkpointing and self.training:
                processed_rec = checkpoint(
                    self.recursive,
                    x[:, 4:],
                    context[:, 4:],
                    rec_cond,
                    use_reentrant=False,
                )
            else:
                processed_rec = self.recursive(x[:, 4:], context[:, 4:], t_emb=rec_cond)
            x = torch.cat([x[:, :4], processed_rec], dim=1)
            if value_skip is not None:
                x = (
                    x
                    + (self.value_skip_gate.to(x.dtype) / max(1, self.num_middle_loops))
                    * value_skip
                )

        # Exit Layer
        if self.gradient_checkpointing and self.training:
            x, context = checkpoint(self.exit_layer, x, context, use_reentrant=False)
        else:
            x, context = self.exit_layer(x, context)

        x = x[:, 4:]  # Remove sinks (let that... whatever)
        x = self.output_norm(x)
        x = x + self.diffusion_head(x)

        # Residual adapter
        x = x + 0.1 * self.adapter(x)
        return x

    def forward(self, input_ids, timesteps=None, return_loss: bool = False):
        if return_loss:
            return self.diffusion_loss(input_ids)
        hidden = self.backbone(input_ids, timesteps)
        return nn.functional.linear(
            hidden, self.token_embedding.weight[: self.vocab_size]
        )

    def get_colbert_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        token_emb = self.token_embedding(input_ids)
        x = token_emb + self.positional_embedding(
            torch.arange(L, device=token_emb.device).unsqueeze(0)
        )
        sinks = self.attention_sinks.unsqueeze(0).expand(B, -1, -1)
        x_input = torch.cat([sinks, x], dim=1)
        value_skip = (
            torch.cat([sinks.new_zeros(B, 4, self.hidden_size), token_emb], dim=1)
            if self.tied_value_skip
            else None
        )

        # Entry Layer
        x = self.entry_layer(x_input)
        context = x_input

        # Looped Middle
        for i in range(self.num_middle_loops):
            loop_emb = self.loop_embedding.weight[i].to(x.dtype)
            loop_step = loop_emb.view(1, 1, -1)
            x, context = self.shared_middle(x + loop_step, context + loop_step)
            x = x - loop_step
            context = context - loop_step
            rec_cond = loop_emb.unsqueeze(0).expand(B, -1)
            processed_rec = self.recursive(x[:, 4:], context[:, 4:], t_emb=rec_cond)
            x = torch.cat([x[:, :4], processed_rec], dim=1)
            if value_skip is not None:
                x = (
                    x
                    + (self.value_skip_gate.to(x.dtype) / max(1, self.num_middle_loops))
                    * value_skip
                )

        # Exit Layer
        x, context = self.exit_layer(x, context)
        embs = self.colbert_head(x[:, 4:])
        return torch.nn.functional.normalize(embs, p=2, dim=-1)

    def diffusion_loss(self, clean_ids: torch.Tensor) -> torch.Tensor:
        B, L = clean_ids.shape
        device = clean_ids.device

        timesteps = torch.randint(0, self.diffusion_steps, (B,), device=device)
        noisy_ids, mask, effective_timesteps = diffusion_noising(
            clean_ids,
            self.alphas_cumprod,
            timesteps,
            mask_token_id=self.mask_token_id,
            vocab_size=self.vocab_size,
            span_prob=self.span_mask_prob,
            return_timesteps=True,
        )

        hidden = self.backbone(noisy_ids, effective_timesteps)
        logits = nn.functional.linear(
            hidden, self.token_embedding.weight[: self.vocab_size]
        )
        per_token = nn.functional.cross_entropy(
            logits.float().reshape(-1, self.vocab_size),
            clean_ids.reshape(-1),
            reduction="none",
        ).view(B, L)
        mask_f = mask.float()
        masked_loss = (
            (per_token * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        ).mean()
        if not self.training:
            return masked_loss

        clean_f = (~mask).float()
        clean_denom = clean_f.sum()
        clean_loss = (per_token * clean_f).sum() / clean_denom.clamp(min=1.0)
        return masked_loss + 0.05 * clean_loss * (clean_denom > 0).float()


if __name__ == "__main__":
    model = Crux()
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {num_params:,}")
    input_ids = torch.randint(0, 32000, (2, 64))
    logits = model(input_ids)
    print(f"Output logits shape: {logits.shape}")
    clean_ids = torch.randint(0, 32000, (2, 64))
    loss = model.diffusion_loss(clean_ids)
    print(f"Diffusion loss: {loss.item():.4f}")
