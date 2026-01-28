# model.py
import torch
import torch.nn as nn
from transformers import T5EncoderModel


# =============================================================================
# Shared Components
# =============================================================================

class MLPHead(nn.Module):
    """Two-layer MLP classification head with dropout and LayerNorm."""
    def __init__(self, input_dim, hidden_dim=512, dropout_prob=0.1, num_labels=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob * 0.8)
        self.out = nn.Linear(hidden_dim, num_labels)

    def forward(self, x):
        x = self.fc1(x)
        x = self.ln1(x)
        x = torch.nn.functional.gelu(x)
        x = self.dropout1(x)
        x = self.dropout2(x)
        return self.out(x)


def mean_pool(last_hidden_state, attention_mask):
    """Mean-pooling with attention mask applied."""
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    masked = last_hidden_state * mask
    summed = masked.sum(1)
    denom = mask.sum(1).clamp(min=1e-9)
    return summed / denom


# =============================================================================
# Model 1: CarlCCiModel (Code + Comment + Combo)
# =============================================================================

class CarlCCiModel(nn.Module):
    """
    Main 3-stream model using a shared T5 encoder.
    Streams: code, comment, and combined diff-feature input.
    """
    def __init__(self, model_name, hidden_dim=512, num_labels=2, **kwargs):
        super().__init__()
        self.encoder = T5EncoderModel.from_pretrained(model_name)
        d_model = self.encoder.config.d_model

        self.head = MLPHead(
            input_dim=d_model * 3,
            hidden_dim=hidden_dim,
            num_labels=num_labels
        )

        self.freeze_encoder()

    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True

    def encode(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return mean_pool(out.last_hidden_state, attention_mask)

    def forward(
        self,
        code_input_ids,
        code_attention_mask,
        cmt_input_ids,
        cmt_attention_mask,
        combo_input_ids,
        combo_attention_mask
    ):
        code_vec = self.encode(code_input_ids, code_attention_mask)
        cmt_vec = self.encode(cmt_input_ids, cmt_attention_mask)
        combo_vec = self.encode(combo_input_ids, combo_attention_mask)

        fused = torch.cat([code_vec, cmt_vec, combo_vec], dim=-1)
        logits = self.head(fused)

        return logits, code_vec, cmt_vec


# =============================================================================
# Model 2: Ablation (Code + Comment with Multi-Head Attention)
# =============================================================================

class CarlCCiModel_Ablation_NoCombo(nn.Module):
    """
    Ablation model using 2 streams (code + comment) with Multi-Head Attention.
    The comment attends to the code before pooling.
    """
    def __init__(
        self,
        model_name,
        hidden_dim=512,
        num_labels=2,
        num_heads=8,
        attn_dropout=0.1,
        **kwargs
    ):
        super().__init__()

        self.encoder = T5EncoderModel.from_pretrained(model_name)
        d_model = self.encoder.config.d_model

        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True
        )

        self.attn_ln = nn.LayerNorm(d_model)
        self.head = MLPHead(
            input_dim=d_model * 2,
            hidden_dim=hidden_dim,
            num_labels=num_labels
        )

        self.freeze_encoder()

    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True

    def encode(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = mean_pool(out.last_hidden_state, attention_mask)
        return out.last_hidden_state, pooled

    def forward(
        self,
        code_input_ids,
        code_attention_mask,
        cmt_input_ids,
        cmt_attention_mask,
        **kwargs
    ):
        code_hidden, code_vec = self.encode(code_input_ids, code_attention_mask)
        cmt_hidden, cmt_vec = self.encode(cmt_input_ids, cmt_attention_mask)

        code_kpm = (code_attention_mask == 0)

        attn_out, _ = self.mha(
            query=cmt_hidden,
            key=code_hidden,
            value=code_hidden,
            key_padding_mask=code_kpm
        )

        cmt_attn_hidden = self.attn_ln(attn_out)
        cmt_attn_vec = mean_pool(cmt_attn_hidden, cmt_attention_mask)

        fused = torch.cat([code_vec, cmt_attn_vec], dim=-1)
        logits = self.head(fused)

        return logits, code_vec, cmt_vec
