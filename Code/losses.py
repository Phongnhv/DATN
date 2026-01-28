# losses.py
import torch
import torch.nn.functional as F

def label_aware_contrastive_loss(
    code_vec: torch.Tensor,
    cmt_vec: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
    alpha: float = 0.0,
    original_positive_loss: bool = False,
    symmetric: bool = True,
    eps: float = 1e-9
):
    """
    Label-Aware Contrastive Loss for code–comment inconsistency detection.

    Positive pairs (label == 0):
        - If original_positive_loss=False (default):
            Use CLIP-style InfoNCE via F.cross_entropy.
        - If original_positive_loss=True:
            Compute log-softmax + NLL manually.
    
    Negative pairs (label == 1):
        - Push diagonal logits away by penalizing high p(i|i).
        - Weight controlled by `alpha`.

    Total loss:
        loss = loss_pos + alpha * loss_neg
    """
    
    # Normalize embeddings and compute similarity logits
    code = F.normalize(code_vec, dim=-1)
    cmt = F.normalize(cmt_vec, dim=-1)
    logits = (cmt @ code.t()) / temperature  # [B, B]

    device = logits.device
    B = logits.size(0)
    idx = torch.arange(B, device=device)

    # -------------------------------------------------------------------------
    # Positive loss (label == 0)
    # -------------------------------------------------------------------------
    pos_mask = (labels == 0)
    pos_idx = pos_mask.nonzero(as_tuple=True)[0]

    loss_pos = torch.tensor(0.0, device=device)
    mean_pos_cos = 0.0

    if pos_idx.numel() > 0:
        if original_positive_loss:
            # Manual NLL computation
            log_prob_rows = F.log_softmax(logits, dim=1)
            loss_pos_rows = -log_prob_rows[pos_mask, idx[pos_mask]].mean()

            if symmetric:
                log_prob_cols = F.log_softmax(logits, dim=0)
                loss_pos_cols = -log_prob_cols[idx[pos_mask], idx[pos_mask]].mean()
                loss_pos = 0.5 * (loss_pos_rows + loss_pos_cols)
            else:
                loss_pos = loss_pos_rows
        else:
            # CLIP-style contrastive loss using cross entropy
            loss_i2t = F.cross_entropy(logits[pos_idx, :], pos_idx)
            if symmetric:
                loss_t2i = F.cross_entropy(logits.t()[pos_idx, :], pos_idx)
                loss_pos = 0.5 * (loss_i2t + loss_t2i)
            else:
                loss_pos = loss_i2t

        mean_pos_cos = (code[pos_idx] * cmt[pos_idx]).sum(dim=-1).mean().item()
    else:
        # No positives → report global cosine for logging
        mean_pos_cos = float((code * cmt).sum(-1).mean())

    # -------------------------------------------------------------------------
    # Negative loss (label == 1)
    # -------------------------------------------------------------------------
    loss_neg = torch.tensor(0.0, device=device)

    if alpha > 0:
        neg_diag_mask = (labels == 1)
        if neg_diag_mask.sum() > 0:
            prob_rows = F.softmax(logits, dim=1)
            p_diag_rows = prob_rows[neg_diag_mask, idx[neg_diag_mask]]
            term_rows = -torch.log(1.0 - p_diag_rows.clamp(max=1.0 - eps) + eps).mean()

            if symmetric:
                prob_cols = F.softmax(logits, dim=0)
                p_diag_cols = prob_cols[idx[neg_diag_mask], idx[neg_diag_mask]]
                term_cols = -torch.log(1.0 - p_diag_cols.clamp(max=1.0 - eps) + eps).mean()
                loss_neg = 0.5 * (term_rows + term_cols)
            else:
                loss_neg = term_rows

    # -------------------------------------------------------------------------
    # Combine losses
    # -------------------------------------------------------------------------
    total_loss = loss_pos + alpha * loss_neg

    return total_loss, mean_pos_cos
