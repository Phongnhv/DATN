# train.py
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn.utils import clip_grad_norm_
from transformers import AutoTokenizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import config as cfg
from model import CarlCCiModel, CarlCCiModel_Ablation_NoCombo
from data_utils import load_data, CodeCommentDataset
from losses import label_aware_contrastive_loss
from utils import setup_seed, seed_worker, save_checkpoint, load_checkpoint, load_best_model


def get_contrastive_lambda(epoch, args):
    """Compute contrastive-loss weighting λ with optional linear warmup."""
    if args.warmup_epochs_contrast <= 0:
        return args.lambda_contrast_max
    scale = min(1.0, (epoch + 1) / float(args.warmup_epochs_contrast))
    return args.lambda_contrast_max * scale


@torch.no_grad()
def evaluate(model, dataloader, device, model_type):
    """Evaluate model on a given dataloader."""
    model.eval()
    all_preds, all_labels = [], []

    for batch in dataloader:
        labels = batch["labels"].to(device).long()

        inputs = {
            "code_input_ids": batch["code_input_ids"].to(device),
            "code_attention_mask": batch["code_attention_mask"].to(device),
            "cmt_input_ids": batch["cmt_input_ids"].to(device),
            "cmt_attention_mask": batch["cmt_attention_mask"].to(device),
        }
        if model_type == "carlcci_model":
            inputs["combo_input_ids"] = batch["combo_input_ids"].to(device)
            inputs["combo_attention_mask"] = batch["combo_attention_mask"].to(device)

        logits, _, _ = model(**inputs)
        preds = torch.argmax(logits, dim=-1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def main(args):
    setup_seed(cfg.SEED)
    g = torch.Generator()
    g.manual_seed(cfg.SEED)

    tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_NAME)

    print("Loading dataset...")
    train_data = load_data(cfg.TRAIN_DATA_PATH)
    val_data = load_data(cfg.VALID_DATA_PATH)
    test_data = load_data(cfg.TEST_DATA_PATH)
    clean_test_data = load_data(cfg.CLEAN_TEST_DATA_PATH)

    train_ds = CodeCommentDataset(train_data, tokenizer, cfg.MAX_LEN_CODE, cfg.MAX_LEN_CMT)
    val_ds = CodeCommentDataset(val_data, tokenizer, cfg.MAX_LEN_CODE, cfg.MAX_LEN_CMT)
    test_ds = CodeCommentDataset(test_data, tokenizer, cfg.MAX_LEN_CODE, cfg.MAX_LEN_CMT)
    clean_test_ds = CodeCommentDataset(clean_test_data, tokenizer, cfg.MAX_LEN_CODE, cfg.MAX_LEN_CMT)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=g,
        num_workers=0,
        worker_init_fn=seed_worker
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    clean_test_loader = DataLoader(clean_test_ds, batch_size=args.batch_size, shuffle=False)

    print(f"Initializing model: {args.model_type}")
    model_map = {
        "carlcci_model": CarlCCiModel,
        "carlcci_ablation_no_combo": CarlCCiModel_Ablation_NoCombo,
    }
    model = model_map[args.model_type](model_name=cfg.MODEL_NAME).to(cfg.DEVICE)

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=cfg.SCHEDULER_FACTOR,
        patience=cfg.SCHEDULER_PATIENCE,
        verbose=True
    )
    criterion = nn.CrossEntropyLoss()

    start_epoch, best_f1, patience_counter = 0, -1.0, 0

    print("Starting training...")
    for epoch in range(start_epoch, args.epochs):
        if patience_counter >= args.tolerance:
            print("Early stopping triggered.")
            break

        # Unfreeze encoder
        if epoch == args.unfreeze_epoch:
            print(f"Unfreezing encoder at epoch {epoch}.")
            (model.module.unfreeze_encoder()
             if isinstance(model, nn.DataParallel)
             else model.unfreeze_encoder())
            for pg in optimizer.param_groups:
                pg["lr"] = args.unfreeze_learning_rate
            print(f"Learning rate reset to {args.unfreeze_learning_rate}")

        model.train()
        epoch_loss = 0.0
        lambda_contrast = get_contrastive_lambda(epoch, args)

        print(f"\n--- Epoch {epoch + 1}/{args.epochs} ---")
        for step, batch in enumerate(train_loader):
            labels = batch["labels"].to(cfg.DEVICE).long()

            inputs = {
                "code_input_ids": batch["code_input_ids"].to(cfg.DEVICE),
                "code_attention_mask": batch["code_attention_mask"].to(cfg.DEVICE),
                "cmt_input_ids": batch["cmt_input_ids"].to(cfg.DEVICE),
                "cmt_attention_mask": batch["cmt_attention_mask"].to(cfg.DEVICE),
            }
            if args.model_type == "carlcci_model":
                inputs["combo_input_ids"] = batch["combo_input_ids"].to(cfg.DEVICE)
                inputs["combo_attention_mask"] = batch["combo_attention_mask"].to(cfg.DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits, code_vec, cmt_vec = model(**inputs)

            ce_loss = criterion(logits, labels)
            ctr_loss, mean_cos = label_aware_contrastive_loss(
                code_vec,
                cmt_vec,
                labels,
                temperature=cfg.CONTRAST_TEMP,
                alpha=args.alpha_neg_push,
                original_positive_loss=args.original_positive_loss,
            )

            loss = ce_loss + lambda_contrast * ctr_loss
            loss.backward()

            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)

        val_metrics = evaluate(model, val_loader, cfg.DEVICE, args.model_type)
        val_f1 = val_metrics["f1"]
        scheduler.step(val_f1)

        print(f"Epoch {epoch + 1} | Avg Loss: {avg_loss:.4f} | Val F1: {val_f1:.4f}")

        # Save best model
        if val_f1 > best_f1:
            best_f1, patience_counter = val_f1, 0
            state = (model.module.state_dict()
                     if isinstance(model, nn.DataParallel)
                     else model.state_dict())
            torch.save(state, cfg.BEST_MODEL_PATH)
            print(f"New best model saved with F1: {best_f1:.4f}")
        else:
            patience_counter += 1
            print(f"No F1 improvement. Patience: {patience_counter}/{args.tolerance}")

    print("\nTraining completed.")
    load_best_model(model, cfg.BEST_MODEL_PATH, cfg.DEVICE)

    print("\n==> Final Test Metrics:")
    test_metrics = evaluate(model, test_loader, cfg.DEVICE, args.model_type)
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    print("\n==> Final Clean Test Metrics:")
    clean_test_metrics = evaluate(model, clean_test_loader, cfg.DEVICE, args.model_type)
    for k, v in clean_test_metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate a code-comment inconsistency classifier.")

    parser.add_argument(
        "--model_type",
        type=str,
        default=cfg.MODEL_TYPE,
        choices=["carlcci_model", "carlcci_ablation_no_combo"],
        help="Model architecture to train."
    )
    parser.add_argument(
        "--alpha_neg_push",
        type=float,
        default=cfg.ALPHA_NEG_PUSH,
        help="Weight for negative-push contrastive term."
    )
    parser.add_argument(
        "--warmup_epochs_contrast",
        type=int,
        default=cfg.WARMUP_EPOCHS_CONTRAST,
        help="Warmup epochs for contrastive-loss λ."
    )
    parser.add_argument(
        "--original_positive_loss",
        action="store_true",
        help="Use manual log-softmax NLL for positive pairs."
    )

    # ===== NEW ARGS BASED ON CONFIG =====
    parser.add_argument(
        "--lambda_contrast_max",
        type=float,
        default=cfg.LAMBDA_CONTRAST_MAX,
        help="Maximum weight for the contrastive loss."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=cfg.BATCH_SIZE,
        help="Training batch size."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=cfg.EPOCHS,
        help="Number of training epochs."
    )
    parser.add_argument(
        "--unfreeze_epoch",
        type=int,
        default=cfg.UNFREEZE_EPOCH,
        help="Epoch to unfreeze the encoder."
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=cfg.LEARNING_RATE,
        help="Initial learning rate."
    )
    parser.add_argument(
        "--unfreeze_learning_rate",
        type=float,
        default=cfg.UNFREEZE_LR,
        help="Learning rate after unfreezing."
    )
    parser.add_argument(
        "--tolerance",
        type=int,
        default=cfg.TOLERANCE,
        help="Early stopping tolerance."
    )

    args = parser.parse_args()
    main(args)
