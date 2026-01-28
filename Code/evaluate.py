# evaluate.py
import argparse
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

import config as cfg
from model import CarlCCiModel, CarlCCiModel_Ablation_NoCombo
from data_utils import load_data, CodeCommentDataset
from utils import load_best_model
from train import evaluate   # dùng lại evaluate() từ train.py


def main(args):
    device = cfg.DEVICE
    tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_NAME)

    print("Loading test data...")
    test_data = load_data(cfg.TEST_DATA_PATH)
    clean_test_data = load_data(cfg.CLEAN_TEST_DATA_PATH)

    test_ds = CodeCommentDataset(test_data, tokenizer, cfg.MAX_LEN_CODE, cfg.MAX_LEN_CMT)
    clean_test_ds = CodeCommentDataset(clean_test_data, tokenizer, cfg.MAX_LEN_CODE, cfg.MAX_LEN_CMT)

    test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False)
    clean_test_loader = DataLoader(clean_test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False)

    print(f"Initializing model: {args.model_type}")
    model_map = {
        "carlcci_model": CarlCCiModel,
        "carlcci_ablation_no_combo": CarlCCiModel_Ablation_NoCombo,
    }

    # -------------------------
    # FIXED BUG HERE
    # -------------------------
    model = model_map[args.model_type](model_name=cfg.MODEL_NAME).to(device)

    # Load best model weights
    load_best_model(model, cfg.BEST_MODEL_PATH, device)

    # Run evaluation
    print("\n==> Test Metrics:")
    test_metrics = evaluate(model, test_loader, device, args.model_type)
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    print("\n==> Clean Test Metrics:")
    clean_test_metrics = evaluate(model, clean_test_loader, device, args.model_type)
    for k, v in clean_test_metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument(
        "--model_type",
        type=str,
        default=cfg.MODEL_TYPE,
        choices=["carlcci_model", "carlcci_ablation_no_combo"],
        help="Model architecture."
    )
    args = parser.parse_args()
    main(args)
