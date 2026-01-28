# utils.py
import os
import random
import numpy as np
import torch
import torch.nn as nn


def setup_seed(seed_value):
    """Set global random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed_value)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def seed_worker(worker_id):
    """Seed function for DataLoader workers."""
    from config import SEED
    worker_seed = SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def save_checkpoint(model, optimizer, scheduler, epoch, best_f1, patience_counter, checkpoint_dir):
    """Save training checkpoint."""
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": (
            model.module.state_dict()
            if isinstance(model, nn.DataParallel)
            else model.state_dict()
        ),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_f1": best_f1,
        "patience_counter": patience_counter,
    }

    latest_path = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
    torch.save(checkpoint, latest_path)
    print(f"Checkpoint saved to {latest_path}")


def load_checkpoint(checkpoint_path, model, optimizer, scheduler, device):
    """Load training checkpoint."""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return None

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint["model_state_dict"]

    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(state)
    else:
        model.load_state_dict(state)

    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    print(
        f"Resumed from epoch {checkpoint['epoch']}, "
        f"best F1: {checkpoint['best_f1']:.4f}"
    )

    return {
        "start_epoch": checkpoint["epoch"] + 1,
        "best_f1": checkpoint["best_f1"],
        "patience_counter": checkpoint["patience_counter"],
    }


def load_best_model(model, best_model_path, device):
    """Load best model weights stored during training."""
    if os.path.exists(best_model_path):
        print(f"Loading best model from {best_model_path}")
        state = torch.load(best_model_path, map_location=device)

        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(state)
        else:
            model.load_state_dict(state)

        print("Best model loaded successfully!")
    else:
        print(f"Best model not found at {best_model_path}")