# config.py
import torch

# ==== REPRODUCIBILITY ====
SEED = 42

# ==== CONTRASTIVE LOSS CONFIG ====
LAMBDA_CONTRAST_MAX = 0.2      # Maximum weight for contrastive loss
WARMUP_EPOCHS_CONTRAST = 0     # Linear warmup epochs for λ
ALPHA_NEG_PUSH = 0.0           # Weight for negative-push term
#LAMBDA_CONTRAST = 0.2          # Total loss = CE + λ * Contrastive
CONTRAST_TEMP = 0.08           # Temperature for InfoNCE softmax
ORIGINAL_POSITIVE_LOSS = False # Use manual NLL for positive pairs

# ==== MODEL & TOKENIZER CONFIG ====
# Valid model types: "carlcci_model", "carlcci_ablation_no_combo"
MODEL_TYPE = "carlcci_model"
MODEL_NAME = "Salesforce/codet5p-220m"

MAX_LEN_CODE = 512
MAX_LEN_CMT = 512
MAX_LEN_COMBO = 256

# ==== TRAINING CONFIG ====
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 3e-5

UNFREEZE_EPOCH = 1             # Epoch to unfreeze encoder
UNFREEZE_LR = 1e-5             # Learning rate after unfreezing

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==== EARLY STOPPING & LR SCHEDULER ====
TOLERANCE = 4
SCHEDULER_PATIENCE = 2
SCHEDULER_FACTOR = 0.5

# ==== PATHS & CHECKPOINTS ====
DATA_DIR = "datasets/JITData"

TRAIN_DATA_PATH = f"{DATA_DIR}/orgJIT_diff_train.filtered.json"
VALID_DATA_PATH = f"{DATA_DIR}/orgJIT_diff_valid.filtered.json"
TEST_DATA_PATH = f"{DATA_DIR}/orgJIT_diff_test.filtered.json"
CLEAN_TEST_DATA_PATH = f"{DATA_DIR}/orgJIT_diff_cleantest.filtered.json"

OUTPUT_DIR = "/model"
CHECKPOINT_DIR = f"{OUTPUT_DIR}/checkpoints"
BEST_MODEL_PATH = f"{OUTPUT_DIR}/best_model.pt"

SAVE_CHECKPOINT_EVERY = 1
RESUME_FROM_CHECKPOINT = None
