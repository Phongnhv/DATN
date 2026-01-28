# data_utils.py
import json
import re
import torch
from torch.utils.data import Dataset
from config import MAX_LEN_COMBO

def extract_features_from_code(code: str):
    """
    Extract old and new code fragments from annotated tags.
    Tags include <ReplaceOld>, <ReplaceNew>, <Del>, <Add>.
    """
    x1 = re.findall(r"<ReplaceOld>(.*?)<ReplaceNew>", code, flags=re.DOTALL)
    x2 = re.findall(r"<ReplaceNew>(.*?)<ReplaceEnd>", code, flags=re.DOTALL)
    x3 = re.findall(r"<Del>(.*?)<DelEnd>", code, flags=re.DOTALL)
    x4 = re.findall(r"<Add>(.*?)<AddEnd>", code, flags=re.DOTALL)

    old_feature = "<extra_id_0> " + " ".join(x1 + x3) if (x1 or x3) else "<extra_id_0>"
    new_feature = "<extra_id_1> " + " ".join(x2 + x4) if (x2 or x4) else "<extra_id_1>"

    return old_feature, new_feature

def load_data(path):
    """Load JSON dataset into (comment, code, label) tuples."""
    with open(path, "r") as f:
        raw_data = json.load(f)
    return [(item["comment"], item["code"], int(item["label"])) for item in raw_data]

class CodeCommentDataset(Dataset):
    """Dataset class for tokenizing code, comments, and combined sequences."""
    def __init__(self, data, tokenizer, max_len_code, max_len_cmt):
        self.data = data
        self.tok = tokenizer
        self.max_len_code = max_len_code
        self.max_len_cmt = max_len_cmt

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        comment, code, label = self.data[idx]

        # Tokenize comment and code separately
        c_enc = self.tok(
            comment,
            max_length=self.max_len_cmt,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        k_enc = self.tok(
            code,
            max_length=self.max_len_code,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Extract diff features and build combo input
        old_feature, new_feature = extract_features_from_code(code)
        combo_text = f"{old_feature} <extra_id_0> {new_feature} <extra_id_0> {comment}".strip()

        combo_enc = self.tok(
            combo_text,
            max_length=MAX_LEN_COMBO,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "cmt_input_ids": c_enc["input_ids"].squeeze(0),
            "cmt_attention_mask": c_enc["attention_mask"].squeeze(0),
            "code_input_ids": k_enc["input_ids"].squeeze(0),
            "code_attention_mask": k_enc["attention_mask"].squeeze(0),
            "combo_input_ids": combo_enc["input_ids"].squeeze(0),
            "combo_attention_mask": combo_enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }
