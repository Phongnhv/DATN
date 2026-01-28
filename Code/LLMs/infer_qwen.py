import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json
from tqdm import tqdm

base_model = "Qwen/Qwen2.5-Coder-7B-Instruct"
adapter_repo = "BienKieu/qwen-coder-7b-lora"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)
model = PeftModel.from_pretrained(model, adapter_repo)
model.eval()

system_prompt = "You are a model that determines whether a code snippet and its accompanying comment are consistent or inconsistent."

inference_prompt_style = """
### Instruction:
Given:
- A code comment (`comment`)
- Its corresponding source code (`code`)

Your task:
- Predict `0` if the comment is consistent with the code
- Predict `1` if the comment is inconsistent with the code
- Do not explain your answer.

### Input:
comment: {}
code: {}

### Response:
"""

def load_data(path):
    with open(path, 'r') as f:
        raw_data = json.load(f)
    samples = []
    for item in raw_data:
        samples.append({
            "comment": item["comment"],
            "code": item["code"],
            "label": item["label"]
        })
    return samples

test_data = load_data("./data/orgJIT_structured_test.filtered.json")
clean_data = load_data("./data/orgJIT_structured_clean_test.filtered.json")

def run_inference(data):
    y_true, y_pred = [], []
    for item in tqdm(data):
        prompt = inference_prompt_style.format(item["comment"], item["code"])
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False
            )
        output_ids = generated_ids[0][len(inputs.input_ids[0]):]
        pred_text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        pred_label = int(pred_text[0])
        y_true.append(item["label"])
        y_pred.append(pred_label)
        del inputs, generated_ids, output_ids
        torch.cuda.empty_cache()
    return y_true, y_pred

y_true_test, y_pred_test = run_inference(test_data)
y_true_clean, y_pred_clean = run_inference(clean_data)

def compute_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }

metrics_test = compute_metrics(y_true_test, y_pred_test)
metrics_clean = compute_metrics(y_true_clean, y_pred_clean)

print("=== Test Dataset Metrics ===")
print(metrics_test)
print("=== Clean Dataset Metrics ===")
print(metrics_clean)