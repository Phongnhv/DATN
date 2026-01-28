import torch, os, gc
import pandas as pd
from datasets import Dataset
from huggingface_hub import HfApi, login
import json
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import re

def load_data(path):
    with open(path, 'r') as f:
        raw_data = json.load(f)
    samples = []
    for item in raw_data:
        samples.append({
            "comment": item["comment"],
            "code": item["code"],
            "label": "consistent" if item["label"] == 0 else "inconsistent"
        })
    return samples

train_data = load_data("./data/orgJIT_structured_train.filtered.json")
valid_data = load_data("./data/orgJIT_structured_valid.filtered.json")

hf_token = "X"
login(hf_token)

gc.collect()
torch.cuda.empty_cache()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model_dir = "deepseek-ai/deepseek-coder-6.7b-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)

model.config.use_cache = False
model.config.pretraining_tp = 1
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

system_prompt = "You are a model that determines whether a code snippet and its accompanying comment are consistent or inconsistent."

inference_prompt_style = """
### Instruction:
Given:
- A code comment (`comment`)
- Its corresponding source code (`code`)

Your task:
- Output "consistent" if the comment accurately describes the code.
- Output "inconsistent" if the comment does not match the code.
- Do not explain your answer. Output only one word "consistent" or "inconsistent".

### Input:
comment: {}
code: {}

### Response:
"""

def formatting_prompts_func(examples):
    comts = examples["comment"]
    codes = examples["code"]
    labels = examples["label"]
    all_messages = []
    for comt, code, label in zip(comts, codes, labels):
        user_content = inference_prompt_style.format(comt, code)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": label}
        ]
        all_messages.append(messages)
    return {"messages": all_messages}

dataset_train = Dataset.from_list(train_data)
dataset_valid = Dataset.from_list(valid_data)
original_columns = list(train_data[0].keys())

sample = dataset_train[10]
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": inference_prompt_style.format(sample['comment'], sample['code'])}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
generated_ids = model.generate(**model_inputs, max_new_tokens=1, do_sample=False)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
content = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
print("### BEFORE TRAINING")
print(content)

dataset_train = dataset_train.map(formatting_prompts_func, batched=True, remove_columns=original_columns)
dataset_valid = dataset_valid.map(formatting_prompts_func, batched=True, remove_columns=original_columns)

peft_config = LoraConfig(
    lora_alpha=16,
    lora_dropout=0.1,
    r=32,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","o_proj","v_proj","gate_proj","up_proj","down_proj"]
)

model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

training_arguments = TrainingArguments(
    output_dir="output_deepseekcoder",
    per_device_train_batch_size=64,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=1,
    optim="paged_adamw_32bit",
    num_train_epochs=3,
    logging_strategy="steps",
    logging_steps=100,
    warmup_ratio=0.03,
    learning_rate=5e-5,
    bf16=True,
    group_by_length=True,
    report_to="none",
    eval_strategy="epoch",
)

trainer = SFTTrainer(
    model=model,
    args=training_arguments,
    processing_class=tokenizer,
    peft_config=peft_config,
    train_dataset=dataset_train,
    eval_dataset=dataset_valid
)

gc.collect()
torch.cuda.empty_cache()
model.config.use_cache = False
trainer.train()

repo_name = "BienKieu/deepseekcoder-lora"
api = HfApi(token=hf_token)
api.create_repo(repo_id=repo_name, private=False, exist_ok=True)

save_dir = "final_model_deepseekcoder"
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
model.push_to_hub(repo_name)
tokenizer.push_to_hub(repo_name)