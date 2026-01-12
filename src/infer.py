import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from src.config import TrainConfig


cfg = TrainConfig()
tok = AutoTokenizer.from_pretrained(cfg.output_dir, use_fast=True)
model = AutoModelForTokenClassification.from_pretrained(cfg.output_dir)
model.eval()

text = "The patient was diagnosed with diabetes and given metformin."
enc = tok(text, return_tensors="pt")

with torch.no_grad():
    logits = model(**enc).logits

pred = logits.argmax(-1).squeeze().tolist()
tokens = tok.convert_ids_to_tokens(enc["input_ids"].squeeze().tolist())
tags = [model.config.id2label[i] for i in pred]

for t, tag in zip(tokens, tags):
    if tag != "O":
        print(t, tag)
