import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


def get_doc_text(ex, passages_field):
    passages = ex[passages_field]
    parts = []
    for p in passages:
        t = p.get("text", "")
        if isinstance(t, list):
            parts.append(" ".join([x for x in t if x]))
        elif isinstance(t, str):
            parts.append(t)
    return "\n".join([x for x in parts if x]).strip()


def build_label_set(ds, entities_field):
    labels = set(["O"])
    for split in ds.keys():
        for ex in ds[split]:
            for ent in ex[entities_field]:
                t = ent.get("type", None)
                if t:
                    labels.add(f"B-{t}")
                    labels.add(f"I-{t}")

    labels = sorted(labels)
    if "O" in labels:
        labels.remove("O")
    labels = ["O"] + labels

    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    return labels, label2id, id2label


def char_to_token_tags(text, entities, offset_mapping, label2id):
    tags = [label2id["O"]] * len(offset_mapping)

    for ent in entities:
        offsets_list = ent.get("offsets", [])
        if not offsets_list:
            continue

        start, end = offsets_list[0]
        etype = ent.get("type", None)
        if not etype:
            continue

        inside = []
        for i, (s, e) in enumerate(offset_mapping):
            if s == e:  # special tokens
                continue
            if not (e <= start or s >= end):  # overlap
                inside.append(i)

        if inside:
            tags[inside[0]] = label2id.get(f"B-{etype}", label2id["O"])
            for j in inside[1:]:
                tags[j] = label2id.get(f"I-{etype}", label2id["O"])

    return tags


def tokenize_and_align_batch(batch, tokenizer, label2id, cfg):
    """
    IMPORTANT: We flatten overflowed chunks into separate rows.
    This avoids nested lists that break DataCollator/Trainer.
    """
    texts = [get_doc_text(ex, cfg.text_field) for ex in batch]

    enc = tokenizer(
        texts,
        return_offsets_mapping=True,
        truncation=True,
        max_length=cfg.max_length,
        stride=cfg.stride,
        return_overflowing_tokens=True,
        padding=False
    )

    sample_map = enc["overflow_to_sample_mapping"]
    offset_maps = enc["offset_mapping"]

    all_labels = []
    for chunk_idx, offsets in enumerate(offset_maps):
        orig_idx = sample_map[chunk_idx]
        text = texts[orig_idx]
        entities = batch[orig_idx][cfg.entities_field]
        labels = char_to_token_tags(text, entities, offsets, label2id)
        all_labels.append(labels)

    # remove mapping fields
    enc.pop("overflow_to_sample_mapping", None)
    enc.pop("offset_mapping", None)

    enc["labels"] = all_labels
    return enc


def make_tokenized_dataset(cfg):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)

    ds = load_dataset(cfg.dataset_name, cfg.dataset_config, trust_remote_code=True)

    labels, label2id, id2label = build_label_set(ds, cfg.entities_field)

    
    def _map_fn(batch_dict):
        # rebuild list[dict] examples
        batch = []
        keys = list(batch_dict.keys())
        n = len(batch_dict[keys[0]]) if keys else 0
        for i in range(n):
            ex = {k: batch_dict[k][i] for k in keys}
            batch.append(ex)
        return tokenize_and_align_batch(batch, tokenizer, label2id, cfg)

    tokenized = ds.map(
        _map_fn,
        batched=True,
        batch_size=8,
        remove_columns=ds["train"].column_names
    )

    return tokenized, tokenizer, labels, label2id, id2label
