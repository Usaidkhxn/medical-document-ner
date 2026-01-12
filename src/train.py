import os
import numpy as np
import evaluate
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)
from src.config import TrainConfig
from src.data import make_tokenized_dataset

seqeval = evaluate.load("seqeval")


def compute_metrics(p, id2label):
    preds = np.argmax(p.predictions, axis=-1)
    labels = p.label_ids

    true_preds, true_labels = [], []
    for pred_seq, lab_seq in zip(preds, labels):
        cp, cl = [], []
        for pr, lb in zip(pred_seq, lab_seq):
            if lb == -100:
                continue
            cp.append(id2label[int(pr)])
            cl.append(id2label[int(lb)])
        true_preds.append(cp)
        true_labels.append(cl)

    results = seqeval.compute(predictions=true_preds, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


def main():
    cfg = TrainConfig()
    set_seed(cfg.seed)

    ds, tokenizer, labels, label2id, id2label = make_tokenized_dataset(cfg)

    model = AutoModelForTokenClassification.from_pretrained(
        cfg.model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    collator = DataCollatorForTokenClassification(tokenizer)

   
    try:
        args = TrainingArguments(
            output_dir=cfg.output_dir,
            learning_rate=cfg.lr,
            per_device_train_batch_size=cfg.batch_size,
            per_device_eval_batch_size=cfg.batch_size,
            num_train_epochs=cfg.epochs,
            weight_decay=cfg.weight_decay,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            logging_steps=50,
            report_to="none",
        )
    except TypeError:
        args = TrainingArguments(
            output_dir=cfg.output_dir,
            learning_rate=cfg.lr,
            per_device_train_batch_size=cfg.batch_size,
            per_device_eval_batch_size=cfg.batch_size,
            num_train_epochs=cfg.epochs,
            weight_decay=cfg.weight_decay,
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_steps=50,
            report_to="none",
        )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=lambda p: compute_metrics(p, id2label),
    )

    trainer.train()

    os.makedirs(cfg.output_dir, exist_ok=True)
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    metrics = trainer.evaluate()
    with open(os.path.join(cfg.output_dir, "eval_metrics.txt"), "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")

    print("Training complete. Metrics:", metrics)


if __name__ == "__main__":
    main()
