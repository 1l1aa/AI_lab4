import json
import argparse
import torch
import numpy as np
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
    set_seed,
)
from seqeval.metrics import precision_score, recall_score, f1_score
import evaluate

from align_labels import ENTITY_TYPES, LABEL2ID, ID2LABEL, char_spans_to_word_labels, align_labels

MODEL_NAME = "DeepPavlov/rubert-base-cased"
MAX_LENGTH = 128


def load_and_prepare_data():
    """Читает JSONL и превращает в HuggingFace Dataset с подтокенами."""
    with open("data/synthetic_corpus.jsonl", "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def preprocess_function(examples):
        all_input_ids = []
        all_attention_mask = []
        all_labels = []

        for text, entities in zip(examples["text"], examples["entities"]):
            words, word_labels = char_spans_to_word_labels(text, entities, tokenizer)
            encoding = tokenizer(
                words,
                is_split_into_words=True,
                max_length=MAX_LENGTH,
                truncation=True,
                padding="max_length",
            )
            word_ids = encoding.word_ids()
            aligned_labels = align_labels(word_labels, word_ids, LABEL2ID)

            all_input_ids.append(encoding["input_ids"])
            all_attention_mask.append(encoding["attention_mask"])
            all_labels.append(aligned_labels)

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "labels": all_labels,
        }

    dataset = Dataset.from_list(records)

    train_dataset = dataset.filter(lambda x: x["split"] == "train")
    val_dataset = dataset.filter(lambda x: x["split"] == "val")
    test_dataset = dataset.filter(lambda x: x["split"] == "test")

    train_dataset = train_dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)
    val_dataset = val_dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)
    test_dataset = test_dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)

    return tokenizer, train_dataset, val_dataset, test_dataset


metric = evaluate.load("seqeval")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    true_predictions = [
        [ID2LABEL[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [ID2LABEL[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    results = metric.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="./results/rubert")
    args = parser.parse_args()

    set_seed(args.seed)

    print("Загрузка и подготовка данных...")
    tokenizer, train_ds, val_ds, test_ds = load_and_prepare_data()

    print(f"Размер выборок: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")

    print("Загрузка модели RuBERT...")
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        seed=args.seed,
        logging_steps=10,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Начинаем обучение...")
    trainer.train()

    print("Оценка на тестовой выборке...")
    test_results = trainer.evaluate(test_ds)
    print("Результаты на тесте:", test_results)

    trainer.save_model(args.output_dir + "_best")
    tokenizer.save_pretrained(args.output_dir + "_best")
    print(f"Модель сохранена в {args.output_dir}_best")


if __name__ == "__main__":
    main()