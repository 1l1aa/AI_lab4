import json
import numpy as np
import torch
from pathlib import Path
from seqeval.metrics import precision_score, recall_score, f1_score
from transformers import AutoTokenizer, AutoModelForTokenClassification

from align_labels import LABEL2ID, ID2LABEL, char_spans_to_word_labels, align_labels
from mask import predict_entities
from hybrid_extractor import hybrid_extract, measure_fp_growth

MAX_LENGTH = 128
SEEDS = [42, 123, 456]


def spans_to_word_labels(text, spans):
    """Спаны сущностей -> BIO-метки по словам."""
    import re
    words = re.findall(r'\w+|[^\w\s]', text)
    word_starts, pos = [], 0
    for w in words:
        s = text.find(w, pos)
        word_starts.append(s)
        pos = s + len(w)
    labels = ["O"] * len(words)
    for ent in spans:
        first = True
        for i, (ws, w) in enumerate(zip(word_starts, words)):
            we = ws + len(w)
            if ws < ent["end"] and we > ent["start"]:
                labels[i] = f"B-{ent['type']}" if first else f"I-{ent['type']}"
                first = False
    return words, labels


def evaluate_predictor(test_records, tokenizer, predict_fn):
    """Универсальная оценка: predict_fn(text) -> список спанов."""
    all_preds, all_trues = [], []

    for rec in test_records:
        words, word_labels = char_spans_to_word_labels(
            rec["text"], rec["entities"], tokenizer)
        enc = tokenizer(words, is_split_into_words=True,
                        max_length=MAX_LENGTH, truncation=True,
                        padding="max_length", return_tensors="pt")
        aligned = align_labels(word_labels, enc.word_ids(), LABEL2ID)
        mask = np.array(aligned) != -100
        all_trues.append([ID2LABEL[t] for t in np.array(aligned)[mask]])

        pred_spans = predict_fn(rec["text"])
        _, pred_word_labels = spans_to_word_labels(rec["text"], pred_spans)
        pred_aligned = align_labels(pred_word_labels, enc.word_ids(), LABEL2ID)
        pred_valid = [ID2LABEL[p] for p, m in zip(pred_aligned, mask) if m]
        all_preds.append(pred_valid)

    return all_trues, all_preds


def compute_metrics(trues, preds):
    p = precision_score(trues, preds, zero_division=0)
    r = recall_score(trues, preds, zero_division=0)
    f = f1_score(trues, preds, zero_division=0)
    return {"Precision": p, "Recall": r, "F1": f}


def load_model(path):
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModelForTokenClassification.from_pretrained(path)
    mdl.eval()
    return tok, mdl


def main():
    with open("data/synthetic_corpus.jsonl", "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    test_records = [r for r in records if r["split"] == "test"]

    seed_results = []
    for seed in SEEDS:
        path = f"./results/rubert_s{seed}_best"
        if not Path(path).exists():
            print(f"[SKIP] {path} не найден")
            continue
        tok, mdl = load_model(path)
        trues, preds = evaluate_predictor(
            test_records, tok,
            lambda text, mdl=mdl, tok=tok: predict_entities(text, mdl, tok))
        m = compute_metrics(trues, preds)
        m["config"] = f"RuBERT (seed={seed})"
        m["trues"] = trues
        m["preds"] = preds
        seed_results.append(m)
        print(f"seed={seed}: P={m['Precision']:.4f} R={m['Recall']:.4f} F1={m['F1']:.4f}")

    base_path = "./results/rubert_s42_best"
    if not Path(base_path).exists() and seed_results:
        base_path = f"./results/rubert_s{SEEDS[0]}_best"
    tok, mdl = load_model(base_path)

    trues_model, preds_model = evaluate_predictor(
        test_records, tok,
        lambda text: predict_entities(text, mdl, tok))
    model_metrics = compute_metrics(trues_model, preds_model)

    trues_hybrid, preds_hybrid = evaluate_predictor(
        test_records, tok,
        lambda text: hybrid_extract(text, mdl, tok, predict_entities, priority="regex"))
    hybrid_metrics = compute_metrics(trues_hybrid, preds_hybrid)

    fp = measure_fp_growth(trues_model, preds_model, preds_hybrid)

    print("\n--- СВОДНАЯ ТАБЛИЦА ---")
    print(f"{'Конфигурация':<28} | {'P':<8} | {'R':<8} | {'F1':<8}")
    print("-" * 60)
    for m in seed_results:
        print(f"{m['config']:<28} | {m['Precision']:.4f} | {m['Recall']:.4f} | {m['F1']:.4f}")
    print(f"{'RuBERT (base)':<28} | {model_metrics['Precision']:.4f} | {model_metrics['Recall']:.4f} | {model_metrics['F1']:.4f}")
    print(f"{'Гибрид regex+RuBERT':<28} | {hybrid_metrics['Precision']:.4f} | {hybrid_metrics['Recall']:.4f} | {hybrid_metrics['F1']:.4f}")

    print("\n--- РОСТ ЛОЖНЫХ СРАБАТЫВАНИЙ ---")
    print(f"FP модели:      {fp['fp_model']}")
    print(f"FP гибрида:     {fp['fp_hybrid']}")
    print(f"Рост (abs):     {fp['fp_growth_abs']}")
    print(f"Рост (rel):     {fp['fp_growth_rel']:.2%}")

    if len(seed_results) > 1:
        f1s = [m["F1"] for m in seed_results]
        print(f"\nРазброс F1 по seed: mean={np.mean(f1s):.4f} std={np.std(f1s):.4f}")

    Path("reports").mkdir(exist_ok=True)
    lines = ["# Отчёт по дополнительной части\n",
             "## Сравнение seed\n",
             "| Конфигурация | Precision | Recall | F1 |",
             "| :--- | :--- | :--- | :--- |"]
    for m in seed_results:
        lines.append(f"| {m['config']} | {m['Precision']:.4f} | {m['Recall']:.4f} | {m['F1']:.4f} |")
    lines += [
        "\n## Гибрид regex + RuBERT\n",
        "| Конфигурация | Precision | Recall | F1 |",
        "| :--- | :--- | :--- | :--- |",
        f"| RuBERT (base) | {model_metrics['Precision']:.4f} | {model_metrics['Recall']:.4f} | {model_metrics['F1']:.4f} |",
        f"| Гибрид | {hybrid_metrics['Precision']:.4f} | {hybrid_metrics['Recall']:.4f} | {hybrid_metrics['F1']:.4f} |",
        f"\n**Рост ложных срабатываний:** FP модели = {fp['fp_model']}, FP гибрида = {fp['fp_hybrid']}, "
        f"абсолютный рост = {fp['fp_growth_abs']}, относительный = {fp['fp_growth_rel']:.2%}\n",
    ]
    if len(seed_results) > 1:
        f1s = [m["F1"] for m in seed_results]
        lines.append(f"**Разброс F1 по seed:** mean={np.mean(f1s):.4f}, std={np.std(f1s):.4f}\n")
    with open("reports/extra_part_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nОтчёт сохранён: reports/extra_part_report.md")


if __name__ == "__main__":
    main()