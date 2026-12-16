import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification
from torch.utils.data import DataLoader
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
from align_labels import LABEL2ID, ID2LABEL, char_spans_to_word_labels, align_labels


MODEL_PATH = "./results/rubert_best"
MAX_LENGTH = 128

def load_data():
    with open("data/synthetic_corpus.jsonl", "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    
    test_records = [r for r in records if r["split"] == "test"]
    
    dataset_inputs = []
    all_true_labels = []
    
    for rec in test_records:
        words, word_labels = char_spans_to_word_labels(rec["text"], rec["entities"], tokenizer)
        encoding = tokenizer(words, is_split_into_words=True, max_length=MAX_LENGTH, truncation=True, padding="max_length", return_tensors="pt")
        
        word_ids = encoding.word_ids()
        aligned_labels = align_labels(word_labels, word_ids, LABEL2ID)
        
        dataset_inputs.append({
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(aligned_labels),
            "text": rec["text"],
            "words": words
        })
        all_true_labels.append([ID2LABEL[l] for l in aligned_labels if l != -100])
        
    return tokenizer, dataset_inputs, all_true_labels

def main():
    print("Загрузка модели и данных...")
    tokenizer, dataset_inputs, true_labels_seq = load_data()
    
    model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)
    model.eval()
    
    # Прогоняем через модель
    all_preds = []
    all_trues = []
    
    with torch.no_grad():
        for item in dataset_inputs:
            input_ids = item["input_ids"].unsqueeze(0)
            attention_mask = item["attention_mask"].unsqueeze(0)
            labels = item["labels"]
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.squeeze(0)
            
            preds = torch.argmax(logits, dim=-1).numpy()
            
            # Убираем -100
            mask = labels.numpy() != -100
            valid_preds = preds[mask]
            valid_trues = labels.numpy()[mask]
            
            all_preds.append([ID2LABEL[p] for p in valid_preds])
            all_trues.append([ID2LABEL[t] for t in valid_trues])
            
    print("\n--- ОБЩИЕ МЕТРИКИ НА ТЕСТЕ ---")
    print(f"Precision: {precision_score(all_trues, all_preds):.4f}")
    print(f"Recall:    {recall_score(all_trues, all_preds):.4f}")
    print(f"F1-score:  {f1_score(all_trues, all_preds):.4f}")
    
    print("\n--- ПОКЛАССОВЫЙ ОТЧЁТ ---")
    report = classification_report(all_trues, all_preds, zero_division=0)
    print(report)
    
    # Сохраняем отчёт в файл
    Path("reports").mkdir(exist_ok=True)
    with open("reports/metrics_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    
    # --- Анализ ошибок ---
    print("\n--- ПРИМЕРЫ ОШИБОК (где модель ошиблась) ---")
    error_count = 0
    for i, (item, preds, trues) in enumerate(zip(dataset_inputs, all_preds, all_trues)):
        if preds != trues:
            print(f"\nТекст: {item['text']}")
            for w, p, t in zip(item["words"], preds, trues):
                if p != t:
                    print(f"  Слово: '{w}' | Истина: {t} | Предсказано: {p}")
            error_count += 1
            if error_count >= 5: # Покажем первые 5 ошибок
                break

if __name__ == "__main__":
    main()