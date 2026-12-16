import json
import numpy as np
from pathlib import Path
from seqeval.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch
from align_labels import LABEL2ID, ID2LABEL, char_spans_to_word_labels, align_labels

MODEL_PATH = "./results/rubert_best"

def load_and_predict():
    with open("data/synthetic_corpus.jsonl", "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    test_records = [r for r in records if r["split"] == "test"]
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)
    model.eval()
    
    all_preds = []
    all_trues = []
    error_examples = {"граница": [], "пропуск": [], "неверный_тип": []}
    
    with torch.no_grad():
        for rec in test_records:
            words, word_labels = char_spans_to_word_labels(rec["text"], rec["entities"], tokenizer)
            encoding = tokenizer(words, is_split_into_words=True, max_length=128, truncation=True, padding="max_length", return_tensors="pt")
            word_ids = encoding.word_ids()
            aligned_labels = align_labels(word_labels, word_ids, LABEL2ID)
            
            outputs = model(**encoding)
            preds = torch.argmax(outputs.logits, dim=-1).squeeze(0).numpy()
            
            mask = np.array(aligned_labels) != -100
            valid_preds = [ID2LABEL[p] for p in preds[mask]]
            valid_trues = [ID2LABEL[t] for t in np.array(aligned_labels)[mask]]
            
            all_preds.extend(valid_preds)
            all_trues.extend(valid_trues)
            
            # Сбор ошибок для галереи
            if valid_preds != valid_trues:
                for w, p, t in zip(words, valid_preds, valid_trues):
                    if p != t:
                        if p == "O" and t != "O":
                            error_examples["пропуск"].append((rec["text"], w, t, p))
                        elif p != "O" and t == "O":
                            error_examples["ложное_срабатывание"].append((rec["text"], w, t, p))
                        elif p[2:] != t[2:]:
                            error_examples["неверный_тип"].append((rec["text"], w, t, p))
                        else:
                            error_examples["граница"].append((rec["text"], w, t, p))
                            
    return all_trues, all_preds, error_examples

def main():
    print("Сбор метрик и ошибок...")
    trues, preds, errors = load_and_predict()
    
    # 1. Матрица путаницы (упрощенная, только для основных типов)
    # Убираем B- и I- префиксы для наглядности
    def simplify(labels):
        return [l[2:] if l != "O" else l for l in labels]
    
    simple_trues = simplify(trues)
    simple_preds = simplify(preds)
    
    cm = confusion_matrix(simple_trues, simple_preds, labels=["O", "ИМЯ", "ДАТА", "ТЕЛЕФОН", "ПОЧТА", "ИДЕНТИФИКАТОР", "МЕСТО", "ОРГАНИЗАЦИЯ", "ВОЗРАСТ"])
    
    print("\n--- МАТРИЦА ПУТАНИЦЫ (фрагмент) ---")
    print(cm)
    
    Path("reports").mkdir(exist_ok=True)
    np.savetxt("reports/confusion_matrix.txt", cm, fmt='%d', delimiter='\t')
    
    # 2. Сохранение галереи ошибок
    gallery_text = "# Галерея ошибок (12 примеров)\n\n"
    
    for category, items in errors.items():
        gallery_text += f"## Ошибки типа: {category}\n"
        for i, (text, word, true, pred) in enumerate(items[:3]): # Берем по 3 примера каждого типа
            gallery_text += f"**Пример {i+1}:**\n"
            gallery_text += f"- Текст: `{text}`\n"
            gallery_text += f"- Слово: `{word}`\n"
            gallery_text += f"- Истина: `{true}` | Предсказано: `{pred}`\n\n"
            
    with open("reports/error_gallery.md", "w", encoding="utf-8") as f:
        f.write(gallery_text)
        
    print("Галерея ошибок сохранена в reports/error_gallery.md")

if __name__ == "__main__":
    main()