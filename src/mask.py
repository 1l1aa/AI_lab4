import json
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from align_labels import LABEL2ID, ID2LABEL, char_spans_to_word_labels

MODEL_PATH = "./results/rubert_best"
MAX_LENGTH = 128

def predict_entities(text, model, tokenizer):
    """Возвращает список сущностей, предсказанных моделью, с символьными позициями."""
    # 1. Получаем слова и метки (на этот раз метки будут предсказаны моделью, а не взяты из JSON)
    words, _ = char_spans_to_word_labels(text, [], tokenizer) # передаем пустой список сущностей, т.к. нам нужны только слова
    
    # Считаем реальные символьные позиции слов
    import re
    word_starts = []
    current_pos = 0
    for word in words:
        start = text.find(word, current_pos)
        word_starts.append(start)
        current_pos = start + len(word)

    # 2. Токенизация
    encoding = tokenizer(words, is_split_into_words=True, max_length=MAX_LENGTH, truncation=True, return_tensors="pt")
    word_ids = encoding.word_ids()
    
    # 3. Предсказание
    with torch.no_grad():
        outputs = model(**encoding)
        preds = torch.argmax(outputs.logits, dim=-1).squeeze(0).numpy()
    
    # 4. Собираем предсказания по словам (берем первый подтокен слова)
    word_predictions = []
    previous_word_id = None
    for i, word_id in enumerate(word_ids):
        if word_id is not None and word_id != previous_word_id:
            word_predictions.append(ID2LABEL[preds[i]])
            previous_word_id = word_id
            
    # 5. Превращаем BIO-метки в сущности (спаны)
    entities = []
    current_ent_type = None
    current_start_idx = -1
    
    for idx, pred in enumerate(word_predictions):
        if pred.startswith("B-"):
            if current_ent_type is not None:
                # закрываем предыдущую сущность
                end_idx = word_starts[idx - 1] + len(words[idx - 1])
                entities.append({"start": current_start_idx, "end": end_idx, "type": current_ent_type})
            current_ent_type = pred[2:]
            current_start_idx = word_starts[idx]
        elif pred.startswith("I-"):
            if current_ent_type is None: # Начало с I- (модель ошиблась)
                current_ent_type = pred[2:]
                current_start_idx = word_starts[idx]
        else: # O
            if current_ent_type is not None:
                end_idx = word_starts[idx - 1] + len(words[idx - 1])
                entities.append({"start": current_start_idx, "end": end_idx, "type": current_ent_type})
                current_ent_type = None
                current_start_idx = -1
                
    # Закрываем последнюю сущность, если она не закрылась
    if current_ent_type is not None:
        end_idx = word_starts[-1] + len(words[-1])
        entities.append({"start": current_start_idx, "end": end_idx, "type": current_ent_type})

    return entities

def mask_text(text, entities):
    """
    Заменяет сущности на маркеры (например, <ИМЯ>). 
    Обрабатывает пересечения и делает замены справа налево.
    """
    # Сортируем справа налево (по убыванию start)
    sorted_entities = sorted(entities, key=lambda x: x["start"], reverse=True)
    
    masked_text = text
    for ent in sorted_entities:
        start = ent["start"]
        end = ent["end"]
        marker = f"<{ent['type']}>"
        # Замена
        masked_text = masked_text[:start] + marker + masked_text[end:]
        
    return masked_text

def main():
    print("Загрузка модели...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)
    model.eval()
    
    # Берем несколько примеров из теста
    with open("data/synthetic_corpus.jsonl", "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
        
    test_records = [r for r in records if r["split"] == "test"][:5]
    
    print("\n--- ТЕСТ МАСКИРОВАНИЯ (на предсказаниях модели) ---")
    for rec in test_records:
        print(f"\nОригинал: {rec['text']}")
        print(f"Истина:   {mask_text(rec['text'], rec['entities'])}")
        
        # Предсказания модели
        pred_entities = predict_entities(rec['text'], model, tokenizer)
        print(f"Модель:   {mask_text(rec['text'], pred_entities)}")

if __name__ == "__main__":
    main()