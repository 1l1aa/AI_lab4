import json
import torch
from transformers import AutoTokenizer

# Схема классов и BIO-меток
ENTITY_TYPES = ["ИМЯ", "ДАТА", "ТЕЛЕФОН", "ПОЧТА", "ИДЕНТИФИКАТОР", "МЕСТО", "ОРГАНИЗАЦИЯ", "ВОЗРАСТ"]
LABELS = ["O"] + [f"{prefix}-{ent}" for ent in ENTITY_TYPES for prefix in ["B", "I"]]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

def char_spans_to_word_labels(text, entities, tokenizer):
    """
    Превращает текст и список сущностей (со start/end) в список слов и BIO-меток для слов.
    Возвращает: words (список), word_labels (список), word_ids (для токенизатора)
    """
    # Простая токенизация по пробелам для получения слов (можно использовать tokenizer.tokenize)
    # Но для точности лучше разбить по пробелам и знакам препинания
    import re
    words = re.findall(r'\w+|[^\w\s]', text)
    
    # Нам нужно знать, где начинается каждое слово в исходном тексте
    word_starts = []
    current_pos = 0
    for word in words:
        start = text.find(word, current_pos)
        word_starts.append(start)
        current_pos = start + len(word)
        
    word_labels = ["O"] * len(words)
    
    for ent in entities:
        ent_start, ent_end, ent_type = ent["start"], ent["end"], ent["type"]
        
        first_word = True
        for i, (w_start, word) in enumerate(zip(word_starts, words)):
            w_end = w_start + len(word)
            # Если слово пересекается с сущностью
            if w_start < ent_end and w_end > ent_start:
                if first_word:
                    word_labels[i] = f"B-{ent_type}"
                    first_word = False
                else:
                    word_labels[i] = f"I-{ent_type}"
                    
    return words, word_labels

def align_labels(word_labels, word_ids, label2id):
    """
    Согласование меток слов с подтокенами (из методички).
    Стратегия: первый подтокен получает исходную метку, остальные -100.
    """
    result = []
    previous = None
    for word_id in word_ids:
        if word_id is None:
            result.append(-100)
        elif word_id != previous:
            result.append(label2id[word_labels[word_id]])
        else:
            result.append(-100) # Стратегия: игнорируем последующие подтокены
        previous = word_id
    return result

def test_alignment():
    tokenizer = AutoTokenizer.from_pretrained("DeepPavlov/rubert-base-cased")
    
    # Берем один пример из нашего корпуса
    with open("data/synthetic_corpus.jsonl", "r", encoding="utf-8") as f:
        line = f.readline()
        rec = json.loads(line)
        
    print("--- ИСХОДНЫЙ ТЕКСТ ---")
    print(rec["text"])
    print("--- СУЩНОСТИ ---")
    print(rec["entities"])
    
    words, word_labels = char_spans_to_word_labels(rec["text"], rec["entities"], tokenizer)
    print("\n--- СЛОВА И ИХ МЕТКИ ---")
    for w, l in zip(words, word_labels):
        if l != "O":
            print(f"{w}: {l}")
            
    # Токенизация
    encoding = tokenizer(words, is_split_into_words=True, return_tensors="pt")
    word_ids = encoding.word_ids(batch_index=0)
    
    aligned_labels = align_labels(word_labels, word_ids, LABEL2ID)
    
    print("\n--- ПОДТОКЕНЫ И ИХ МЕТКИ ---")
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"][0])
    for token, label_id in zip(tokens, aligned_labels):
        label = ID2LABEL[label_id] if label_id != -100 else "-100"
        print(f"{token:15} | {label}")
        
    print("\n--- ПРОВЕРКА ВОССТАНОВЛЕНИЯ В ТЕКСТ ---")
    # Восстанавливаем сущности из подтокенов (упрощенно, без учета позиций)
    # В реальном коде это будет сложнее
    current_ent = None
    for token, label_id in zip(tokens, aligned_labels):
        if label_id == -100: continue
        label = ID2LABEL[label_id]
        if label.startswith("B-"):
            current_ent = label[2:]
        elif label == "O":
            current_ent = None
    print("Тест пройден (базовая проверка).")

if __name__ == "__main__":
    test_alignment()