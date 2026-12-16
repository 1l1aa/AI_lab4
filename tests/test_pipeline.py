import pytest
import sys
import os
import json
from transformers import AutoTokenizer

# Добавляем пути к исходникам
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from align_labels import char_spans_to_word_labels, align_labels, LABEL2ID

def test_char_positions():
    """Тест 1: символьные позиции точно восстанавливают исходную подстроку."""
    text = "Пациент Иванов Иван."
    entities = [{"start": 8, "end": 19, "type": "ИМЯ"}]
    assert text[entities[0]["start"]:entities[0]["end"]] == "Иванов Иван"

def test_no_overlaps():
    """Тест 2: диапазоны сущностей не выходят за границы и не пересекаются."""
    with open("data/synthetic_corpus.jsonl", "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
        
    for rec in records:
        text = rec["text"]
        entities = sorted(rec["entities"], key=lambda x: x["start"])
        for ent in entities:
            assert 0 <= ent["start"] < ent["end"] <= len(text)
        for i in range(len(entities) - 1):
            assert entities[i]["end"] <= entities[i+1]["start"]

def test_align_labels():
    """Тест 3: число меток совпадает с числом токенов, спецтокены = -100."""
    tokenizer = AutoTokenizer.from_pretrained("DeepPavlov/rubert-base-cased")
    words = ["Привет", "мир"]
    word_labels = ["O", "O"]
    encoding = tokenizer(words, is_split_into_words=True)
    aligned = align_labels(word_labels, encoding.word_ids(), LABEL2ID)
    
    assert len(aligned) == len(encoding["input_ids"])
    assert aligned[0] == -100  # [CLS]
    assert aligned[-1] == -100 # [SEP]

def test_masking_logic():
    """Тест 4: маскирование не оставляет исходный идентификатор."""
    # Проверяем на синтетическом примере
    text = "Телефон: +7 900 123-45-67"
    # Имитируем сущность, найденную регуляркой или моделью
    entities = [{"start": 9, "end": 25, "type": "ТЕЛЕФОН"}]
    
    # Простая логика маскирования (справа налево)
    sorted_ents = sorted(entities, key=lambda x: x["start"], reverse=True)
    masked = text
    for ent in sorted_ents:
        masked = masked[:ent["start"]] + f"<{ent['type']}>" + masked[ent["end"]:]
        
    assert "+7 900 123-45-67" not in masked
    assert "<ТЕЛЕФОН>" in masked
    assert "Телефон:" in masked