import re
import json

def extract_entities_regex(text):
    """
    Извлекает сущности с помощью регулярных выражений.
    Возвращает список словарей {'start': int, 'end': int, 'type': str}
    """
    entities = []
    
    # 1. Телефон (поддержка +7, 8, с пробелами и дефисами)
    phone_pattern = r'(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}'
    for match in re.finditer(phone_pattern, text):
        entities.append({"start": match.start(), "end": match.end(), "type": "ТЕЛЕФОН"})
        
    # 2. Почта
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    for match in re.finditer(email_pattern, text):
        entities.append({"start": match.start(), "end": match.end(), "type": "ПОЧТА"})
        
    # 3. Идентификатор (формат "полис 0000 000000")
    id_pattern = r'полис\s+\d{4}\s+\d{6}'
    for match in re.finditer(id_pattern, text):
        entities.append({"start": match.start(), "end": match.end(), "type": "ИДЕНТИФИКАТОР"})
        
    return entities

def test_regex_baseline():
    # Прочитаем наш сгенерированный корпус и проверим работу на 5 примерах
    with open("data/synthetic_corpus.jsonl", "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
        
    print("--- ТЕСТ РЕГУЛЯРНЫХ ВЫРАЖЕНИЙ ---")
    count = 0
    for rec in records:
        # Ищем только те записи, где есть телефон, почта или полис
        regex_ents = extract_entities_regex(rec["text"])
        if len(regex_ents) > 0:
            print(f"\nТекст: {rec['text']}")
            print(f"Найдено регулярками: {regex_ents}")
            print(f"Истинные сущности: {rec['entities']}")
            count += 1
            if count >= 5:
                break

if __name__ == "__main__":
    test_regex_baseline()