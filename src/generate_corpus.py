import json
import random
import re
from pathlib import Path
import argparse

# --- Схема сущностей ---
ENTITY_TYPES = ["ИМЯ", "ДАТА", "ТЕЛЕФОН", "ПОЧТА", "ИДЕНТИФИКАТОР", "МЕСТО", "ОРГАНИЗАЦИЯ", "ВОЗРАСТ"]

FIRST_NAMES_M = ["Иван", "Петр", "Алексей", "Дмитрий", "Сергей"]
FIRST_NAMES_F = ["Анна", "Мария", "Елена", "Ольга", "Татьяна"]
LAST_NAMES = ["Иванов", "Смирнов", "Кузнецов", "Попов", "Васильев"]
CITIES = ["Москва", "Санкт-Петербург", "Петрозаводск", "Казань", "Новосибирск"]
HOSPITALS = ["ГБУЗ «Учебная больница»", "Городская поликлиника №1", "Областная больница"]
CLINICAL_TERMS = ["гипертония", "диабет", "пневмония", "аритмия", "бронхит"]

def generate_date():
    day, month, year = random.randint(1, 28), random.randint(1, 12), random.randint(1950, 2026)
    if random.random() > 0.5:
        return f"{day:02d}.{month:02d}.{year}"
    return f"{day} марта {year}"

def generate_phone():
    return f"+7 900 {random.randint(100, 999)}-{random.randint(10, 99)}-{random.randint(10, 99)}"

def generate_email():
    return f"test{random.randint(1, 100)}@example.org"

def generate_id():
    return f"полис {random.randint(1000, 9999)} {random.randint(100000, 999999)}"

def generate_age():
    return f"{random.randint(18, 95)} лет"

TEMPLATES = [
    ("Пациент {0} {1}, возраст {2}, обратился с жалобами.", ["ИМЯ", "ИМЯ", "ВОЗРАСТ"]),
    ("Контактный телефон: {0}. Почта: {1}.", ["ТЕЛЕФОН", "ПОЧТА"]),
    ("Дата приема: {0}. Врач: {1} {2}.", ["ДАТА", "ИМЯ", "ИМЯ"]),
    ("Пациентка {0} {1} из {2}.", ["ИМЯ", "ИМЯ", "МЕСТО"]),
    ("Направление из {0}. Идентификатор: {1}.", ["ОРГАНИЗАЦИЯ", "ИДЕНТИФИКАТОР"]),
    ("Дата рождения: {0}. Возраст: {1}.", ["ДАТА", "ВОЗРАСТ"]),
    ("Госпитализирован в {0}. Телефон для связи: {1}.", ["ОРГАНИЗАЦИЯ", "ТЕЛЕФОН"]),
    ("ФИО: {0} {1}. Полис: {2}.", ["ИМЯ", "ИМЯ", "ИДЕНТИФИКАТОР"]),
]

NEGATIVE_TEMPLATES = [
    "Пациент жалуется на {0}. Рекомендован покой.",
    "Анализ крови показал повышенный уровень лейкоцитов.",
    "Диагноз: {0}. Назначено лечение.",
    "В отделении наблюдается улучшение состояния.",
    "Проведена рентгенография грудной клетки.",
    "Температура тела 36.6, давление 120/80.",
]

def generate_record_v2(idx):
    if random.random() < 0.3:
        template = random.choice(NEGATIVE_TEMPLATES).format(random.choice(CLINICAL_TERMS))
        return {"id": f"rec_{idx:04d}", "text": template, "entities": [], 
                "split": "train" if idx < 400 else ("val" if idx < 450 else "test"), 
                "group": f"patient_{random.randint(1, 20)}"}

    template, types = random.choice(TEMPLATES)
    text_parts = []
    entities = []
    current_pos = 0
    
    parts = re.split(r'(\{\d+\})', template)
    type_idx = 0
    
    for part in parts:
        if re.match(r'\{\d+\}', part):
            ent_type = types[type_idx]
            if ent_type == "ИМЯ":
                val = f"{random.choice(LAST_NAMES)} {random.choice(FIRST_NAMES_M if random.random()>0.5 else FIRST_NAMES_F)}"
            elif ent_type == "ДАТА": val = generate_date()
            elif ent_type == "ТЕЛЕФОН": val = generate_phone()
            elif ent_type == "ПОЧТА": val = generate_email()
            elif ent_type == "ИДЕНТИФИКАТОР": val = generate_id()
            elif ent_type == "МЕСТО": val = f"г. {random.choice(CITIES)}"
            elif ent_type == "ОРГАНИЗАЦИЯ": val = random.choice(HOSPITALS)
            elif ent_type == "ВОЗРАСТ": val = generate_age()
            
            start = current_pos
            text_parts.append(val)
            current_pos += len(val)
            entities.append({"start": start, "end": current_pos, "type": ent_type})
            type_idx += 1
        else:
            text_parts.append(part)
            current_pos += len(part)
            
    final_text = "".join(text_parts)
    
    return {
        "id": f"rec_{idx:04d}",
        "text": final_text,
        "entities": entities,
        "split": "train" if idx < 100 else ("val" if idx < 110 else "test"),
        "group": f"patient_{random.randint(1, 20)}"
    }

def validate_corpus(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            rec = json.loads(line)
            text = rec['text']
            entities = sorted(rec['entities'], key=lambda x: x['start'])
            
            for ent in entities:
                assert 0 <= ent['start'] < ent['end'] <= len(text), f"Ошибка позиции: {ent}"
            
            for i in range(len(entities)-1):
                assert entities[i]['end'] <= entities[i+1]['start'], f"Пересечение: {entities[i]} и {entities[i+1]}"
    print("Валидация корпуса пройдена: пересечений нет, позиции корректны.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic_corpus.jsonl")
    parser.add_argument("--num_records", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    Path("data").mkdir(exist_ok=True)
    
    records = [generate_record_v2(i) for i in range(args.num_records)]
    
    with open(args.output, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            
    print(f"Сгенерировано {len(records)} записей в {args.output}")
    validate_corpus(args.output)

if __name__ == "__main__":
    main()