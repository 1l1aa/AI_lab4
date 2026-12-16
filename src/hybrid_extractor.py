from rules_baseline import extract_entities_regex


def merge_entities(regex_ents, model_ents, priority="regex"):
    """
    Слияние результатов регулярки и модели с приоритетом полноты.
    При пересечении спанов оставляем результат согласно priority.
    """
    result = list(regex_ents)
    for me in model_ents:
        overlaps = any(
            not (me["end"] <= r["start"] or me["start"] >= r["end"])
            for r in regex_ents
        )
        if overlaps and priority == "regex":
            continue
        if overlaps and priority == "model":
            result = [r for r in result
                      if r["end"] <= me["start"] or r["start"] >= me["end"]]
        result.append(me)

    result.sort(key=lambda x: x["start"])
    cleaned = []
    for e in result:
        if cleaned and e["start"] < cleaned[-1]["end"]:
            continue
        cleaned.append(e)
    return cleaned


def hybrid_extract(text, model, tokenizer, predict_fn, priority="regex"):
    """
    Гибридное извлечение: регулярка + модель.
    predict_fn должен иметь сигнатуру predict_fn(text, model, tokenizer).
    """
    regex_ents = extract_entities_regex(text)
    model_ents = predict_fn(text, model, tokenizer)
    return merge_entities(regex_ents, model_ents, priority)


def measure_fp_growth(true_labels, model_preds, hybrid_preds):
    """
    true_labels / model_preds / hybrid_preds — списки списков BIO-меток.
    Возвращает абсолютный и относительный рост ложных срабатываний.
    """
    fp_model = 0
    fp_hybrid = 0
    for t_seq, m_seq, h_seq in zip(true_labels, model_preds, hybrid_preds):
        for t, m, h in zip(t_seq, m_seq, h_seq):
            if t == "O" and m != "O":
                fp_model += 1
            if t == "O" and h != "O":
                fp_hybrid += 1

    abs_growth = fp_hybrid - fp_model
    rel_growth = abs_growth / max(fp_model, 1)
    return {
        "fp_model": fp_model,
        "fp_hybrid": fp_hybrid,
        "fp_growth_abs": abs_growth,
        "fp_growth_rel": rel_growth,
    }