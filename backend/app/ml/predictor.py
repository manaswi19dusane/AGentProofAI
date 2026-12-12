def predict_ticket(text: str, model, vectorizer, *, include_score: bool = False) -> tuple[str, float | None]:
    features = vectorizer.transform([text.lower()])
    category = str(model.predict(features)[0])
    score = None
    if include_score and callable(getattr(model, "predict_proba", None)):
        index = list(model.classes_).index(category)
        score = float(model.predict_proba(features)[0][index])
    return category, score
