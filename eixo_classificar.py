"""
Classificador de Tickets — Eixo Estratégico
10 categorias mapeando funil de 3 fases + 4 linhas de produto + 2 transversais.

Corpus em: corpus_eixo.py
Uso:
    .venv/bin/python eixo_classificar.py                       # treina + roda demo
    .venv/bin/python eixo_classificar.py "texto do ticket"     # classifica um ticket
"""

import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report
import joblib

from corpus_eixo import CORPUS, SUBSTITUTIONS

warnings.filterwarnings("ignore")
np.random.seed(42)



def augment(text):
    results = {text}
    for orig, repl in SUBSTITUTIONS:
        if orig in text:
            results.add(text.replace(orig, repl, 1))
    return list(results)


def build_dataset():
    rows = []
    for category, templates in CORPUS.items():
        for template in templates:
            for variant in augment(template):
                rows.append({"text": variant, "category": category})
    df = pd.DataFrame(rows).drop_duplicates("text").reset_index(drop=True)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def make_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15_000,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"\b\w+\b",
            min_df=2,
        )),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=1, max_iter=2000, random_state=42),
            cv=StratifiedKFold(5, shuffle=True, random_state=42),
        )),
    ])


def train_and_save(model_path="modelo_eixo.joblib"):
    df = build_dataset()
    print(f"Dataset: {len(df):,} tickets")
    print(df["category"].value_counts().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"],
        test_size=0.2, random_state=42, stratify=df["category"]
    )

    pipeline = make_pipeline()

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, df["text"], df["category"], cv=cv, scoring="f1_macro")
    print(f"\nF1-macro CV: {scores.mean():.4f} (±{scores.std():.4f})")

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    print("\nClassification Report (holdout):")
    print(classification_report(y_test, y_pred, digits=3))

    joblib.dump(pipeline, model_path)
    print(f"Modelo salvo em: {model_path}")
    return pipeline


def classify(pipeline, ticket):
    probas = pipeline.predict_proba([ticket])[0]
    classes = pipeline.classes_
    ordem = np.argsort(probas)[::-1]
    print(f'\nTicket: "{ticket}"\n')
    print(f"{'Categoria':<14} {'Confiança':>10}")
    print("-" * 27)
    for i in ordem:
        print(f"{classes[i]:<14} {probas[i]:>9.1%}")
    pred = classes[ordem[0]]
    conf = probas[ordem[0]]
    print(f"\nPredição: {pred} ({conf:.1%})")
    print(f"Revisar humano? {'SIM' if conf < 0.5 else 'NAO'}")


if __name__ == "__main__":
    import os
    MODEL_PATH = "modelo_eixo.joblib"

    if len(sys.argv) > 1:
        ticket = " ".join(sys.argv[1:])
        if not os.path.exists(MODEL_PATH):
            print("Modelo não encontrado, treinando primeiro...")
            pipeline = train_and_save(MODEL_PATH)
        else:
            pipeline = joblib.load(MODEL_PATH)
        classify(pipeline, ticket)
    else:
        pipeline = train_and_save(MODEL_PATH)
        print("\n" + "=" * 60)
        print("DEMO — Tickets de exemplo da Eixo")
        print("=" * 60)
        for t in [
            "minha empresa de logística precisa otimizar rotas urgente",
            "vocês têm aula de geopolítica para PRF em julho",
            "comprei a apostila ontem e não recebi o link",
            "preciso investigar um possível sócio antes de assinar contrato",
            "fui cobrado duas vezes no meu cartão",
            "esqueci minha senha do portal do aluno",
        ]:
            classify(pipeline, t)
