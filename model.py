#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import joblib
import pandas as pd
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import sys


def read_csv_robust(path: str) -> pd.DataFrame:
    encodings = ["utf-8", "latin-1", "iso-8859-1", "cp1252"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            last_err = e
    raise last_err


def pick_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    col_map_candidates = [
        {"Category": "Category", "Message": "Message"},
        {"label": "Category", "message": "Message"},
        {"Label": "Category", "Message": "Message"},
        {"v1": "Category", "v2": "Message"},            # SMS Spam Collection
    ]

    for cmap in col_map_candidates:
        if set(cmap.keys()).issubset(df.columns):
            df = df.rename(columns=cmap)
            break

    if not {"Category", "Message"}.issubset(df.columns):
        raise ValueError(
            f"No encuentro columnas de etiquetas y texto. columnas={list(df.columns)}\n"
            f"Se esperan columnas equivalentes a ('Category','Message') "
            f"(p. ej. ('v1','v2') o ('label','message'))."
        )
    return df[["Category", "Message"]]


def normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Message"] = df["Message"].astype(str).str.strip()
    df["Category"] = df["Category"].astype(str).str.strip()

    cat_lower = df["Category"].str.lower()

    mapping = {
        "ham": "ham",
        "spam": "spam",
        "0": "ham",
        "1": "spam",
        "ham.": "ham",
        "spam.": "spam",
        "nonspam": "ham",
        "non-spam": "ham",
        "legit": "ham",
        "junk": "spam",
    }

    df["Category"] = cat_lower.map(lambda x: mapping.get(x, x))

    df["Category"] = df["Category"].str.strip()

    df = df[df["Category"].isin(["ham", "spam"])]

    df = df.dropna(subset=["Message", "Category"])
    df = df[df["Message"].str.len() > 0]

    return df


def safe_split(X, y, test_size=0.2, random_state=42):
    counts = Counter(y)
    print("[*] Distribución FINAL (para split):", dict(counts))
    min_per_class = min(counts.values())
    stratify = y if (len(counts) >= 2 and min_per_class >= 2) else None
    if stratify is None:
        print("[!] Aviso: no se puede estratificar (≥2 por clase requerido). Se hará split SIN estratificación.")
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)


def build_model(kind: str) -> Pipeline:
    kind = kind.lower()
    if kind == "nb":
        clf = MultinomialNB(alpha=0.5)
    elif kind == "svm":
        clf = LinearSVC()
    elif kind == "logreg":
        clf = LogisticRegression(max_iter=2000)
    else:
        raise ValueError("Modelo no soportado. Usa: nb | svm | logreg")

    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("clf", clf),
    ])


def train(csv_path: str, model_kind: str, save_path: str):
    print(f"[*] Leyendo dataset: {csv_path}")
    df_raw = read_csv_robust(csv_path)
    print("[*] Columnas originales:", list(df_raw.columns))

    df = pick_columns(df_raw)

    print("[*] Conteo inicial por etiqueta (sin normalizar):")
    print(df["Category"].value_counts(dropna=False).to_string())

    df = normalize_labels(df)

    if df.empty:
        raise ValueError("Después de normalizar y filtrar, el dataset quedó vacío. Revisa tus etiquetas/columnas.")

    print("[*] Conteo después de normalizar (solo ham/spam):")
    print(df["Category"].value_counts().to_string())

    if df["Category"].nunique() < 2:
        raise ValueError("El dataset normalizado tiene solo UNA clase. Revisa mapeo de etiquetas o datos sucios.")

    X = df["Message"]
    y = df["Category"]

    X_train, X_test, y_train, y_test = safe_split(X, y, test_size=0.2, random_state=42)

    print(f"[*] Construyendo modelo: {model_kind}")
    pipe = build_model(model_kind)

    print("[*] Entrenando...")
    pipe.fit(X_train, y_train)

    print("[*] Evaluando...")
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc:.3f}")
    print("=== Classification Report ===")
    print(classification_report(y_test, preds))

    try:
        print("[*] Mostrando matriz de confusión (cierra la ventana para continuar)")
        ConfusionMatrixDisplay.from_estimator(
            pipe, X_test, y_test, display_labels=["ham", "spam"], values_format="d"
        )
        plt.title(f"Matriz de confusión ({model_kind})")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"[!] No se pudo mostrar la matriz de confusión: {e}")

    print(f"[*] Guardando modelo en: {save_path}")
    joblib.dump(pipe, save_path)
    print("[✓] Listo.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="email.csv", help="Ruta al CSV (por defecto: email.csv)")
    parser.add_argument("--model", default="nb", choices=["nb", "svm", "logreg"], help="Tipo de modelo")
    parser.add_argument("--save", default="spam_model.joblib", help="Ruta de salida del .joblib")
    args = parser.parse_args()

    train(args.csv, args.model, args.save)


if __name__ == "__main__":
    main()
