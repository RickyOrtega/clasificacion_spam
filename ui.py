#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import joblib
import sys


def load_pipeline(path: str):
    try:
        pipe = joblib.load(path)
        return pipe
    except Exception as e:
        print(f"[!] No se pudo cargar el modelo desde {path}: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="spam_model.joblib", help="Ruta al .joblib entrenado con modelo.py")
    args = parser.parse_args()

    pipe = load_pipeline(args.model)
    print("==============================================")
    print("  Clasificador SPAM vs HAM  (Ctrl+C para salir)")
    print("==============================================")
    while True:
        try:
            text = input("\nEscribe un mensaje: ").strip()
            if not text:
                print("Vacío. Escribe algo o Ctrl+C para salir.")
                continue

            pred = pipe.predict([text])[0]

            prob_txt = ""
            try:
                proba = pipe.predict_proba([text])[0]
                classes = getattr(pipe, "classes_", None) or getattr(pipe.named_steps["clf"], "classes_", None)
                if classes is not None:
                    idx = list(classes).index(pred)
                    prob_txt = f" (confianza aprox: {proba[idx]*100:.1f}%)"
            except Exception:
                pass

            print(f"=> Predicción: {pred.upper()}{prob_txt}")
        except KeyboardInterrupt:
            print("\nSaliendo...")
            break


if __name__ == "__main__":
    main()
