"""Uczenie pierwszego drzewa decyzyjnego (Pipeline + DecisionTreeClassifier) — Zadanie Z4."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "se"))
from silnik import wczytaj_baze  # noqa: E402

PLIK_BAZY = ROOT / "wiedza" / "moja_dziedzina.json"
KATALOG_ML = ROOT / "ml"


def main():
    baza = wczytaj_baze(PLIK_BAZY)
    atrybuty = baza["atrybuty"]
    cel = baza["cel"]

    symb = [k for k, v in atrybuty.items() if v.get("typ") == "wybor"]
    licz = [k for k, v in atrybuty.items() if v.get("typ") == "liczba"]
    cechy_x = symb + licz

    df = pd.read_csv(KATALOG_ML / "dane.csv")
    podzial = json.loads((KATALOG_ML / "podzial.json").read_text(encoding="utf-8"))

    # Używamy wyłącznie zbioru treningowego (test_ids pozostaje zamknięty do Z6)
    train_ids = set(podzial["train_ids"])
    df_train = df[df["sample_id"].isin(train_ids)].copy()

    X_train = df_train[cechy_x]
    y_train = df_train[cel].astype(str)

    kod = ColumnTransformer(
        transformers=[
            ("sym", OneHotEncoder(handle_unknown="ignore"), symb),
        ],
        remainder="passthrough",
    )
    model = Pipeline(
        steps=[
            ("kod", kod),
            ("drzewo", DecisionTreeClassifier(max_depth=4, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)

    drzewo = model.named_steps["drzewo"]
    nazwy_cech = list(model.named_steps["kod"].get_feature_names_out())

    tekst_drzewa = export_text(drzewo, feature_names=nazwy_cech)
    (KATALOG_ML / "drzewo.txt").write_text(tekst_drzewa, encoding="utf-8")

    print(f"Głębokość drzewa: {drzewo.get_depth()} | Liczba liści: {drzewo.get_n_leaves()}")
    print("\n=== Wyuczone reguły drzewa (ml/drzewo.txt) ===")
    print(tekst_drzewa)

    # Rysunek drzewa (ml/drzewo.png)
    plt.figure(figsize=(22, 11))
    plot_tree(
        drzewo,
        feature_names=nazwy_cech,
        class_names=list(drzewo.classes_),
        filled=True,
        rounded=True,
        fontsize=8,
    )
    plt.title("Drzewo decyzyjne (max_depth=4, zbiór treningowy)", fontsize=13)
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "drzewo.png", dpi=150)
    plt.close()
    print(f"Zapisano rysunek drzewa -> {KATALOG_ML / 'drzewo.png'}")


if __name__ == "__main__":
    main()