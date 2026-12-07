"""Strojenie drzewa decyzyjnego (GridSearchCV + StratifiedGroupKFold) — Zadanie Z5."""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    auc,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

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

    # Używamy wyłącznie zbioru treningowego (test_ids pozostaje nietknięty do Z6)
    train_ids = set(podzial["train_ids"])
    df_train = df[df["sample_id"].isin(train_ids)].copy()

    X_train = df_train[cechy_x]
    y_train = df_train[cel].astype(str)
    grupy_train = X_train.astype(str).agg("|".join, axis=1)

    # 1. Pipeline (kodowanie dopasowywane osobno w każdym foldzie)
    kod = ColumnTransformer(
        transformers=[("sym", OneHotEncoder(handle_unknown="ignore"), symb)],
        remainder="passthrough",
    )
    model = Pipeline(
        steps=[
            ("kod", kod),
            ("drzewo", DecisionTreeClassifier(random_state=42)),
        ]
    )

    # 2. Siatka hiperparametrów + StratifiedGroupKFold(5)
    siatka = {
        "drzewo__max_depth": [2, 3, 4, 5, 6, 8, None],
        "drzewo__min_samples_leaf": [1, 3, 5],
    }
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    szukaj = GridSearchCV(
        estimator=model,
        param_grid=siatka,
        scoring="f1_macro",
        cv=cv,
        return_train_score=True,
        n_jobs=-1,
    )
    szukaj.fit(X_train, y_train, groups=grupy_train)

    wyniki_df = pd.DataFrame(szukaj.cv_results_)[
        [
            "param_drzewo__max_depth",
            "param_drzewo__min_samples_leaf",
            "mean_train_score",
            "mean_test_score",
            "std_test_score",
            "rank_test_score",
        ]
    ].rename(
        columns={
            "param_drzewo__max_depth": "max_depth",
            "param_drzewo__min_samples_leaf": "min_samples_leaf",
            "mean_train_score": "macro_f1_trening",
            "mean_test_score": "macro_f1_cv",
            "std_test_score": "macro_f1_cv_sd",
            "rank_test_score": "ranking",
        }
    )
    wyniki_df.to_csv(KATALOG_ML / "wyniki_cv.csv", index=False, encoding="utf-8")
    print("=== Wyniki GridSearchCV (ml/wyniki_cv.csv) ===")
    print(wyniki_df.to_string(index=False))

    # Wybór najlepszego modelu (przy remisie prostsze drzewo: mniejsza głębokość, większy liść)
    najlepszy_wynik = szukaj.best_score_
    kandydaci = wyniki_df[np.isclose(wyniki_df["macro_f1_cv"], najlepszy_wynik, atol=1e-6)].copy()
    kandydaci["depth_sort"] = kandydaci["max_depth"].fillna(999)
    kandydaci = kandydaci.sort_values(
        by=["depth_sort", "min_samples_leaf"], ascending=[True, False]
    )
    wybrany = kandydaci.iloc[0]

    wybrany_depth = None if pd.isna(wybrany["max_depth"]) else int(wybrany["max_depth"])
    wybrany_leaf = int(wybrany["min_samples_leaf"])

    najlepszy_model = Pipeline(
        steps=[
            ("kod", kod),
            (
                "drzewo",
                DecisionTreeClassifier(
                    max_depth=wybrany_depth,
                    min_samples_leaf=wybrany_leaf,
                    random_state=42,
                ),
            ),
        ]
    )
    najlepszy_model.fit(X_train, y_train)
    klasy = list(najlepszy_model.classes_)

    # 3. Wykres głębokości drzewa (ml/glebokosc.png) dla min_samples_leaf = 1
    df_gl = wyniki_df[wyniki_df["min_samples_leaf"] == 1].copy()
    etykiety_x = ["bez limitu" if pd.isna(d) else str(int(d)) for d in df_gl["max_depth"]]
    poz_x = np.arange(len(etykiety_x))

    plt.figure(figsize=(8, 4.5))
    plt.plot(poz_x, df_gl["macro_f1_trening"], marker="o", label="trening (macro-F1)")
    plt.plot(poz_x, df_gl["macro_f1_cv"], marker="s", label="walidacja CV (macro-F1)")
    plt.xticks(poz_x, etykiety_x)
    plt.xlabel("max_depth (min_samples_leaf = 1)")
    plt.ylabel("macro-F1")
    plt.title("Głębokość drzewa a wynik walidacji krzyżowej")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "glebokosc.png", dpi=150)
    plt.close()

    # 4. Raport klas out-of-fold i macierz pomyłek (na zbiorze treningowym)
    y_oof = cross_val_predict(
        najlepszy_model, X_train, y_train, cv=cv, groups=grupy_train, method="predict"
    )
    y_oof_proba = cross_val_predict(
        najlepszy_model, X_train, y_train, cv=cv, groups=grupy_train, method="predict_proba"
    )

    print("\n=== Raport klas out-of-fold (zbiór treningowy) ===")
    print(classification_report(y_train, y_oof, digits=3, zero_division=0))
    macro_f1_oof = f1_score(y_train, y_oof, average="macro", zero_division=0)
    bal_acc_oof = balanced_accuracy_score(y_train, y_oof)
    print(f"macro-F1 (OOF): {macro_f1_oof:.3f} | balanced accuracy (OOF): {bal_acc_oof:.3f}")

    cm = confusion_matrix(y_train, y_oof, labels=klasy)
    print("\n=== Macierz pomyłek out-of-fold (wiersze: prawda, kolumny: predykcja) ===")
    print(pd.DataFrame(cm, index=klasy, columns=klasy).to_string())

    # 5. Krzywa ROC (OvR) dla jawnie wybranej klasy (ml/roc.png)
    wybrana_klasa = "SIŁOWNIA - TRENING CIĘŻKI FBW"
    idx_klasy = klasy.index(wybrana_klasa)
    y_bin = (y_train == wybrana_klasa).astype(int)
    support_klasy = int(y_bin.sum())

    fpr, tpr, _ = roc_curve(y_bin, y_oof_proba[:, idx_klasy])
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6.5, 5))
    plt.plot(fpr, tpr, lw=2, label=f"ROC OvR: {wybrana_klasa} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="losowy model (AUC = 0.500)")
    plt.xlabel("odsetek fałszywych alarmów (FPR)")
    plt.ylabel("czułość (TPR)")
    plt.title(f"Krzywa ROC (OvR) — {wybrana_klasa}\n(CV out-of-fold, support = {support_klasy})")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "roc.png", dpi=150)
    plt.close()

    print(
        f"\n=== ROC OvR ===\nKlasa dodatnia: {wybrana_klasa} | Strategia: one-vs-rest | "
        f"Support (trening): {support_klasy} | Zbiór: CV out-of-fold | AUC: {roc_auc:.3f}"
    )

    # 6. Zamrożenie modelu (ml/model.joblib) i metadanych (ml/model_info.json)
    joblib.dump(najlepszy_model, KATALOG_ML / "model.joblib")
    model_info = {
        "parametry": {
            "max_depth": wybrany_depth,
            "min_samples_leaf": wybrany_leaf,
            "random_state": 42,
        },
        "metryka_wyboru": "f1_macro",
        "wartosc_cv": round(float(wybrany["macro_f1_cv"]), 4),
        "odchylenie_cv": round(float(wybrany["macro_f1_cv_sd"]), 4),
        "liczba_lisci": int(najlepszy_model.named_steps["drzewo"].get_n_leaves()),
        "klasy": klasy,
    }
    (KATALOG_ML / "model_info.json").write_text(
        json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nZapisano zamrożony model: ml/model.joblib oraz ml/model_info.json.")


if __name__ == "__main__":
    main()