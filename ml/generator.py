"""Generator zbioru danych i podziału trening/test — Zadanie Z4."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "se"))
from silnik import wczytaj_baze, wnioskuj_w_przod  # noqa: E402

PLIK_BAZY = ROOT / "wiedza" / "moja_dziedzina.json"
KATALOG_ML = ROOT / "ml"
KATALOG_ML.mkdir(exist_ok=True)

SEED = 42
N_PROBEK = 1500


def main():
    baza = wczytaj_baze(PLIK_BAZY)
    atrybuty = baza["atrybuty"]
    cel = baza["cel"]
    wejscia = [k for k, v in atrybuty.items() if v.get("typ") in ("liczba", "wybor")]

    rng = np.random.default_rng(SEED)
    wiersze = []
    luki = []

    for i in range(N_PROBEK):
        x = {}
        for nazwa in wejscia:
            if atrybuty[nazwa]["typ"] == "liczba":
                lo, hi = atrybuty[nazwa]["zakres"]
                x[nazwa] = int(rng.integers(lo, hi + 1))
            else:
                x[nazwa] = str(rng.choice(atrybuty[nazwa]["wartosci"]))

        fakty, _ = wnioskuj_w_przod(baza, x)
        decyzja = fakty.get(cel)
        if decyzja is None:
            luki.append(x)
            continue

        wiersze.append(
            {
                "sample_id": len(wiersze) + 1,
                **x,
                cel: decyzja,
                "label_source": "rule_engine",
            }
        )

    df = pd.DataFrame(wiersze)
    sciezka_csv = KATALOG_ML / "dane.csv"
    df.to_csv(sciezka_csv, index=False, encoding="utf-8")

    # Zapis luk decyzyjnych (przypadki bez ustalonej decyzji)
    raport_luk = {
        "seed": SEED,
        "liczba_probek": N_PROBEK,
        "liczba_luk": len(luki),
        "luki": luki,
    }
    (KATALOG_ML / "luki.json").write_text(
        json.dumps(raport_luk, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Podział 80/20 (StratifiedGroupKFold(5) - jeden fold jako test, bez przecieku duplikatów)
    grupy = df[wejscia].astype(str).agg("|".join, axis=1)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(sgkf.split(df[wejscia], df[cel], groups=grupy))

    podzial = {
        "metoda": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "test_size": 0.2,
        "random_state": SEED,
        "cechy_X": wejscia,
        "etykieta_y": cel,
        "train_ids": [int(df.iloc[i]["sample_id"]) for i in train_idx],
        "test_ids": [int(df.iloc[i]["sample_id"]) for i in test_idx],
    }
    (KATALOG_ML / "podzial.json").write_text(
        json.dumps(podzial, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    unikalne = len(df.drop_duplicates(subset=wejscia))
    print(f"Zapisano {len(df)} wierszy (unikalnych wejść: {unikalne}, luk: {len(luki)}) -> {sciezka_csv}")
    print(f"Podział: trening = {len(train_idx)}, test = {len(test_idx)} -> {KATALOG_ML / 'podzial.json'}")
    print("\nLiczebność klas (całość / trening / test):")
    df_train = df.iloc[train_idx]
    df_test = df.iloc[test_idx]
    tabela = pd.DataFrame(
        {
            "Przypadki": df[cel].value_counts(),
            "Unikalne": df.groupby(cel).apply(lambda g: len(g.drop_duplicates(subset=wejscia))),
            "Trening": df_train[cel].value_counts(),
            "Test": df_test[cel].value_counts(),
        }
    ).fillna(0).astype(int)
    print(tabela.to_string())


if __name__ == "__main__":
    main()