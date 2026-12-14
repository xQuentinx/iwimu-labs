## Z6 — końcowy test, niepewność i porównanie z modelem bazowym

Zbiór testowy: 300 przypadków (trening: 1200), oceniony raz, po zamrożeniu parametrów w Z5 (`{'max_depth': 6, 'min_samples_leaf': 5, 'random_state': 42}`). Etykiety pochodzą z silnika reguł (`label_source: "rule_engine"`).

### Wyniki na teście
```
 model accuracy balanced_accuracy f1_macro 95% CI macro-F1
drzewo    1.000             1.000    1.000   0.938 – 1.000
 dummy    0.230             0.062    0.023   0.019 – 0.027
```

### Raport klas — drzewo
```
                                        precision    recall  f1-score   support

        BIEŻNIA NA SIŁOWNI - INTERWAŁY      1.000     1.000     1.000         7
DYNAMICZNA RUNDA NA ROWERZE GRAVELOWYM      1.000     1.000     1.000         2
    DŁUGA PRZEJAŻDŻKA ROWEREM W CIENIU      1.000     1.000     1.000        36
          DŁUGI BIEG TLENOWY W TERENIE      1.000     1.000     1.000        17
   KRÓTKI BIEG O PORANKU LUB WIECZOREM      1.000     1.000     1.000         9
                 LEKKI ROZRUCH BIEGOWY      1.000     1.000     1.000         8
                MOCNY TEMPORUN BIEGOWY      1.000     1.000     1.000        11
              ROZCIĄGANIE POZA SEZONEM      1.000     1.000     1.000        69
        SAUNA I ROZCIĄGANIE NA SIŁOWNI      1.000     1.000     1.000        21
         SIŁOWNIA - TRENING CIĘŻKI FBW      1.000     1.000     1.000        21
        SPACER REGENERACYJNY W TERENIE      1.000     1.000     1.000        13
              SZOSOWY TRENING ROWEROWY      1.000     1.000     1.000        12
       SZYBKI BIEG W II ZAKRESIE TĘTNA      1.000     1.000     1.000         7
              TRENAŻER ROWEROWY W DOMU      1.000     1.000     1.000        32
        TRENING MOBILITY I JOGA W DOMU      1.000     1.000     1.000        18
        TRENING SIŁOWY W DOMU (HANTLE)      1.000     1.000     1.000        17

                              accuracy                          1.000       300
                             macro avg      1.000     1.000     1.000       300
                          weighted avg      1.000     1.000     1.000       300

```
Macierz pomyłek (wiersze: prawda, kolumny: predykcja):

```
                                                BIEŻNIA NA SIŁOWNI - INTERWAŁY  DYNAMICZNA RUNDA NA ROWERZE GRAVELOWYM  DŁUGA PRZEJAŻDŻKA ROWEREM W CIENIU  DŁUGI BIEG TLENOWY W TERENIE  KRÓTKI BIEG O PORANKU LUB WIECZOREM  LEKKI ROZRUCH BIEGOWY  MOCNY TEMPORUN BIEGOWY  ROZCIĄGANIE POZA SEZONEM  SAUNA I ROZCIĄGANIE NA SIŁOWNI  SIŁOWNIA - TRENING CIĘŻKI FBW  SPACER REGENERACYJNY W TERENIE  SZOSOWY TRENING ROWEROWY  SZYBKI BIEG W II ZAKRESIE TĘTNA  TRENAŻER ROWEROWY W DOMU  TRENING MOBILITY I JOGA W DOMU  TRENING SIŁOWY W DOMU (HANTLE)
prawda: BIEŻNIA NA SIŁOWNI - INTERWAŁY                                       7                                       0                                   0                             0                                    0                      0                       0                         0                               0                              0                               0                         0                                0                         0                               0                               0
prawda: DYNAMICZNA RUNDA NA ROWERZE GRAVELOWYM                               0                                       2                                   0                             0                                    0                      0                       0                         0                               0                              0                               0                         0                                0                         0                               0                               0
prawda: DŁUGA PRZEJAŻDŻKA ROWEREM W CIENIU                                   0                                       0                                  36                             0                                    0                      0                       0                         0                               0                              0                               0                         0                                0                         0                               0                               0
prawda: DŁUGI BIEG TLENOWY W TERENIE                                         0                                       0                                   0                            17                                    0                      0                       0                         0                               0                              0                               0                         0                                0                         0                               0                               0
prawda: KRÓTKI BIEG O PORANKU LUB WIECZOREM                                  0                                       0                                   0                             0                                    9                      0                       0                         0                               0                              0                               0                         0                                0                         0                               0                               0
prawda: LEKKI ROZRUCH BIEGOWY                                                0                                       0                                   0                             0                                    0                      8                       0                         0                               0                              0                               0                         0                                0                         0                               0                               0
prawda: MOCNY TEMPORUN BIEGOWY                                               0                                       0                                   0                             0                                    0                      0                      11                         0                               0                              0                               0                         0                                0                         0                               0                               0
prawda: ROZCIĄGANIE POZA SEZONEM                                             0                                       0                                   0                             0                                    0                      0                       0                        69                               0                              0                               0                         0                                0                         0                               0                               0
prawda: SAUNA I ROZCIĄGANIE NA SIŁOWNI                                       0                                       0                                   0                             0                                    0                      0                       0                         0                              21                              0                               0                         0                                0                         0                               0                               0
prawda: SIŁOWNIA - TRENING CIĘŻKI FBW                                        0                                       0                                   0                             0                                    0                      0                       0                         0                               0                             21                               0                         0                                0                         0                               0                               0
prawda: SPACER REGENERACYJNY W TERENIE                                       0                                       0                                   0                             0                                    0                      0                       0                         0                               0                              0                              13                         0                                0                         0                               0                               0
prawda: SZOSOWY TRENING ROWEROWY                                             0                                       0                                   0                             0                                    0                      0                       0                         0                               0                              0                               0                        12                                0                         0                               0                               0
prawda: SZYBKI BIEG W II ZAKRESIE TĘTNA                                      0                                       0                                   0                             0                                    0                      0                       0                         0                               0                              0                               0                         0                                7                         0                               0                               0
prawda: TRENAŻER ROWEROWY W DOMU                                             0                                       0                                   0                             0                                    0                      0                       0                         0                               0                              0                               0                         0                                0                        32                               0                               0
prawda: TRENING MOBILITY I JOGA W DOMU                                       0                                       0                                   0                             0                                    0                      0                       0                         0                               0                              0                               0                         0                                0                         0                              18                               0
prawda: TRENING SIŁOWY W DOMU (HANTLE)                                       0                                       0                                   0                             0                                    0                      0                       0                         0                               0                              0                               0                         0                                0                         0                               0                              17
```

Najsłabsza klasa w teście: **DYNAMICZNA RUNDA NA ROWERZE GRAVELOWYM** (recall 1.000, support 2).

### Porównanie w parach: drzewo − dummy
- różnica macro-F1: 0.977, 95% CI 0.913 – 0.980 (sparowany bootstrap percentylowy, 1000 losowań, ziarno 42, te same indeksy dla obu modeli),
- dokładny test McNemara: b = 231, c = 0, p = 5.8e-70 (α = 0,05).

Pełne wyniki: `ml/results.json`.

### DO UZUPEŁNIENIA (własnymi słowami)
- Co znaczy przedział 95% macro-F1 mojego drzewa? (niepewność wynikająca z tego, które przypadki trafiły do testu)
- Co mówi przedział różnicy i wynik testu McNemara o przewadze drzewa nad modelem bazowym? (p-value to nie prawdopodobieństwo hipotezy; duże p nie dowodzi równości)
- Ograniczenia: źródło etykiet (silnik reguł mierzy odtwarzanie reguł, nie trafność w świecie), mały support klasy DYNAMICZNA RUNDA NA ROWERZE GRAVELOWYM i innych rzadkich klas.
