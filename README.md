# System ekspertowy – Wybór miejsca i rodzajów treningu

Regułowy system ekspertowy wspomagający dobór lokalizacji oraz rodzaju jednostki treningowej na podstawie warunków pogodowych, dostępnego czasu, celu treningowego, poziomu zmęczenia oraz preferowanego sprzętu.

## Struktura projektu

* `app.py` – interfejs webowy aplikacji zbudowany w oparciu o bibliotekę Streamlit.
* `se/silnik.py` – silnik wnioskujący (wnioskowanie w przód i wstecz) wraz z modułem wyjaśnień (`jak?`, `dlaczego?`, `co to?`).
* `se/weryfikacja.py` – automatyczny weryfikator spójności i poprawności bazy wiedzy.
* `se/test_moja_dziedzina.py` – zestaw testów jednostkowych weryfikujących przypadki typowe, graniczne, brak wyniku oraz konflikty reguł.
* `wiedza/moja_dziedzina.json` – główna baza wiedzy (25 reguł, 3-poziomowy łańcuch wnioskowania).
* `wiedza/kawa_z_bledami.json` – baza testowa zawierająca celowo wprowadzone błędy i uwagi do testów weryfikatora.

## Uruchomienie

* **Interfejs webowy (Streamlit):**
  ```bash
  python -m streamlit run app.py


  ---

## Zadanie Z4 – Dane z silnika i pierwsze drzewo decyzyjne

### 1. Porównanie wyuczonego drzewa z regułami eksperta

1. **Warunek w korzeniu (`temperatura <= -5.50` vs reguła `R17`):** Drzewo samodzielnie wybrało w korzeniu podział `temperatura <= -5.50` prowadzący bezpośrednio do klasy `ROZCIĄGANIE POZA SEZONEM`. Odpowiada to dokładnie regule `R17` (`temperatura < -5`) — dla liczb całkowitych `-5,5` jest dokładnym punktem środkowym między `-6` a `-5`.
2. **Podział po pogodzie i gorących dniach (`pogoda` oraz `czas_min <= 45.50` vs reguły `P2`, `R14`, `R15`):** Dla ładnej pogody i temperatury powyżej `22,5°C` drzewo dzieli przypadki progiem `czas_min <= 45.50` na `KRÓTKI BIEG O PORANKU LUB WIECZOREM` oraz `DŁUGA PRZEJAŻDŻKA ROWEREM W CIENIU`, co odtwarza reguły `R14` (`czas_min <= 45`) i `R15` (`czas_min > 45`).
3. **Przesunięcie progu czasu przy treningu kardio (`czas_min <= 46.00` vs reguła `R3`):** Dla brzydkiej pogody i celu `Kardio` drzewo wyznaczyło próg `czas_min <= 46.00` zamiast teoretycznego `45.50` (reguła `R3`: `czas_min <= 45`). Wynika to z losowego próbkowania — w zbiorze treningowym nie wylosowano przypadku o czasie dokładnie `46` minut dla tej kombinacji cech.

### 2. Ograniczenia i interpretacja

* **Co mierzy ocena:** Ponieważ etykiety wygenerował silnik regułowy (`label_source = rule_engine`), drzewo uczy się odtwarzać zapisane reguły eksperta, a nie weryfikować ich słuszność merytoryczną w rzeczywistości (do tego potrzebne byłyby dane z etykietami od prawdziwego trenera).
* **Wpływ ograniczenia głębokości (`max_depth=4`):** Drzewo o głębokości 4 posiada 9 liści, dlatego łączy rzadsze lub głębsze gałęzie (np. rozróżnienie zależne od zmęczenia czy preferencji miejsca w pomieszczeniu) w klasę większościową danego poddrzewa.

---

## Zadanie Z5 – Strojenie hiperparametrów i zamrożenie modelu

### 1. Wybrany model i uzasadnienie (`ml/model.joblib`, `ml/model_info.json`)

* **Parametry:** `max_depth = 6`, `min_samples_leaf = 5`, `random_state = 42` (17 liści).
* **Wynik walidacji krzyżowej (`StratifiedGroupKFold(5)`):** `macro-F1 = 0.9972 ± 0.0037` (`macro-F1` na treningu: `1.0000`).
* **Metryki out-of-fold na zbiorze treningowym:** `macro-F1 = 0.997`, `balanced accuracy = 0.997`, `accuracy = 0.998`.
* **Uzasadnienie wyboru:** Dla głębokości od `2` do `5` drzewo wykazuje wyraźne niedouczenie (`macro-F1 CV` rośnie od `0.119` przy `max_depth=2` do `0.775` przy `max_depth=5`), ponieważ reguły w bazie wiedzy wymagają miejscami 5–6 podziałów binarnych (ze względu na kodowanie *one-hot* atrybutów wielowartościowych). Przy `max_depth = 6` wynik osiąga maksimum (`0.9972 ± 0.0037`) i remisuje z głębszymi drzewami (`max_depth = 8` oraz `None`). Spośród remisujących konfiguracji wybrano model najprostszy (`max_depth = 6` oraz największe `min_samples_leaf = 5`), aby ograniczyć złożoność drzewa i ryzyko przeuczenia. Zbiór testowy (`300` rekordów z `ml/podzial.json`) pozostał nieużywany do Zadania Z6.

### 2. Lista klas zamrożonego modelu (16 klas)

1. `BIEŻNIA NA SIŁOWNI - INTERWAŁY`
2. `DYNAMICZNA RUNDA NA ROWERZE GRAVELOWYM`
3. `DŁUGA PRZEJAŻDŻKA ROWEREM W CIENIU`
4. `DŁUGI BIEG TLENOWY W TERENIE`
5. `KRÓTKI BIEG O PORANKU LUB WIECZOREM`
6. `LEKKI ROZRUCH BIEGOWY`
7. `MOCNY TEMPORUN BIEGOWY`
8. `ROZCIĄGANIE POZA SEZONEM`
9. `SAUNA I ROZCIĄGANIE NA SIŁOWNI`
10. `SIŁOWNIA - TRENING CIĘŻKI FBW`
11. `SPACER REGENERACYJNY W TERENIE`
12. `SZOSOWY TRENING ROWEROWY`
13. `SZYBKI BIEG W II ZAKRESIE TĘTNA`
14. `TRENAŻER ROWEROWY W DOMU`
15. `TRENING MOBILITY I JOGA W DOMU`
16. `TRENING SIŁOWY W DOMU (HANTLE)`