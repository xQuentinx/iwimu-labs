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