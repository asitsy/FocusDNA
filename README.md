# FocusDNA

Hybrydowy system sztucznej inteligencji do analizy nawyków cyfrowych, klasyfikacji produktywności i optymalizacji scenariuszy behawioralnych.

Projekt zaliczeniowy — Sztuczna inteligencja, Informatyka, Collegium Da Vinci. Autorka rozszerzenia FocusDNA: Anastasiia Tsyban.

## Funkcjonalność

- Reprezentacja wiedzy: `UserFacts`, fakty pierwotne i pochodne.
- System ekspertowy: osiem ważonych reguł, indeks obciążenia i rekomendacje.
- Ontologia RDF/OWL oraz zapytania SPARQL.
- KNN i drzewo decyzyjne: trzy klasy produktywności, porównanie z klasyfikatorem bazowym.
- K-Means: segmentacja aktywności cyfrowej i wizualizacja PCA.
- Algorytm genetyczny: optymalizacja zdefiniowanej funkcji przystosowania.
- Streamlit: Overview, Analysis, Knowledge, Clusters, Optimization, Models, Diagnostics.

## Uruchomienie lokalne

Wymagany jest Python 3.13 (środowisko autorki: 3.13.5). Uruchamiaj polecenia z katalogu głównego projektu. Zalecane jest osobne środowisko:

```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell (zamiast poprzedniego polecenia):
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements-release.txt
python -m pip check
```

Plik `requirements-release.txt` zawiera bezpośrednie zależności w wersjach zapisanych w środowisku autorki. `requirements-lock.txt`, jeżeli dołączony, jest zapisem pełnego środowiska macOS, a nie uniwersalnym plikiem instalacyjnym.

Jeżeli katalog `artifacts/` zawiera cztery modele wygenerowane lokalnie i pochodzące z zaufanego źródła, można od razu uruchomić aplikację:

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Otwórz http://localhost:8501. Nie używaj `streamlit hello` ani `stream_app.py` — ten drugi plik należy do projektu bazowego.

### Odtworzenie modeli po sklonowaniu repozytorium

Modele binarne nie są wersjonowane w Git. W świeżej kopii repozytorium wykonaj:

```bash
python -m src.classification.train
python -m src.classification.diagnostics
python -m src.clustering.train
python -m src.optimization.run
python -m src.knowledge.ontology
python -m streamlit run app.py --server.address 127.0.0.1
```

Trenowanie wykorzystuje lokalny plik CSV i nie wymaga płatnego API. Raporty mogą zostać nadpisane przez ponowne eksperymenty. Nie wczytuj plików `.joblib` z niezaufanych źródeł.

### Testowanie

```bash
python -m pytest tests/ -v
```

Testy integracyjne optymalizacji i silnika wymagają wcześniej wygenerowanych modeli. W katalogu `tests/` są również zachowane testy projektu bazowego.

## Wyniki zapisane w repozytorium

| Model | Accuracy | F1 Macro | CV F1 Macro |
|---|---:|---:|---:|
| Dummy (most frequent) | 47,57% | 21,49% | — |
| KNN | 67,07% | 65,53% | 64,60% |
| Decision Tree | 72,30% | 72,64% | 72,85% |

K-Means: 4 klastry, testowy Silhouette Score 0,2389 w przestrzeni trzech cech cyfrowych; PCA (2 składowe) wyjaśnia 67,28% wariancji w tej reprezentacji.

Przykład optymalizacji: fitness 0,3162 → 0,4933; indeks reguł 93,75 → 31,25; znormalizowany wynik klasyfikatora 0,4957 → 0,4957. Są to wartości modelowe, nie pomiar rzeczywistej poprawy produktywności.

## Struktura

```text
FocusDNA/
├── app.py                     # Aplikacja Streamlit
├── data/                      # Zbiór danych
├── src/
│   ├── knowledge/             # Fakty, reguły, ontologia
│   ├── classification/        # KNN, drzewo, baseline, diagnostyka
│   ├── clustering/            # K-Means, metryki, PCA
│   ├── optimization/          # Funkcja fitness, algorytm genetyczny
│   ├── engine/                # Integracja i interpretacja
│   ├── focus_config.py
│   └── focus_preprocessing.py
├── ontology/                  # RDF/OWL
├── reports/                   # Wyniki i wykresy
├── tests/
├── artifacts/                 # Generowane lokalnie modele
└── docs/project_description.md
```

## Ograniczenia

Drzewo wybrane na podstawie CV korzysta wyłącznie z `job_satisfaction_score`. Ablation study potwierdza ograniczony sygnał predykcyjny innych cech w tym zbiorze. Nie ustalono pochodzenia tej zmiennej na tyle dokładnie, aby wykluczyć proxy targetu. Wyniki nie dowodzą przyczynowości; powtórne eksperymenty na tym samym podziale są eksploracyjne. Klastry opisują aktywność cyfrową, a nie osobowość. Reguły i fitness są założeniami prototypu. Szczegóły: [opis projektu](docs/project_description.md).

## Źródła i autorstwo

Dane: [Social Media vs Productivity — Kaggle](https://www.kaggle.com/datasets/mahdimashayekhi/social-media-vs-productivity). Przed dalszą publiczną dystrybucją należy zweryfikować warunki licencji zbioru.

FocusDNA rozszerza wcześniejszy projekt [ML-projekt](https://github.com/asitsy/ML-projekt) wykonany przez Anastasiia Tsyban i Volodymyra Poleshko. Zachowano zbiór danych i część infrastruktury oraz historii Git; nowe moduły realizują metody SI opisane powyżej. Ponowne wykorzystanie materiałów podlega zasadom zaliczenia przedmiotu.
