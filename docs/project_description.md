# FocusDNA — opis projektu zaliczeniowego

**Przedmiot:** Sztuczna inteligencja  
**Kierunek:** Informatyka  
**Autorka rozszerzenia:** Anastasiia Tsyban

## 1. Cel i zakres

FocusDNA łączy metody symboliczne i uczenie maszynowe, aby analizować nawyki cyfrowe, klasyfikować poziom produktywności, grupować profile aktywności cyfrowej oraz wyszukiwać alternatywne scenariusze behawioralne. Wyniki są prezentowane w aplikacji Streamlit. System jest prototypem edukacyjnym, nie narzędziem diagnostycznym ani dowodem wpływu nawyków na produktywność.

Projekt wykorzystuje dane i część infrastruktury wcześniejszego projektu ML-projekt (Anastasiia Tsyban, Volodymyr Poleshko). Rozszerzenie obejmuje odrębną klasyfikację, klasteryzację, reprezentację wiedzy, ontologię, optymalizację i integrację metod SI.

## 2. Dane i przygotowanie

Zbiór Social Media vs Productivity zawiera 30 000 rekordów i 19 kolumn. Nie stwierdzono duplikatów. W klasyfikacji wykorzystano 27 635 rekordów ze znaną wartością `actual_productivity_score` i 13 cech behawioralnych. Klasy: Low (wynik < 3,5), Medium (3,5 ≤ wynik < 6,5), High (wynik ≥ 6,5). Progi są decyzją projektową, nie zewnętrznym standardem. Z klasyfikacji wyłączono m.in. `perceived_productivity_score`, wiek i płeć.

Podział stratyfikowany 80/20: 22 108 obserwacji treningowych i 5 527 testowych. Braki w cechach są uzupełniane medianą w Pipeline; KNN i K-Means stosują StandardScaler. Parametry transformacji są dopasowywane na danych uczących, a nie na całym zbiorze przed podziałem. Ustalono random_state=42.

## 3. Zastosowane metody SI

### 3.1. Reprezentacja wiedzy i system ekspertowy

`UserFacts` opisuje 13 parametrów wejściowych. Metoda `derive_facts()` wyznacza osiem przesłanek logicznych dotyczących snu, stresu, mediów społecznościowych, powiadomień, pracy, przerw, ekranów przed snem i czasu offline. System ekspertowy aktywuje reguły, sumuje ich wagi (maksymalnie 16), przelicza wynik na skalę 0–100 i przedstawia uzasadnienia. Progi poziomów: Low < 30, Medium od 30 do poniżej 60, High od 60. Reguły i wagi są umowne i nie są medycznie walidowane.

### 3.2. Ontologia

Moduł `FocusOntology` wykorzystuje RDFLib, RDF i OWL. Schemat ma 7 klas, 5 właściwości obiektowych i 17 właściwości danych. Profil użytkownika jest powiązany z kategoriami DigitalHabits, Lifestyle i WorkHabits oraz z aktywowanymi regułami i rekomendacjami. SPARQL pobiera i porządkuje rekomendacje. Pliki Turtle i RDF/XML znajdują się w `ontology/`. Aktywację reguł wykonuje Python; graf reprezentuje uzyskane wnioski, nie korzysta z osobnego reasonera OWL.

### 3.3. KNN i drzewo decyzyjne

KNN klasyfikuje na podstawie podobieństwa w przestrzeni standaryzowanych cech. Drzewo buduje podziały na podstawie kryterium Gini lub entropii. GridSearchCV z 3-krotną walidacją krzyżową optymalizuje F1 Macro, czyli średnią F1 dla trzech klas. Silnik wybiera klasyfikator według CV F1 Macro. DummyClassifier (most_frequent) jest punktem odniesienia.

| Model | Accuracy | Precision Macro | Recall Macro | F1 Macro |
|---|---:|---:|---:|---:|
| Dummy | 0,4757 | 0,1586 | 0,3333 | 0,2149 |
| KNN | 0,6707 | 0,7132 | 0,6316 | 0,6553 |
| Decision Tree | 0,7230 | 0,7277 | 0,7253 | 0,7264 |

Wybrane parametry KNN: k=15, p=1 (Manhattan), wagi distance. Drzewo: Gini, max_depth=2, min_samples_leaf=5. Wyniki CV F1 Macro: odpowiednio 0,6460 oraz 0,7285.

### 3.4. Klasteryzacja

K-Means segmentuje trzy zmienne: czas w mediach społecznościowych, liczbę powiadomień i czas przed ekranem przed snem. Podział: 18 000 trening, 6 000 walidacja, 6 000 test. Na walidacji porównano k=2…8 i wybrano k=4 według Silhouette Score; model końcowy dopasowano do treningu i walidacji. Testowy silhouette wynosi 0,2389. Dwie składowe PCA wyjaśniają 67,28% wariancji tej reprezentacji.

| Profil | Liczba | Media społecznościowe [h] | Powiadomienia | Ekran wieczorem [h] |
|---|---:|---:|---:|---:|
| Evening Screen Users | 7155 | 2,67 | 58,70 | 1,81 |
| Notification-Heavy Users | 8115 | 2,52 | 68,18 | 0,84 |
| Low Digital Exposure | 8954 | 2,24 | 54,06 | 0,64 |
| Social Media-Heavy Users | 5776 | 5,80 | 59,10 | 0,91 |

Liczebności opisują przypisania wszystkich rekordów, nie tylko testu. Nazwy są interpretacją względnych średnich. Model 13-cechowy uzyskał na tym podziale silhouette 0,0959, a nowe etykiety ocenione w pierwotnej przestrzeni 0,0429. Zatem poprawa dotyczy węższej reprezentacji cyfrowej, nie pełnego profilu behawioralnego.

### 3.5. Algorytm genetyczny

Chromosom ma sześć genów: media społecznościowe, powiadomienia, sen, ekran przed snem, przerwy i czas offline. Zastosowano DEAP, selekcję turniejową (3), bounded simulated binary crossover (p=0,7), bounded polynomial mutation (p=0,2; indpb=0,25) oraz Hall of Fame. Domyślna populacja wynosi 80, liczba pokoleń 40.

F = 0,6P + 0,3(1−R) − 0,1D, gdzie P to oczekiwana znormalizowana klasa produktywności, R to znormalizowany indeks reguł, D to średnia znormalizowana wielkość zmian. Wagi są założeniem projektu.

W zapisanym eksperymencie fitness wzrósł z 0,3162 do 0,4933, a indeks reguł zmalał z 93,75 do 31,25. P pozostało 0,4957. Wynik pokazuje poprawę funkcji celu, głównie przez aktywację mniejszej liczby reguł; nie oznacza poprawy rzeczywistej produktywności.

## 4. Diagnostyka modeli

Drzewo końcowe wykorzystuje tylko `job_satisfaction_score`. Eksperyment ablacyjny (5-fold CV, osobna siatka konfiguracji) porównuje wszystkie 13 cech, samą satysfakcję zawodową i zestaw bez tej cechy. Najlepszy wariant w tej siatce z pełnym zestawem lub jedną cechą uzyskuje identyczny testowy F1 Macro 0,7264. Po wyłączeniu satysfakcji najlepszy według CV wariant osiąga około 0,2196. Alternatywne drzewo o głębokości 5 z pełnym zestawem wykorzystuje 9 cech, ale testowy F1 Macro wynosi około 0,7251. Większa liczba podziałów nie gwarantuje lepszej generalizacji.

Nie stwierdzono na tej podstawie jednoznacznego target leakage: należy poznać sposób pozyskania i generowania zmiennych. Wielokrotna analiza tej samej próby testowej oznacza, że wyniki są eksploracyjne i wymagają zewnętrznej walidacji.

## 5. Integracja, interfejs i testowanie

`FocusDNAEngine` integruje klasyfikatory, K-Means, PCA, system ekspertowy i optymalizację. Ontologia jest tworzona w zakładce Knowledge. Interfejs ma siedem zakładek; profil i wynik optymalizacji znajdują się w stanie sesji. Raporty są zapisywane lokalnie przez skrypty treningowe. Nie ma wymogu zewnętrznego API do analizy.

Testy obejmują m.in. reguły, aktualizację profilu RDF, SPARQL, eksport, podział danych, klasyfikację, klasteryzację, optymalizację, integrację silnika i diagnostykę. Pełny wynik testów należy ustalić poleceniem `python -m pytest tests/ -v` po przygotowaniu modeli.

Materiały do demonstracji: `reports/decision_tree.png`, `reports/decision_tree_confusion_matrix.png`, `reports/knn_confusion_matrix.png`, `reports/behavioral_clusters.png`, `reports/cluster_heatmap.png`, `reports/silhouette_analysis.png`, `reports/genetic_convergence.png` i `reports/tree_ablation.csv`.

## 6. Bezpieczeństwo i ograniczenia

Dane profilu nie wymagają zewnętrznych usług. Eksport CSV i Turtle może zawierać informacje o profilu; należy udostępniać go świadomie. Modele joblib powinny być generowane lokalnie, ponieważ deserializacja niezaufanych plików może wykonać kod. Lokalne uruchomienie zaleca adres 127.0.0.1. Pliki środowisk, sekrety i modele są ignorowane przez Git. Audyt znanych podatności zależności jest odrębnym krokiem.

Ograniczenia: nieznany mechanizm generowania zbioru, dominująca cecha w drzewie, częściowo nakładające się klastry, umowne progi i wagi ekspertowe, brak dowodu przyczynowości, brak niezależnej zewnętrznej walidacji. Optymalizacja jest symulacją matematyczną, a nie obietnicą zmiany produktywności.

## 7. Wnioski

Projekt demonstruje siedem metod SI w jednej aplikacji. Najważniejszy wniosek eksperymentalny dotyczy rozróżnienia jakości predykcji, interpretowalności i optymalizacji funkcji celu. W dalszej pracy warto zweryfikować pochodzenie danych, zebrać niezależne obserwacje i ocenić rzeczywistą przydatność rekomendacji.

## Źródła

- Zbiór danych: https://www.kaggle.com/datasets/mahdimashayekhi/social-media-vs-productivity
- Projekt bazowy: https://github.com/asitsy/ML-projekt
- Dokumentacja użytych bibliotek: https://scikit-learn.org/ ; https://rdflib.readthedocs.io/ ; https://deap.readthedocs.io/ ; https://docs.streamlit.io/ .
- Wyniki własne zapisane w `reports/` w wersji projektu objętej opisem.
