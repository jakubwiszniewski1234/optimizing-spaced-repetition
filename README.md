# MODELOWANIE PROCESU UCZENIA SIĘ I ZAPOMINANIA ZA POMOCĄ MODELI LOGISTYCZNYCH W RAMACH FRAMEWORKU KTM

## O projekcie
Projekt dotyczy modelowania procesu uczenia się i zapominania w ramach fra-
meworku Knowledge Tracing Machines (KTM). Porównano wybrane modele
logistyczne (IRT, PFA, Best-LR, DAS3H) w zadaniu estymacji prawdopodo-
bieństwa poprawnej odpowiedzi ucznia. Zbadano wpływ charakterystyki zbioru
danych na skuteczność predykcji oraz zaproponowano modyfikację DAS3H-CJ z
krótszymi oknami czasowymi dopasowanymi do intensywnych sesji lekcyjnych.

Praca realizowana była w ramach przedmiotu Projekt Inżynierski, realizowanego na Politechnice Wrocławskiej na kierunku Matematyka i analiza danych na 7 semestrze.

**Autorzy Projektu**: Mateusz Cieślak, Jakub Wiszniewski

Kody tego repozytorium były oparte na repozytoriach, które stanowiły punkt wyjścia do rozpoczęcia projektu:
- https://github.com/BenoitChoffin/das3h
- https://github.com/jilljenn/ktm
- https://github.com/theophilegervet/learner-performance-prediction
## Narzędzia
1. Python 3.14 (conda) - w tym biblioteki NVIDIA RAPIDS (cuDF, cuML), numpy, scikit-learn, matplotlib. Wszystkie biblioteki użyte w projekcie ze środowiska conda oraz pip zapisane są odpowiednio w plikach `src/conda_requirements.txt` i `src/pip_requirements.txt`.
2. Narzędzia pracy kolaboracyjnej: m.in. Trello, Github, Overleaf

## Uruchomienie
Aby powtórzyć badania należy sklonować repozytorium:

```sh
git clone https://github.com/jakubwiszniewski1234/optimizing-spaced-repetition.git 
```

Przed uruchomieniem skryptów z folderu `src`, należy najpierw przygotować zbiory danych i zapisać je w folderze `data`. Projekt jest przystosowany do trenowania modeli regresji logistycznej na następujących zbiorach:
1. [Algebra 2005-2006]([https://pslcdatashop.web.cmu.edu/KDDCup/downloads.jsp](https://pslcdatashop.web.cmu.edu/KDDCup/downloads.jsp "https://pslcdatashop.web.cmu.edu/KDDCup/downloads.jsp")) `algebra05`
2. [ASSISTments12](https://sites.google.com/site/assistmentsdata/datasets/2012-13-school-data-with-affect ) `assistments12`
3. [neurIPS2020](https://www.eedischool.com/projects/neurips-education-challenge) `neurips2020`

Następnie należy wywołać poniższy skrypt, który wykonuje preprocessing oraz podział danych metodą 5-fold cross validation, przygotowując także macierz Q.

```sh
python prepare_data.py --dataset <dataset>
```

Po przygotowaniu danych należy zastosować kodowanie z elementami definiującymi wybrany model, a następnie dla macierzy wynikowej rozpocząć trening. Choć można wywołać osobno procedury kodowania `encode.py` (lub `encode_batch.py`) oraz trenowanie modelu `train_lr.py`, przygotowano skrypty `run.sh` i `run_batch.sh`, uruchamiające oba procesy jeden po drugim.

```sh
./run.sh <model_flag> --dataset <dataset> [--iter <iterations>] [--starting_fold <fold_to_start>] [--cpu]
```

Argumenty potrzebne do wywłoania skryptu:
- `<model_flag>` określa model, dla którego stosowano jest kodowanie i trenowanie. Zaimplementowane są modele: `--irt`, `--pfa`, `--das3h`, `--das3h-cj` oraz `--best-lr`
- `<dataset>` oznacza wybór zbioru danych, na którym ma nastąpić uczenie modelu
- `<iterations>` definiuje maksymalną liczbę iteracji w algorytmie L-BFGS
- `<fold_to_start>` decyduje o numerze foldu, od którego zacząć trenowanie -- flaga była używana w razie potrzeby kontynuacji przerwanego działania programu
- użycie flagi `--cpu` wymusza trening na procesorze (domyślnie trenowano na GPU)

Polecenie `./run.sh` można zastąpić przez `./run_batch.sh`, które działa analogicznie do pierwotnej komendy, lecz jest przystosowane do zbiorów danych o znacznie większej liczbie interakcji. Oba polecenia zapisują wyniki w pliku `results.csv` w odpowiednich folderach z danymi.

## Wyniki eksperymentu
### Algebra05

| Model        |            AUC            |            ACC            |            NLL            |            MSE            |
| :----------- | :-----------------------: | :-----------------------: | :-----------------------: | :-----------------------: |
| **IRT**      |   $0.77205 \pm 0.00538$   |   $0.80152 \pm 0.00668$   |   $0.45325 \pm 0.00943$   |   $0.14510 \pm 0.00398$   |
| **PFA**      |   $0.76382 \pm 0.00789$   |   $0.79089 \pm 0.00796$   |   $0.46178 \pm 0.01124$   |   $0.14948 \pm 0.00476$   |
| **Best-LR**  |   $0.82656 \pm 0.00650$   |   $0.81778 \pm 0.00694$   |   $0.41182 \pm 0.00976$   |   $0.13067 \pm 0.00405$   |
| **DAS3H**    |   $0.83328 \pm 0.00610$   |   $0.81908 \pm 0.00698$   |   $0.40561 \pm 0.01092$   |   $0.12869 \pm 0.00418$   |
| **DAS3H-CJ** | **$0.83800 \pm 0.00582$** | **$0.82092 \pm 0.00674$** | **$0.40163 \pm 0.01060$** | **$0.12735 \pm 0.00403$** |

### ASSISTments12
| Model        |            AUC            |            ACC            |            NLL            |            MSE            |
| ------------ | :-----------------------: | :-----------------------: | :-----------------------: | :-----------------------: |
| **IRT**      |   $0.70513 \pm 0.00163$   |   $0.72178 \pm 0.00190$   |   $0.55485 \pm 0.00197$   |   $0.18694 \pm 0.00087$   |
| **PFA**      |   $0.67902 \pm 0.00293$   |   $0.71432 \pm 0.00229$   |   $0.56923 \pm 0.00210$   |   $0.19264 \pm 0.00093$   |
| **Best-LR**  |   $0.75716 \pm 0.00236$   |   $0.74538 \pm 0.00207$   |   $0.52026 \pm 0.00230$   |   $0.17292 \pm 0.00103$   |
| **DAS3H**    |   $0.75652 \pm 0.00226$   |   $0.74369 \pm 0.00193$   |   $0.52124 \pm 0.00227$   |   $0.17344 \pm 0.00096$   |
| **DAS3H-CJ** | **$0.75996 \pm 0.00220$** | **$0.74557 \pm 0.00188$** | **$0.51813 \pm 0.00214$** | **$0.17224 \pm 0.00091$** |

### neurIPS2020
| Model        |            AUC            |            ACC            |            NLL            |            MSE            |
| ------------ | :-----------------------: | :-----------------------: | :-----------------------: | :-----------------------: |
| **IRT**      |   $0.68193 \pm 0.00160$   |   $0.67041 \pm 0.00129$   |   $0.60394 \pm 0.00141$   |   $0.20841 \pm 0.00057$   |
| **PFA**      |   $0.74146 \pm 0.00088$   |   $0.70478 \pm 0.00067$   |   $0.57184 \pm 0.00082$   |   $0.19389 \pm 0.00035$   |
| **Best-LR**  |   $0.78838 \pm 0.00075$   |   $0.73305 \pm 0.00070$   |   $0.53242 \pm 0.00093$   |   $0.17799 \pm 0.00037$   |
| **DAS3H**    |   $0.79431 \pm 0.00068$   |   $0.73734 \pm 0.00061$   |   $0.52772 \pm 0.00086$   |   $0.17592 \pm 0.00033$   |
| **DAS3H-CJ** | **$0.79718 \pm 0.00058$** | **$0.73989 \pm 0.00059$** | **$0.52526 \pm 0.00082$** | **$0.17481 \pm 0.00032$** |

## Literatura

1. Robert A. Bjork. Memory and Metamemory Considerations in the Training of Human Beings. In *Metacognition: Knowing about Knowing*, pages 185–205. MIT Press, 1994
2. Nicholas J. Cepeda, Edward Vul, Doug Rohrer, John T. Wixted, and Harold Pashler. Spacing Effects in *Learning: A Temporal Ridgeline of Optimal Retention. Psychological Science*, 19(11):1095–1102, 2008
3. Benoît Choffin, Fabrice Popineau, Yolaine Bourda, and Jill-Jênn Vie. DAS3H: Modeling Student Learning and Forgetting for Optimally Scheduling Distributed Practice of Skills. In *Proceedings of the 12th International Conference on Educational Data Mining (EDM 2019)*, pages 29–38, 2019
4. Hermann Ebbinghaus. *Memory: A Contribution to Experimental Psychology*. Teachers College, Columbia University, New York, 1913. Tłum. H. A. Ruger, C. E. Bussenius; oryg. Über das Gedächtnis, 1885
5. Mingyu Feng, Neil Heffernan, and Kenneth R. Koedinger. Addressing the Assessment Challenge with an Online System that Tutors as it Assesses. *User Modeling and User-Adapted Interaction*, 19(3):243–266, 2009.
6. Theophile Gervet, Jeff Schneider, Kenneth R. Koedinger, and Tom Mitchell. When is Deep Learning the Best Approach to Knowledge Tracing? *Journal of Educational Data Mining*, 12(3):31–54, 2020.
7. Henry L. Roediger III and Jeffrey D. Karpicke. Test-Enhanced Learning: Taking Memory Tests Improves Long-Term Retention. *Psychological Science*, 17(3):249–255, 2006.
8. Philip I. Pavlik Jr., Hao Cen, and Kenneth R. Koedinger. Performance Factors Analysis – A New Alternative to Knowledge Tracing. In *Proceedings of the 14th International Conference on Artificial Intelligence in Education (AIED 2009)*, pages 531–538, 2009.
9. Sebastian Leitner. *So lernt man lernen.* Herder, Freiburg im Breisgau, 1972.
10. Robert V. Lindsey, Jeffery D. Shroyer, Harold Pashler, and Michael C. Mozer. Improving Students’ Long-Term Knowledge Retention Through Personalized Review. *Psychological Science*, 25(3):639–647, 2014.
11. Steven Ritter, John R. Anderson, Kenneth R. Koedinger, and Albert Corbett. Cognitive Tutor: Applied Research in Mathematics Education. *Psychonomic Bulletin & Review*, 14(2):249–255, 2007.
12. John Stamper, Alexandru Niculescu-Mizil, Steven Ritter, Geoffrey J. Gordon, and Kenneth R. Koedinger. Algebra I 2005–2006 and Bridge to Algebra 2006–2007. Development Data Sets from KDD Cup 2010 Educational Data Mining Challenge. Pittsburgh Science of Learning Center (PSLC) DataShop, 2010.
13. Behzad Tabibian, Utkarsh Upadhyay, Abir De, Ali Zarezade, Bernhard Schölkopf, and Manuel Gomez-Rodriguez. Enhancing Human Learning via Spaced Repetition Optimization. *Proceedings of the National Academy of Sciences*, 116(10):3988–3993, 2019.
14. Kikumi K. Tatsuoka. Rule Space: An Approach for Dealing with Misconceptions Based on Item Response Theory. *Journal of Educational Measurement*, 20(4):345–354, 1983.
15. Wim J. van der Linden and Ronald K. Hambleton. Handbook of Modern Item Response Theory. *Springer Science & Business Media*, New York, 2013
16. Jill-Jênn Vie and Hisashi Kashima. Knowledge Tracing Machines: Factorization Machines for Knowledge Tracing. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 33, pages 750–757, 2019
17. Zichao Wang, Angus Lamb, Evgeny Saveliev, Pashmina Cameron, Yordan Zaykov, José Miguel Hernández-Lobato, Richard E. Turner, Richard G. Baraniuk, Craig Barton, Simon Peyton Jones, Simon Woodhead, and Cheng Zhang. Instructions and Guide for Diagnostic Questions: The NeurIPS 2020 Education Challenge. *arXiv preprint arXiv:2007.12061*, 2020
18. What Works Clearinghouse. WWC Intervention Report: Cognitive Tutor Algebra I. Technical report, U.S. Department of Education, Institute of Education Sciences, 2007