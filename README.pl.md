# vhs-repair

Naprawia uszkodzone klatki w zgraniach kaset VHS — dropouty, białe i ciemne smugi, grube
wypalone pasy, smugi koloru, szum trackingu — a potem odszumia film i powiększa go do 1080p.

Zniszczony obraz jest **odzyskiwany z miejsc, w których przetrwał**: z sąsiednich klatek,
z innych momentów tego samego ujęcia i z innych zgrań tej samej kasety. To klasyczne
przetwarzanie obrazu (OpenCV + ffmpeg) na zwykłym komputerze. Nie ma tu sieci neuronowej
i niczego się nie generuje: każdy naprawiony piksel to prawdziwy piksel nagrania, przeniesiony
tam, gdzie powinien być.

English version: [README.md](README.md)

## Co robi

| Etap | Skrypt | Co się dzieje |
|---|---|---|
| analiza | `find_cuts.py`, `find_lost.py` | Cięcia między ujęciami; klatki zniszczone w całości. |
| 0 (opcjonalny) | `sync_sources.py`, `merge_sources.py` | Kilka zgrań tej samej kasety jest dopasowywanych klatka po klatce i łączonych: to, co zniszczone przy jednym odtworzeniu, bywa całe przy innym. |
| 1 | `run_repair.py` | W każdej klatce wyszukiwane są uszkodzenia i odbudowywane z sąsiednich klatek (±3) po kompensacji ruchu, w trzech przebiegach; obraz jest przenoszony przez długie serie uszkodzeń. |
| 1b | `run_plate.py` | „Wzorzec sceny”: dla mocno zniszczonych klatek z czystych klatek tego samego ujęcia (do 5 minut dalej) powstaje czysty obraz nieruchomej sceny i jest używany tam, gdzie sąsiednie klatki też były zniszczone. |
| 2 | `run_denoise.py` | Odszumianie w czasie z kompensacją ruchu (szum taśmy), z łagodnym filtrem przestrzennym tam, gdzie nic nie pasuje. |
| 3 | `finalize.py` | Obcięcie krawędzi, powiększenie (domyślnie 1440×1080), lekkie wyostrzenie, H.264, oryginalny dźwięk przycięty tak samo jak obraz. |

Każdy etap pracuje na fragmentach, zapisuje bezstratne pliki pośrednie (FFV1, YUV 4:4:4) i można
go przerwać i wznowić. Plik zgrania jest wyłącznie czytany. Przed startem `run_all.py` przepuszcza
przez format pośredni klatkę losowych wartości i zatrzymuje się, jeśli nie wróci ona bit w bit —
ffmpeg potrafi po cichu przeliczyć kolory, gdy dostanie złe parametry, a „bezstratny” łańcuch,
który na każdym etapie przesuwa barwy, łatwo zbudować przez przypadek.

## Czego nie robi

* Nie odzyska tego, czego nie ma w żadnej klatce ani w żadnym zgraniu. Jeśli fragment taśmy
  jest zniszczony we wszystkich klatkach dookoła i nic innego nie pokazuje tej części sceny,
  naprawa jest gładkim wypełnieniem i wygląda na rozmazaną. Jedynym prawdziwym lekarstwem jest
  drugie zgranie kasety.
* Wzorzec sceny wymaga (prawie) nieruchomej kamery. Ujęcia „z ręki” są naprawiane tylko
  z sąsiednich klatek.
* To, co się rusza, nigdy nie jest brane z innego momentu ujęcia — tylko nieruchoma scena.
* Nie usuwa przeplotu, nie stabilizuje i nie koryguje kolorów. Zgrania muszą mieć pełne klatki
  i stałą liczbę klatek na sekundę (zgranie z OBS z usuniętym przeplotem jest w porządku).
* Program powstał i był sprawdzany na zgraniach PAL (768×576, 25 kl./s). Inne rozmiary
  i częstotliwości są odczytywane z pliku, ale progi wykrywania dobrano na materiale PAL.

## Wymagania

* Python 3.10+ z `numpy` i `opencv-python-headless` (`pip install -r requirements.txt`)
* `ffmpeg` i `ffprobe` (wersja z `libx264`, `zscale` i `ffv1`)
* Dysk: bezstratne pliki pośrednie zajmują ok. 0,4 MB na klatkę na etap (ok. 80 GB dla filmu
  45-minutowego). RAM: ok. 1 GB na proces roboczy.

## Szybki start

```
python init_project.py --work D:\praca\kaseta1 --source D:\kasety\kaseta1.mp4 --keep 120-4500,5200-70000
python run_all.py --work D:\praca\kaseta1
```

`--keep` to zakresy klatek `[pierwsza, ostatnia+1)` zgrania, które mają trafić do filmu (bez
tego parametru zostaje wszystko). Tak wycina się pusty początek i koniec albo cokolwiek, co nie
należy do filmu; dźwięk jest przycinany tak samo.

`run_all.py` uruchamia wszystkie etapy po kolei (`--from` / `--to` wybierają część, `--workers N`
ustawia liczbę procesów). Postęp trafia do `pipeline_log.txt` i do osobnego logu każdego etapu
w folderze projektu. Po przerwaniu wystarczy uruchomić ponownie: gotowe fragmenty są pomijane.

Film jest zapisywany obok zgrania jako `<nazwa> - repaired.mp4`, chyba że podano `--output`.

Długa kaseta potrzebuje dużo dysku: ok. 2,3 GB na minutę filmu na bezstratne pliki pośrednie.
`--tidy` usuwa pliki etapu, gdy żaden późniejszy etap już ich nie czyta (mniej więcej połowa
szczytowego zajęcia); etapów nie da się wtedy uruchomić ponownie od środka.


## Zgrywanie

Etapy oczekują klatek progresywnych w stałym tempie, z których każda pokazuje nowy moment.
Dwie rzeczy psują to, zanim plik powstanie, i żaden późniejszy etap ich nie cofnie:

* **Powtórzone klatki.** Program do transmisji albo nagrywania ekranu rysuje obraz z urządzenia
  według własnego zegara; gdy zegary się schodzą, pokazuje jedną klatkę urządzenia dwa razy,
  a następną pomija. Na kasecie testowej jedno zgranie miało 8 sekund na każde 40, w których co
  druga klatka była powtórzeniem. `sync_sources.py` podaje liczbę powtórzonych klatek każdego
  zgrania — warto na nią spojrzeć.
* **Usuwanie przeplotu, którego nie ma.** Wiele grabberów USB samo usuwa przeplot; drugi filtr
  w programie nagrywającym tylko zmiękcza wtedy obraz.

`capture_dshow.py` (Windows) nagrywa wprost z urządzenia DirectShow przez ffmpeg: każda klatka
urządzenia raz, bezstratnie (FFV1, w formacie pikseli urządzenia), bez skalowania i bez konwersji
kolorów, dźwięk nieskompresowany:

```
python capture_dshow.py --list
python capture_dshow.py --video "USB Video" --audio "Microphone (USB Audio)" --out kaseta1.mkv --minutes 60
```

Najpierw zamknij każdy inny program, który używa urządzenia. Nagranie kończy się według zegara
po `--minutes` (albo gdy pojawi się plik `<out>.stop`). Sprawdzone na razie na jednym grabberze:
56-minutowa kaseta dała 84 082 klatki bez ani jednej przerwy w znacznikach czasu urządzenia.

Magnetowid rzadko gra dokładnie z nominalną prędkością (zmierzono 0,1% za szybko), więc zgranie,
które zachowuje każdą klatkę, ma odrobinę więcej klatek, niż dźwięk ma sekund. `capture_dshow.py`
zapisuje ten stosunek obok zgrania, a `init_project.py` go przejmuje; mając drugie zgranie
zrobione programem nagrywającym jako odniesienie, `audio_align.py --write` mierzy go co do
milisekundy i znajduje też przesunięcie dźwięku względem obrazu. Etapy końcowe przepróbkowują
wtedy dźwięk tak, by pasował — co przywraca też wysokość dźwięku, z jaką kaseta została nagrana.

Kaseta z kamery jest zwykle mono i po wpięciu w stereofoniczną kartę trafia tylko do jednego
kanału — film grałby z jednego głośnika. `init_project.py` to wykrywa i wpisuje do `project.json`
`"audio_channel": "left"` (albo `"right"`), co kładzie ten kanał na oba.

`resound.py` daje gotowemu filmowi nową ścieżkę dźwiękową po zmianie `audio_offset`,
`audio_stretch` albo `audio_channel` (zwykle chodzi o synchronizację ust przesuniętą o klatkę czy
dwie) — w niecałą minutę, bo obraz jest kopiowany, a nie kodowany od nowa.

`find_content.py` wypisuje fragmenty zgrania, w których w ogóle jest obraz (zgranie zaczyna się,
zanim taśma ruszy, i trwa po jej końcu), i potrafi zapisać je jako `keep`.

`check_capture.py` ogląda świeże zgranie, zanim pójdą na nie godziny obliczeń: powtórzone klatki,
przerwy w znacznikach czasu urządzenia, głośność dźwięku i w których kanałach on jest (nieme
zgranie wygląda dobrze, dopóki ktoś go nie odsłucha), gdzie jest obraz i jakie puste krawędzie
przyciąć.

## Kilka zgrań jednej kasety

Każde odtworzenie kasety uszkadza obraz w trochę innych miejscach — tracking, zabrudzenie
głowic i szum zmieniają się z przebiegu na przebieg; zostają tylko fizyczne uszkodzenia taśmy.
Zgraj kasetę (albo tylko jej najgorszy fragment) dwa–trzy razy z tymi samymi ustawieniami:

```
python init_project.py --work D:\praca\kaseta1 --source kaseta1.mp4 --extra kaseta1_b.mp4 kaseta1_c.mp4
python run_all.py --work D:\praca\kaseta1
```

Dodatkowe zgrania nie muszą zaczynać się w tym samym momencie, nie muszą obejmować całej kasety
i mogą mieć zgubione albo powtórzone klatki: `sync_sources.py` znajduje klatki pokazujące ten sam
moment i pomija klatki, które zgranie tylko powtarza; `merge_sources.py` dopasowuje klatki do
siebie (zgrania różnią się małym przesunięciem, drganiem linii i poziomami). Piksel głównego
zgrania jest potem podmieniany pikselem innego zgrania tylko wtedy, gdy dowód leży w czasie,
a nie w kształcie: poprzednia i następna klatka głównego zgrania (po kompensacji ruchu) zgadzają
się ze sobą, klatka główna odstaje od obu, a inne zgranie pasuje do obu jasnością i kolorem —
albo dwa dodatkowe zgrania zgadzają się przeciwko niej. Główne zgranie wyznacza numerację klatek
i dźwięk.

Klatka, dla której główne zgranie nie ma obrazu, jest zastępowana w całości klatką innego zgrania
z tego samego momentu: klatka powtórzona albo zgubiona, klatka zalana zakłóceniami, klatka
rozsypana po utracie śledzenia ścieżki. Najwięcej daje to na stykach nagrań na kasecie: tam
magnetowid gubi obraz na sekundę i przy każdym odtworzeniu gubi go trochę inaczej, więc jedno
zgranie często ma jeszcze klatki, które w innym są śmieciami. Takie klatki do niczego nie pasują
i nie da się ich dopasować, dlatego klatki innych zgrań są dla nich brane według przesunięcia
z sąsiedztwa przerwy. Klatkę rozpoznaje się po tym, że jest sama — nie kontynuuje obrazu sprzed
niej i żadne inne zgranie nie pokazuje tego samego (przy cięciu sceny zgrania potwierdzają się
nawzajem) — a klatka zastępcza musi kontynuować obraz wyraźnie lepiej niż ona. Na kasecie
testowej odzyskało to ok. 2 sekund, które najlepsze zgranie straciło na dwóch stykach.

Czego się spodziewać: łączenie opłaca się tam, gdzie główne zgranie jest uszkodzone, a inne nie.
W zgraniu, które już jest czyste, zmienia bardzo mało (na kasecie testowej ok. 0,01% obrazu,
z czego mniej więcej 7 na 10 pikseli mierzalnie się poprawiło, a 1 na 10 pogorszył) — na główne
wybierz najlepsze zgranie; pozostałe to ubezpieczenie, a nie druga warstwa farby.

Jeśli dodajesz zgranie po tym, jak film został już przetworzony, dopisz je do `extra_sources`
w `project.json` i uruchom:

```
python run_all.py --work D:\praca\kaseta1 --to merge
python invalidate.py
python run_all.py --work D:\praca\kaseta1
```

(`invalidate.py` wymaga zmiennej `VHS_WORK` ustawionej na folder projektu albo uruchomienia
z tego folderu.) Usuwa tylko te wyniki pośrednie, które zależą od klatek objętych nowym
zgraniem, więc ponownie liczy się tylko ta część filmu.

## Przekazanie filmu do innego programu

`finalize.py` robi gotowy film H.264. Jeśli dalej ma pracować inny program (VapourBox, Hybrid,
montaż) — czyszczenie chromy, usuwanie halo, inne skalowanie, naprawa dźwięku — daj mu naprawiony
obraz zamiast gotowego filmu, żeby nic nie było odszumiane, ostrzone i kompresowane dwa razy:

```
python export_master.py --stage denoised      (albo --stage plated: naprawione, bez odszumiania)
```

Fragmenty są łączone bez ponownego kodowania w jeden bezstratny plik (FFV1, YUV 4:4:4, rozmiar,
liczba klatek i znaczniki kolorów jak w zgraniu; dźwięk jako FLAC). W drugim programie zostaw
usuwanie przeplotu wyłączone dla zgrania progresywnego, nie odszumiaj drugi raz po
`--stage denoised` i sprawdź w podglądzie, czy nie przelicza kolorów pliku już oznaczonego BT.709.

## Sprawdzanie wyniku

| Skrypt | Do czego |
|---|---|
| `qc_scan.py --out denoised`, potem `qc_report.py denoised` | Ten sam detektor uszkodzeń na źródle i na wyniku, klatka po klatce: ile uszkodzeń zostało, jasność, zmiana z klatki na klatkę, klatki, które się pogorszyły. |
| `qc_zebra.py --out repaired` | Szuka drobnych kontrastowych wzorów, których nie ma w źródle (artefakty przetwarzania). |
| `qc_view.py 3905 7651` | Obrazki „przed/po” dla podanych klatek źródła, pobrane z gotowego filmu. |
| `qc_stages.py 3905 x,y,w,h` | Jeden szczegół przez wszystkie etapy. |
| `plate_stats.py plated` | Ile mocno zniszczonych klatek znalazło wzorzec sceny. |
| `test_merge_synth.py` | Autotest łączenia zgrań na sztucznych zgraniach ze znaną prawdą. |

## Jak to działa

**Wykrywanie uszkodzeń.** Kandydaci to cienkie i grube poziome jasne lub ciemne odcinki
(morfologiczny top-hat w pionie) oraz smugi koloru. Kandydat staje się uszkodzeniem dopiero
wtedy, gdy nie zgadzają się z nim sąsiednie klatki po kompensacji ruchu; prawdziwy szczegół
obrazu, który tylko wygląda jak smuga, jest przez sąsiadów potwierdzany i zostaje. Smugi widoczne
tylko w różnicy względem sąsiadów, pojedyncze plamki i wszystko wewnątrz mocno zniszczonych
stref ocenia to samo porównanie.

**Odbudowa.** Ruch jest szacowany gęstym przepływem optycznym na pomniejszonych, oczyszczonych
ze smug klatkach. Przebieg 1 kopiuje z surowych sąsiadów (bez ich własnych kandydatów),
przebieg 2 szacuje ruch ponownie na wyniku przebiegu 1, przebieg 3 korzysta z już gotowych
poprzednich klatek, dzięki czemu obraz można przenieść przez długą serię uszkodzeń. W ciężkich
strefach pole ruchu jest przedłużane z nienaruszonego otoczenia. To, co nadal nie ma źródła
w czasie, jest wypełniane z linii powyżej i poniżej.

**Bez wielokrotnego przepróbkowania.** Przenoszenie obrazu z klatki na klatkę oznacza
przepróbkowanie go za każdym razem z ułamkowym przesunięciem. Interpolacja bikubiczna lekko
wzmacnia drobne szczegóły; po stu krokach robi się z tego czarno-biała „zebra”. Dlatego każdy
gotowy piksel pamięta, skąd pierwotnie pochodzi (klatka, x, y), a przenoszona treść jest zawsze
próbkowana z tego źródła dokładnie raz.

**Wzorzec sceny.** Do klatki z dużymi zniszczonymi obszarami dopasowywane są czyste klatki
kluczowe ujęcia (cechy SIFT na jej nieuszkodzonej części, przekształcenie afiniczne, gęsta
korekta). Mediana z dopasowanych klatek kluczowych to dla każdego piksela „prawda” o nieruchomej
scenie. Oryginalna klatka jest z nią porównywana: piksele zgodne są prawdziwe i zostają; tam,
gdzie otoczenie dowodzi, że miejsce pokazuje nieruchomą scenę, piksele niezgodne są uszkodzeniem
i są brane ze wzorca. Klatki zbyt zniszczone, by je dopasować, przejmują dopasowanie klatki
dopasowanej chwilę wcześniej.

**Łączenie zgrań.** Patrz rozdział wyżej; szczegóły w `vhsmerge.py` i `vhssync.py`.

## Przykład

53-minutowa kaseta rodzinna (79 497 klatek zgrania, 67 846 zachowanych), 16-rdzeniowy procesor
laptopa, 14 procesów:

| Etap | Czas |
|---|---|
| 1 naprawa | 4 h 24 min |
| 1b wzorzec sceny | 1 h 49 min |
| 2 odszumianie | 1 h 21 min |
| 3 skalowanie + kodowanie | 35 min |

Pomiar `qc_scan.py` (ten sam detektor na zgraniu i na wyniku, każda klatka):

| | Zgranie | Wynik |
|---|---|---|
| Powierzchnia obrazu z silnymi smugami (średnio) | 2,42% | 0,04% |
| Klatki z ponad 1% silnych uszkodzeń | 43 716 | 4 |
| Klatki z ponad 3% silnych uszkodzeń | 18 104 | 0 |
| Wszyscy kandydaci na smugi, łącznie z prawdziwym detalem (średnio) | 10,4% | 1,9% |

70% klatek było ciężko uszkodzonych (zniszczona strefa co najmniej 6% obrazu); 42% z nich
znalazło wzorzec sceny — prawie każda klatka ujęć ze statyczną kamerą, prawie żadna z ujęć
„z ręki”. `qc_zebra.py` nie znajduje klatki z więcej niż 0,15% wymyślonego wzoru, nie powstał
żaden nowy przeskok między klatkami większy niż 3 poziomy, a obraz, którego naprawa nie
dotknęła, różni się od zgrania średnio o mniej niż 0,2 poziomu.

## Licencja

MIT — patrz [LICENSE](LICENSE).
