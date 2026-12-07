# DP-code – praktická časť diplomovej práce

**Martin Filip:** *Férovosť a prenositeľnosť modelov pre COVID-19*, diplomová práca, FEI TUKE, 2026
(vedúci práce prof. Ing. Ján Paralič, PhD.)

## O čom je kód

Kód zopakuje celú praktickú časť práce. Model predikuje **udalosť** = hospitalizácia pre COVID-19 skončená
úmrtím alebo prekladom na ARO/OAIM (z premennej *Stav prepustenia*), z prvých zaznamenaných hodnôt
65 kandidátskych vstupov (vek, pohlavie, komorbidity, očkovanie, príznaky, saturácia, teplota, 47 laboratórnych
parametrov). Hospitalizácie ukončené prekladom na iné pracovisko sa v hlavnej analýze vylučujú (výsledok
nie je známy) a ich vplyv overujú citlivostné analýzy.

* **Modely:** XGBoost (hlavný) a logistická regresia s elastic-net (referenčný), učené **iba na vlne 1**
  vnorenou krížovou validáciou 5 × 5; predspracovanie (filter chýbajúcich hodnôt, imputácia) je vnútri pipeline.
* **Test:** zafixované modely sa bez preučenia vyhodnotia na vlnách 2, 3 a 4 (CITL, kalibračný sklon,
  Brierovo skóre, AUROC, bootstrapové 95 % intervaly).
* **Hypotézy:** H1 – kalibrácia sa v čase zhoršuje; H2 – kalibrácia sa líši medzi skupinami (muži/ženy,
  vek > 80 / 66 – 80, diabetes áno/nie); H3 – rozdiely skupín sa v čase menia; H4 – rekalibrácia podľa
  predchádzajúcej vlny (globálna a skupinová s L2 regularizáciou) zlepší kalibráciu a zmenší rozdiely skupín.

## Štruktúra repozitára

```
DP-code/
├── README.md                   tento opis
├── ZMENY.md                    zoznam úprav po kontrole kódu (verzia a53b910 → aktuálna)
├── config.json                 všetky nastavenia experimentu (seed, vlny, validácia, bootstrap, skupiny, rekalibrácia)
├── requirements.txt            zafixované verzie knižníc (Python 3.13 sa inštaluje samostatne)
├── run_all.sh                  spustí celý postup v správnom poradí
│
├── common.py                   načítanie a kontrola dát, cieľová premenná, vstupy, metriky (CITL, sklon), bootstrap
├── pipelines.py                modely a predspracovanie (filter chýbajúcich hodnôt, log. transformácia laboratórnych hodnôt)
├── recal_utils.py              rýchly výpočet CITL, Holmova korekcia, skupinová rekalibrácia
│
├── 01 – 06, 05b                analýzy: počty, tréning na vlne 1, časová validácia (H1), skupiny (H2, H3),
│                               rekalibrácia (H4), porovnanie modelov
├── 07 – 11                     opisné analýzy: atribúty, výber kohorty, preložení pacienti, kontroly výpočtu, opisné tabuľky
├── 12 – 16                     obrázky praktickej časti (Obrázok 6 – 34)
├── 17, 18                      záznam behu a porovnanie dvoch behov (reprodukovateľnosť)
│
└── overenie/                   uložené doklady kontroly (bez údajov o pacientoch)
    ├── manifest_beh1.json      záznam 1. behu: commit, MD5 skriptov, prostredie, konfigurácia, MD5 dát a výsledkov
    ├── manifest_beh2.json      záznam 2. nezávislého behu
    ├── porovnanie_behov.json   porovnanie: rovnaký kód, prostredie, konfigurácia a dáta; 75/75 výsledkových súborov
    ├── porovnanie_behov.csv      zhodných vrátane predikcií (MD5 po súboroch)
    ├── kontrola_citl.csv       výpočet CITL oproti GLM na 205 vzorkách vrátane nepriaznivých
    ├── filter_v_cv.csv         filter chýbajúcich hodnôt naučený iba z tréningových častí
    └── reprodukovatelnost.json súhrn kontrol a verzie knižníc
```

Záznamy behov obsahujú commit lokálnej kópie, v ktorej behy prebehli; MD5 všetkých skriptov v zázname
sa zhoduje so skriptmi v tomto repozitári.

## Pred spustením: priečinky a dáta

Skripty očakávajú, že repozitár leží v projektovom priečinku vedľa priečinkov `data/` a `vysledky/`:

```
projekt/
├── code/        tento repozitár
├── data/        sem patrí vstupný súbor DF_clean 1.xlsx (nie je súčasťou repozitára)
└── vysledky/    sem skripty uložia tabuľky a obrázky (vytvorí sa automaticky)
```

```
mkdir projekt && cd projekt
git clone https://github.com/MF-Portfolio/DP-code code
mkdir data      # sem vložte DF_clean 1.xlsx
```

**Dáta nie sú súčasťou repozitára.** Ide o zdravotné údaje pacientov od poskytovateľa dát. Z rovnakého
dôvodu repozitár neobsahuje ani predikcie pre jednotlivých pacientov; tie sú uložené len v úložisku
povolenom poskytovateľom dát.

## Prostredie a spustenie

```
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
bash code/run_all.sh beh1          # z priečinka projekt/; názov behu je voliteľný
```

Python 3.13 (overené s 3.13.18) treba nainštalovať samostatne – `pip` verziu interpretera neinštaluje.
Celý beh trvá približne 1 – 1,5 hodiny (najdlhšie trvá štvornásobná vnorená krížová validácia).
Výsledky (tabuľky `.csv`/`.json`, obrázky `.png`, `Zoznam_atributov.xlsx`) sa uložia do `vysledky/`.

## Konfigurácia

Všetky nastavenia sú v `config.json` a skripty ich skutočne čítajú: seed (2026), definícia cieľovej
udalosti, tréningová a testovacie vlny, prah filtra chýbajúcich hodnôt (`max_na` = 0,5), počty častí
vonkajšej a vnútornej krížovej validácie, počet kombinácií hyperparametrov (40), metrika ladenia (log-loss),
počty bootstrapových replikácií (1 000; pri skupinách H2 a H3 20 000), porovnávané skupiny a prechody
rekalibrácie (2 → 3, 3 → 4).

Načítanie dát kontroluje povolené hodnoty (stav prepustenia, pohlavie, vlna, vek, diabetes). Neznáma alebo
chýbajúca hodnota výpočet zastaví – nezaradí sa potichu medzi pacientov bez udalosti.

Logistická regresia logaritmuje (sign(x)·log(1 + |x|)) iba laboratórne parametre; vek, saturácia, teplota
a binárne vstupy sa netransformujú. XGBoost vstupy netransformuje.

## Reprodukovateľnosť

Každý beh `run_all.sh` na konci zapíše `vysledky/manifest_<názov>.json`. Dva nezávislé behy porovná
`18_porovnanie_behov.py`:

```
bash code/run_all.sh beh1                                  # prvý beh
bash ../kopia/code/run_all.sh beh2                         # druhý beh v samostatnej kópii (rovnaký kód, dáta, prostredie)
python code/18_porovnanie_behov.py vysledky/manifest_beh1.json ../kopia/vysledky/manifest_beh2.json vysledky
```

Uložené porovnanie dvoch behov k práci je v priečinku `overenie/`. Skript `10_reprodukovatelnost.py`
druhý beh nerobí: kontroluje, že filter chýbajúcich hodnôt a imputácia sa učia iba z tréningovej časti,
a overuje výpočet CITL. Jeho inštrumentovaný test filtra je samostatný malý test (2 kombinácie
hyperparametrov × 5 vnútorných častí + 1 záverečné učenie = 11 učení filtra), nie hlavný experiment.

## Skripty

| Skript | Čo robí | Hlavné výstupy |
|---|---|---|
| `common.py`, `pipelines.py`, `recal_utils.py` | spoločné funkcie: načítanie dát, cieľová premenná, vstupy, modely, metriky, rekalibrácia | – |
| `01_pocty_skupin.py` | počty pacientov a udalostí podľa vĺn a skupín | `pocty_skupiny.csv` |
| `02_trening_vlna1.py` | vnorená 5 × 5 krížová validácia na vlne 1, finálne modely XGBoost a logistická regresia | `wave1_internal.json` |
| `03_casova_validacia_H1.py` | časová validácia na vlnách 2 – 4, test hypotézy H1 | `temporal_metrics.csv`, `H1.json` |
| `04_skupiny_H2_H3.py` | skupinové CITL, hypotézy H2 a H3, Holmova korekcia, prah z vlny 1 | `skupiny_metriky.csv`, `H2.csv`, `H3.csv`, `H3_zmeny_skupin.csv`, `prah_vlna1.json` |
| `05_rekalibracia_H4.py` | H4: globálna rekalibrácia (bez, intercept, intercept a sklon) pri prechodoch 2 → 3 a 3 → 4 | `H4_globalne.csv`, `H4_rozdiely.csv`, `H4_parametre.csv` |
| `05b_skupinova_rekalibracia_H4.py` | H4: skupinová rekalibrácia (samostatná a s L2 regularizáciou, λ z krížovej validácie na aktualizačnej vlne) | `H4_skupinove.csv`, `H4_skupinove_rozdiely.csv`, `H4_lambda.csv`, `H4_skupinove_aktualizacna_vlna.csv` |
| `06_porovnanie_modelov.py` | párové porovnanie XGBoost − logistická regresia (Brier, AUROC, CITL) | `porovnanie_modelov.csv` |
| `07_atributy.py` | zoznam všetkých 579 atribútov a 65 použitých vstupov | `Zoznam_atributov.xlsx`, `atributy_*.csv` |
| `08_vyber_kohorty.py` | vylúčení pacienti podľa vĺn, porovnanie zaradených a vylúčených (SMD), zloženie udalosti | `vylucenie_podla_vln.csv`, `zaradeni_vs_vylucni.csv`, `zlozenie_udalosti.csv` |
| `09_prelozeni.py` | opis preložených pacientov a ich predikované riziko | `prelozeni_opis.csv`, Obrázok 14 |
| `10_reprodukovatelnost.py` | kontrola, že filter chýbajúcich hodnôt sa učí vnútri validácie; kontrola výpočtu CITL | `filter_v_cv.csv`, `kontrola_citl.csv`, `reprodukovatelnost.json` |
| `11_opisne_tabulky.py` | opisné tabuľky podľa vĺn a skupín | `opisne_skupiny.csv`, `patiny_vlny.csv` |
| `12_obrazky_*.py` – `16_obrazok_*.py` | obrázky praktickej časti (pozri nižšie); kalibračné grafy majú Wilsonove 95 % intervaly | `*.png` |
| `17_manifest_behu.py` | záznam behu: kód, prostredie, konfigurácia, MD5 dát a výsledkov | `manifest_<beh>.json` |
| `18_porovnanie_behov.py` | porovnanie dvoch záznamov behov | `porovnanie_behov.json`, `porovnanie_behov.csv` |

Skripty 02 až 06 (vrátane 05b) sa spúšťajú s parametrom, ktorý určuje zaobchádzanie s preloženými pacientmi:

| Parameter | Analýza | Predpona výstupov |
|---|---|---|
| `exclude` | hlavná analýza – preložení vylúčení | bez predpony |
| `nonevent` | citlivostná analýza A – preložení ako pacienti bez udalosti | `sens_` |
| `event` | citlivostná analýza B – preložení ako pacienti s udalosťou | `sens2_` |
| `death` | citlivostná analýza C – udalosť = iba úmrtie, modely sa trénujú nanovo na úmrtiach (len 02 a 03) | `sens3_` |

## Obrázky v práci

| Obrázok v DP | Súbor vo `vysledky/` | Vytvára |
|---|---|---|
| Obrázok 6 | `postup_prehlad.png` | `13_*.py` |
| Obrázok 7 | `tok_pacientov.png` | `13_*.py` |
| Obrázok 8 | `posun_vlny.png` | `13_*.py` |
| Obrázok 9 | `vstupy_vlny.png` | `12_*.py` |
| Obrázok 10 | `zlozenie_udalosti.png` | `13_*.py` |
| Obrázok 11 | `chybajuce_hodnoty.png` | `16_*.py` |
| Obrázok 12 | `chybajuce_vlny.png` | `14_*.py` |
| Obrázok 13 | `vylucni_smd.png` | `14_*.py` |
| Obrázok 14 | `prelozeni_riziko.png` | `09_*.py` |
| Obrázok 15 | `udalosti_skupiny.png` | `13_*.py` |
| Obrázok 16 | `schema_validacie.png` | `13_*.py` |
| Obrázok 17 | `vlna1_kalibracia_roc.png` | `12_*.py` |
| Obrázok 18 | `dolezitost_premennych.png` | `12_*.py` |
| Obrázok 19 | `metriky_v_case.png` | `13_*.py` |
| Obrázok 20 | `kalibracne_grafy.png` | `13_*.py` |
| Obrázok 21 | `patiny_vlny.png` | `14_*.py` |
| Obrázok 22 | `roc_krivky.png` | `13_*.py` |
| Obrázok 23 | `rozdelenie_predikcii.png` | `12_*.py` |
| Obrázok 24 | `h1_rozdiel.png` | `13_*.py` |
| Obrázok 25 | `porovnanie_modelov.png` | `15_*.py` |
| Obrázok 26 | `skupinove_citl.png` | `14_*.py` |
| Obrázok 27 | `h2_rozdiely.png` | `13_*.py` |
| Obrázok 28 | `skupinova_kalibracia.png` | `12_*.py` |
| Obrázok 29 | `chybovost_skupiny.png` | `14_*.py` |
| Obrázok 30 | `h3_rozdiel_zmien.png` | `14_*.py` |
| Obrázok 31 | `h4_rekalibracia.png` | `13_*.py` |
| Obrázok 32 | `rekalibracne_krivky.png` | `12_*.py` |
| Obrázok 33 | `h4_skupiny_posun.png` | `15_*.py` |
| Obrázok 34 | `h4_skupinova.png` | `15_*.py` |

Obrázky 1 – 5 sú v kapitole Analýza súčasného stavu a sú spracované podľa literatúry, nie z dát.

## Intervaly spoľahlivosti

Bootstrapové 95 % intervaly (percentilové) v tabuľkách a obrázkoch nie sú upravené na viacnásobné
porovnávanie. Na viacnásobné porovnávanie (Holmova korekcia) sú upravené iba p-hodnoty v stĺpci `p_holm`
(rodiny testov H2 a H3 sú opísané v `config.json`). Kalibračné grafy zobrazujú pre pozorovaný podiel
udalostí v desatinách pacientov Wilsonove 95 % intervaly.

