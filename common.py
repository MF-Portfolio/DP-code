"""Spoločné definície: načítanie dát, cieľová premenná, prediktory, metriky."""
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, brier_score_loss

import os
from pathlib import Path
ROOT = Path(os.environ.get('DP_ROOT', Path(__file__).resolve().parent.parent))
OUTDIR = ROOT / 'vysledky'; OUTDIR.mkdir(exist_ok=True)
OUT_ = str(OUTDIR) + '/'
import json as _json
CFG = _json.load(open(Path(__file__).resolve().parent / 'config.json', encoding='utf-8'))
SEED = CFG['seed']
DATA = str(ROOT / CFG['data'])

LAB_EXCL = ()  # filtrovanie podľa chýbajúcich hodnôt sa robí vnútri pipeline
COMORB = ['Hypertenzia', 'Diabetes mellitus', 'Kardiovaskulárne ochorenia',
          'Chronické respiračné ochorenia', 'Pečeňové ochorenia',
          'Onkologické ochorenia', 'Imunosupresia']
SYMPT = ['kasel', 'hnacka', 'triaska_zimnica', 'zvracanie', 'nechutenstvo']


TRAIN_WAVE = CFG['train_wave']
TEST_WAVES = list(CFG['test_waves'])
_T = CFG['target']
EVENT, NONEVENT, TRANSFERRED = set(_T['event']), set(_T['nonevent']), _T['transferred']
SEX = {'Muž': 1, 'Žena': 0}


def check_data(df):
    """Explicitné kontroly povolených hodnôt – neznáma hodnota zastaví výpočet namiesto tichého zaradenia."""
    st = df['Stav prepustenia']
    allowed = EVENT | NONEVENT | {TRANSFERRED}
    bad = st[~st.isin(allowed) | st.isna()]
    assert bad.empty, f'Neznámy alebo chýbajúci stav prepustenia: {bad.value_counts(dropna=False).to_dict()}'
    sx = df['Pohlavie']
    bad = sx[~sx.isin(SEX.keys()) | sx.isna()]
    assert bad.empty, f'Neznáma alebo chýbajúca hodnota pohlavia: {bad.value_counts(dropna=False).to_dict()}'
    assert df['Vek'].notna().all() and (df['Vek'] >= 0).all(), 'Chýbajúci alebo záporný vek'
    w = set(df['vlna'].dropna().unique())
    assert df['vlna'].notna().all() and w <= {TRAIN_WAVE, *TEST_WAVES}, f'Neočakávané vlny: {sorted(w)}'
    dm = df['Diabetes mellitus']
    assert dm.notna().all() and set(dm.astype(int).unique()) <= {0, 1}, 'Diabetes mellitus musí byť 0/1'


def load(transferred='exclude'):
    """transferred: 'exclude' (hlavná analýza), 'nonevent' alebo 'event' (citlivostné analýzy A, B),
    'death' (citlivostná analýza C: udalosť = iba úmrtie)."""
    df = pd.read_pickle(DATA).copy()
    check_data(df)
    st = df['Stav prepustenia']
    df['y'] = st.isin(EVENT).astype(int)            # NONEVENT -> 0; iné hodnoty zastaví check_data
    if transferred == 'event':          # citlivostná analýza B: preložený = udalosť
        df.loc[st == TRANSFERRED, 'y'] = 1
    if transferred == 'death':          # citlivostná analýza C: udalosť = iba úmrtie; preložení a ARO/OAIM vylúčení
        df = df[~st.isin([TRANSFERRED, 'ARO/OAIM'])].copy()
        df['y'] = (df['Stav prepustenia'] == 'exitus letalis').astype(int)
    if transferred == 'exclude':
        df = df[st != TRANSFERRED].copy()
    df['muz'] = df['Pohlavie'].map(SEX).astype(int)
    df['vek_kat'] = pd.cut(df['Vek'], [-1, 49, 65, 80, 200],
                           labels=['<50', '50–65', '66–80', '>80'])
    return df.reset_index(drop=True)


def lab_list(df):
    """Laboratórne parametre (prvá zaznamenaná hodnota) – len tie sa v logistickej regresii logaritmujú."""
    return [c for c in df.columns if c.endswith('_prva_hodnota')]


def feature_list(df):
    labs = lab_list(df)
    vit = ['sat_bez_o2_prva', 'sat_s_o2_prva', 'temp_first']
    return ['Vek', 'muz'] + COMORB + ['Vakcinácia'] + SYMPT + vit + labs


def X_of(df, feats):
    X = df[feats].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(int)
    return X.astype(float)


# ---------------- metriky ----------------
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def citl(y, p):
    """CITL = α v modeli logit P(Y=1) = α + logit(p̂) (ofset), odhad GLM. Bez udalostí alebo bez
    negatívnych prípadov nemá konečný odhad -> NaN."""
    y = np.asarray(y)
    if y.min() == y.max():
        return float('nan')
    lp = _logit(p)
    m = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    return float(m.params[0])


def slope(y, p):
    lp = _logit(p)
    m = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    return float(m.params[1])


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    return dict(AUROC=roc_auc_score(y, p), CITL=citl(y, p), sklon=slope(y, p),
                Brier=brier_score_loss(y, p), n=len(y), udalosti=int(y.sum()),
                pozorovane=y.mean(), predikovane=p.mean())


def wilson(k, n, alpha=0.05):
    """Wilsonov 95 % interval pre podiel k/n (aj pri k = 0 alebo k = n má nenulovú šírku)."""
    from statsmodels.stats.proportion import proportion_confint
    lo, hi = proportion_confint(np.asarray(k), np.asarray(n), alpha=alpha, method='wilson')
    return np.asarray(lo), np.asarray(hi)


def bootstrap(y, p, B=CFG['bootstrap_B'], seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p); n = len(y)
    out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        out.append(metrics(y[i], p[i]))
    return pd.DataFrame(out)
