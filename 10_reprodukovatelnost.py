"""Kontroly výpočtu (nie porovnanie dvoch behov – to robí 17_manifest_behu.py a 18_porovnanie_behov.py):
  1. filter chýbajúcich hodnôt (DropSparse) aj imputácia sa učia iba na tréningovej časti každej vonkajšej
     časti krížovej validácie;
  2. inštrumentovaný samostatný test: RandomizedSearchCV s 2 kombináciami hyperparametrov a 5 vnútornými
     časťami -> filter sa učí 2 × 5 + 1 (záverečné učenie) = 11-krát a nikdy nevidí testovaciu časť
     (hlavný experiment používa n_iter z config.json; tu sú 2 kombinácie len kvôli rýchlosti testu);
  3. citl_fast: zhoda s GLM na náhodných aj nepriaznivých vzorkách (zlá kalibrácia, extrémne predikcie,
     malé vzorky) a NaN pre vzorky bez udalostí alebo bez negatívnych prípadov.
Výstupy: vysledky/filter_v_cv.csv, filter_hranicne_premenne.csv, kontrola_citl.csv, reprodukovatelnost.json
"""
import json, hashlib, platform, sys, numpy as np, pandas as pd
import sklearn, xgboost, statsmodels, scipy
from sklearn.model_selection import StratifiedKFold
from common import CFG, load, feature_list, lab_list, X_of, SEED, OUT_, DATA, citl, TRAIN_WAVE
from pipelines import make_lr, make_xgb
from recal_utils import citl_fast

df = load('exclude'); feats = feature_list(df); labs = lab_list(df)
w1 = df[df.vlna == TRAIN_WAVE]; X1, y1 = X_of(w1, feats), w1.y.values
outer = StratifiedKFold(CFG['outer_folds'], shuffle=True, random_state=SEED)
rows, checks = [], {}
for k, (tr, te) in enumerate(outer.split(X1, y1)):
    for name, maker in [('LR', make_lr), ('XGB', make_xgb)]:
        pipe, _ = maker(feats, labs)
        pipe.fit(X1.iloc[tr], y1[tr])
        keep_pipe = set(np.array(feats)[pipe.named_steps['drop'].keep_])
        na_tr = X1.iloc[tr].isna().mean(); na_te = X1.iloc[te].isna().mean(); na_all = X1.isna().mean()
        keep_tr = set(na_tr[(na_tr <= CFG['max_na']) & (X1.iloc[tr].std() > 0)].index)
        keep_all = set(na_all[(na_all <= CFG['max_na']) & (X1.std() > 0)].index)
        # kanárik: v testovacej časti úplne vymažeme jednu ponechanú premennú a zmeníme ostatné hodnoty
        Xc = X1.iloc[te].copy(); canary = sorted(keep_pipe)[0]; Xc[canary] = np.nan
        Xc = Xc * 3.0
        keep_after = set(np.array(feats)[pipe.named_steps['drop'].keep_])
        ok_shape = pipe[:-1].transform(Xc).shape[1] == pipe[:-1].transform(X1.iloc[te]).shape[1]
        rows.append(dict(cast=k + 1, model=name, n_trening=len(tr), n_test=len(te),
                         ponechane=len(keep_pipe), vyradene=', '.join(sorted(set(feats) - keep_pipe)),
                         zhoda_s_treningovou_castou=keep_pipe == keep_tr,
                         zhoda_s_celou_vlnou=keep_pipe == keep_all,
                         kanarik_bez_zmeny=(keep_after == keep_pipe) and ok_shape))
F = pd.DataFrame(rows)
# premenné s 25–75 % chýbajúcich hodnôt: podiel v tréningovej časti každej vonkajšej časti
border = []
for c in feats:
    vals = [X1.iloc[tr][c].isna().mean() for tr, _ in outer.split(X1, y1)]
    if 0.25 < np.mean(vals) < 0.75:
        border.append(dict(premenna=c, **{f'cast_{i + 1}': round(v * 100, 1) for i, v in enumerate(vals)},
                           filter='vyradená' if np.mean(vals) > .5 else 'ponechaná'))

# inštrumentácia: zaznamenáme, na ktorých pacientoch sa filter učí počas vnorenej validácie (1. vonkajšia časť)
from sklearn.model_selection import RandomizedSearchCV
from pipelines import DropSparse
FIT_LOG = []
class LoggedDrop(DropSparse):
    def fit(self, X, y=None):
        FIT_LOG.append(set(X.index)); return super().fit(X, y)
tr, te = next(outer.split(X1, y1))
pipe, grid = make_xgb(); pipe.steps[0] = ('drop', LoggedDrop(CFG['max_na']))
rs = RandomizedSearchCV(pipe, grid, n_iter=2, scoring='neg_log_loss',
                        cv=StratifiedKFold(CFG['inner_folds'], shuffle=True, random_state=SEED), random_state=SEED, n_jobs=1)
rs.fit(X1.iloc[tr], y1[tr])
test_idx = set(X1.index[te])
checks['instrumentacia_pocet_uceni_filtra'] = len(FIT_LOG)
checks['instrumentacia_velkosti_treningu'] = sorted({len(s) for s in FIT_LOG})
checks['instrumentacia_prienik_s_testom'] = int(max(len(s & test_idx) for s in FIT_LOG))
checks['instrumentacia_vysvetlenie'] = ('samostatný test: 2 kombinácie hyperparametrov × '
                                       f"{CFG['inner_folds']} vnútorných častí + 1 záverečné učenie")
# kontrola výpočtu CITL: citl_fast (chránený Newton) vs. GLM (statsmodels)
rng = np.random.default_rng(SEED); kc = []
def case(nazov, y, p):
    a, b = citl_fast(y, p), citl(y, p)
    kc.append(dict(pripad=nazov, n=len(y), udalosti=int(np.sum(y)), citl_fast=a, citl_glm=b,
                   abs_rozdiel=abs(a - b) if np.isfinite(a) and np.isfinite(b) else np.nan,
                   ok=bool((np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-6)))
case('kontrolný príklad: 100 pacientov, riziko 1 %, 20 udalostí (správne ≈ +3,209)',
     np.r_[np.ones(20), np.zeros(80)], np.full(100, .01))
case('opačný extrém: riziko 99 %, 20 udalostí zo 100', np.r_[np.ones(20), np.zeros(80)], np.full(100, .99))
p = rng.uniform(.02, .9, 2000); case('dobre kalibrovaná vzorka n = 2000', rng.binomial(1, p), p)
for k in range(200):
    n = int(rng.integers(10, 600)); p = np.clip(rng.beta(rng.uniform(.1, 3), rng.uniform(.1, 10), n), 1e-6, 1 - 1e-6)
    y = rng.binomial(1, rng.beta(1, 3, n)) if k % 2 else rng.binomial(1, p)
    case(f'náhodná vzorka {k + 1} ({"nekalibrovaná" if k % 2 else "kalibrovaná"})', y, p)
case('bez udalostí (NaN)', np.zeros(30), np.full(30, .2))
case('len udalosti (NaN)', np.ones(30), np.full(30, .2))
KC = pd.DataFrame(kc); KC.to_csv(OUT_ + 'kontrola_citl.csv', index=False)
assert KC.ok.all(), KC[~KC.ok]
checks['citl_kontrolny_priklad'] = float(KC.citl_fast.iloc[0])
checks['citl_max_abs_rozdiel_voci_glm'] = float(KC.abs_rozdiel.max())
checks['citl_pocet_kontrol'] = len(KC)
checks['vsetky_casti_filter_z_treningu'] = bool(F.zhoda_s_treningovou_castou.all())
checks['kanarik_ok'] = bool(F.kanarik_bez_zmeny.all())
checks['seed'] = SEED
checks['verzie'] = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                        scikit_learn=sklearn.__version__, xgboost=xgboost.__version__,
                        statsmodels=statsmodels.__version__, scipy=scipy.__version__)
F.to_csv(OUT_ + 'filter_v_cv.csv', index=False)
pd.DataFrame(border).to_csv(OUT_ + 'filter_hranicne_premenne.csv', index=False)
json.dump(checks, open(OUT_ + 'reprodukovatelnost.json', 'w'), indent=1, ensure_ascii=False, default=str)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
print(F.to_string(index=False)); print(pd.DataFrame(border).to_string(index=False))
print(json.dumps(checks, indent=1, ensure_ascii=False, default=str))
