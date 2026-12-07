"""VO4/H4 – druhá časť: skupinová rekalibrácia (samostatná a regularizovaná) a test H4.
Model: logit p* = a + b·logit(p̂) + u_pohlavie + u_vek(4 kategórie) + u_DM.
  samostatná:      u bez penalizácie (λ = 1e-6, len kvôli identifikovateľnosti),
  regularizovaná:  penalizácia λ·Σu² (a, b sa nepenalizujú); λ vybraná 5-násobnou CV na aktualizačnej vlne (log-loss).
Porovnávacia globálna metóda: intercept + sklon. Test H4: Δ = R(regularizovaná) − R(globálna), R = max − min šiestich
skupinových CITL na testovacej vlne; párový bootstrap (prevzorkovanie aktualizačnej aj testovacej vlny, λ pevná z pôvodných dát).
Výsledky na aktualizačnej vlne (zdanlivé, in-sample) sa ukladajú len pre kontext: zlepšenie na aktualizačnej
a zhoršenie na nasledujúcej vlne samo osebe nedokazuje preučenie – príčinou môže byť aj časový posun.
95 % intervaly nie sú upravené na viacnásobné porovnávanie.
Použitie: python 05b_skupinova_rekalibracia_H4.py [exclude|nonevent|event]
"""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from common import CFG, load, SEED, OUT_, slope
from recal_utils import citl_fast, logit, attach_groups, COMPARISONS, boot_p, fit_recal, apply_recal

mode = sys.argv[1] if len(sys.argv) > 1 else 'exclude'
PFX = {'exclude': '', 'nonevent': 'sens_', 'event': 'sens2_', 'death': 'sens3_'}[mode]
B = CFG['bootstrap_B_rekalibracia']
LAMBDAS = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000]
df = load(mode)
P = attach_groups(pd.read_csv(OUT_ + PFX + 'predictions_waves2-4.csv'), df)
VEK = ['<50', '50–65', '66–80', '>80']


def design(q):
    """Indikátory skupín (všetky úrovne, identifikovateľnosť zabezpečí penalizácia)."""
    cols = [(q.pohl == 'muži'), (q.pohl == 'ženy')] + [(q.vek_kat == v) for v in VEK] + [(q.dm == 'áno'), (q.dm == 'nie')]
    return np.column_stack(cols).astype(float)


def fit_group(y, p, Z, lam):
    lp = logit(p); k = Z.shape[1]
    def f(th):
        a, b, u = th[0], th[1], th[2:]
        eta = a + b * lp + Z @ u; mu = expit(eta)
        ll = np.sum(y * eta - np.logaddexp(0, eta))
        g = Z.T @ (y - mu); ga = (y - mu).sum(); gb = ((y - mu) * lp).sum()
        return -ll + lam * u @ u, -np.r_[ga, gb, g - 2 * lam * u]
    th0 = np.r_[0.0, 1.0, np.zeros(k)]
    return minimize(f, th0, jac=True, method='L-BFGS-B').x


def apply_group(p, Z, th):
    return expit(th[0] + th[1] * logit(p) + Z @ th[2:])


def choose_lambda(y, p, Z, seed):
    skf = StratifiedKFold(CFG['inner_folds'], shuffle=True, random_state=seed); res = {}
    for lam in LAMBDAS:
        ls = []
        for tr, te in skf.split(Z, y):
            th = fit_group(y[tr], p[tr], Z[tr], lam); ls.append(log_loss(y[te], apply_group(p[te], Z[te], th), labels=[0, 1]))
        res[lam] = np.mean(ls)
    return min(res, key=res.get), res


def evaluate(y, p, grp):
    out = dict(CITL=citl_fast(y, p), Brier=brier_score_loss(y, p), AUROC=roc_auc_score(y, p), sklon=slope(y, p))
    gc = []
    for comp, (col, a, b) in COMPARISONS.items():
        ca = citl_fast(y[grp[col] == a], p[grp[col] == a]); cb = citl_fast(y[grp[col] == b], p[grp[col] == b])
        out[f'CITL[{a}]'] = ca; out[f'CITL[{b}]'] = cb; gc += [ca, cb]
    out['rozpatie'] = np.nanmax(gc) - np.nanmin(gc); out['max_abs_skup'] = np.nanmax(np.abs(gc))
    return out


rows, diffs, lams, upd = [], [], [], []
TRANSITIONS = [tuple(t) for t in CFG['recalibration']['transitions']]
for m in ['XGB', 'LR']:
    for wu, wt in TRANSITIONS:
        U = P.query('model==@m and vlna==@wu'); T = P.query('model==@m and vlna==@wt')
        yu, pu, Zu = U.y.values, U.p.values, design(U); yt, pt, Zt = T.y.values, T.p.values, design(T)
        gt = {c: T[c].values for c in ['pohl', 'vek_kat', 'dm']}
        lam, cv = choose_lambda(yu, pu, Zu, SEED + wu)
        lams.append(dict(model=m, prechod=f'{wu}→{wt}', lambda_=lam, **{f'cv_{k}': v for k, v in cv.items()}))

        def predict_all(yu_, pu_, Zu_, pt_, Zt_):
            return {'none': pt_, 'globalna': apply_recal(pt_, fit_recal(yu_, pu_, 'intercept_slope')),
                    'skupinova': apply_group(pt_, Zt_, fit_group(yu_, pu_, Zu_, 1e-6)),
                    'regularizovana': apply_group(pt_, Zt_, fit_group(yu_, pu_, Zu_, lam))}
        point = {k: evaluate(yt, v, gt) for k, v in predict_all(yu, pu, Zu, pt, Zt).items()}
        gu = {c: U[c].values for c in ['pohl', 'vek_kat', 'dm']}
        for k, v in predict_all(yu, pu, Zu, pu, Zu).items():      # zdanlivý výsledok na aktualizačnej vlne
            upd.append(dict(model=m, prechod=f'{wu}→{wt}', metoda=k, vlna=wu, **evaluate(yu, v, gu)))
        rng = np.random.default_rng(SEED + 100 + 10 * wu + wt); reps = {k: [] for k in point}
        for _ in range(B):
            iu = rng.integers(0, len(yu), len(yu)); it = rng.integers(0, len(yt), len(yt))
            pr = predict_all(yu[iu], pu[iu], Zu[iu], pt[it], Zt[it]); gb = {c: v[it] for c, v in gt.items()}
            for k, v in pr.items():
                reps[k].append(evaluate(yt[it], v, gb))
        reps = {k: pd.DataFrame(v) for k, v in reps.items()}
        for k in point:
            r = dict(model=m, prechod=f'{wu}→{wt}', metoda=k, **point[k])
            for c in ['CITL', 'sklon', 'rozpatie', 'Brier', 'AUROC']:
                r[c + '_lo'] = np.nanquantile(reps[k][c], .025); r[c + '_hi'] = np.nanquantile(reps[k][c], .975)
            rows.append(r)
        for k1, k2 in [('regularizovana', 'globalna'), ('skupinova', 'globalna'), ('regularizovana', 'skupinova'),
                       ('regularizovana', 'none')]:
            for c in ['rozpatie', 'max_abs_skup', 'Brier', 'AUROC']:
                dr = reps[k1][c].values - reps[k2][c].values
                diffs.append(dict(model=m, prechod=f'{wu}→{wt}', porovnanie=f'{k1} − {k2}', metrika=c,
                                  rozdiel=point[k1][c] - point[k2][c], lo=np.nanquantile(dr, .025), hi=np.nanquantile(dr, .975),
                                  p=boot_p(dr)))
R = pd.DataFrame(rows); D = pd.DataFrame(diffs); L = pd.DataFrame(lams)
R.to_csv(OUT_ + PFX + 'H4_skupinove.csv', index=False); D.to_csv(OUT_ + PFX + 'H4_skupinove_rozdiely.csv', index=False)
L.to_csv(OUT_ + PFX + 'H4_lambda.csv', index=False)
pd.DataFrame(upd).to_csv(OUT_ + PFX + 'H4_skupinove_aktualizacna_vlna.csv', index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
print(L.round(4).to_string(index=False))
print(R[['model', 'prechod', 'metoda', 'CITL', 'rozpatie', 'rozpatie_lo', 'rozpatie_hi', 'Brier', 'AUROC'] +
        [c for c in R.columns if c.startswith('CITL[')]].round(3).to_string(index=False))
print(D.round(3).to_string(index=False))
