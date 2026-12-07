"""Pomocné funkcie pre skupinové analýzy (H2, H3) a rekalibráciu (H4)."""
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from common import CFG
# vopred určené porovnania z config.json: názov -> (stĺpec, skupina A, skupina B); rozdiel = A − B
COMPARISONS = {k: tuple(v) for k, v in CFG['comparisons'].items()}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class CITLConvergenceError(RuntimeError):
    pass


def citl_fast(y, p, tol=1e-10, max_iter=200):
    """CITL = α v modeli logit P(Y=1) = α + logit(p̂) (ofset), maximálna vierohodnosť.
    Skóre g(α) = Σ (y − expit(α + logit p̂)) je v α prísne klesajúce, preto má rovnica g(α) = 0
    jediný koreň, ak vzorka obsahuje udalosti aj negatívne prípady. Výpočet: Newtonova metóda
    chránená intervalom [lo, hi], v ktorom g mení znamienko (krok mimo intervalu -> bisekcia).
    Konvergencia sa kontroluje; bez udalostí alebo bez negatívnych prípadov konečný odhad
    neexistuje a funkcia vráti NaN. Zhodu s GLM a správanie v nepriaznivých prípadoch overuje
    10_reprodukovatelnost.py."""
    y = np.asarray(y, float); lp = logit(p); n = len(y); s = y.sum()
    if n == 0 or s == 0 or s == n:
        return float('nan')
    g = lambda a: (y - expit(a + lp)).sum()
    # štart: rozdiel logitov pozorovaného a priemerného predikovaného podielu
    a = float(np.log(s / (n - s)) - logit(np.clip(np.mean(expit(lp)), 1e-12, 1 - 1e-12)))
    lo, hi = a - 1.0, a + 1.0
    while g(lo) <= 0:
        lo -= 2 * (hi - lo)
    while g(hi) >= 0:
        hi += 2 * (hi - lo)
    for _ in range(max_iter):
        mu = expit(a + lp); ga = (y - mu).sum(); h = (mu * (1 - mu)).sum()
        if ga > 0:
            lo = a
        else:
            hi = a
        new = a + ga / h if h > 0 else np.nan
        if not (lo < new < hi):
            new = 0.5 * (lo + hi)                      # bisekcia
        if abs(new - a) < tol or hi - lo < tol:
            a = new
            break
        a = new
    else:
        raise CITLConvergenceError('citl_fast nekonvergoval')
    if abs(g(a)) > 1e-6 * max(1.0, n):
        raise CITLConvergenceError(f'citl_fast: skóre v odhade {g(a):.3g}')
    return float(a)


def holm(p):
    """Holmova–Bonferroniho korekcia (upravené p-hodnoty)."""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def boot_p(r):
    """Dvojstranná bootstrapová p-hodnota pre H0: parameter = 0."""
    r = np.asarray(r, float); r = r[~np.isnan(r)]; B = len(r)
    lo = ((r <= 0).sum() + 1) / (B + 1); hi = ((r >= 0).sum() + 1) / (B + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def attach_groups(P, df):
    """Doplní skupinové atribúty k uloženým predikciám (poradie riadkov = poradie pacientov vo vlne)."""
    parts = []
    for (m, w), q in P.groupby(['model', 'vlna'], sort=False):
        d = df[df.vlna == w]
        assert len(d) == len(q) and (d.y.values == q.y.values).all() and (d.Vek.values == q.vek.values).all()
        q = q.copy()
        q['pohl'] = np.where(d.muz.values == 1, 'muži', 'ženy')
        q['vek_kat'] = d.vek_kat.astype(str).values
        q['dm'] = np.where(d['Diabetes mellitus'].astype(bool).values, 'áno', 'nie')
        parts.append(q)
    return pd.concat(parts, ignore_index=True)


# ---------------- rekalibrácia ----------------
def fit_recal(y, p, method):
    """Vráti (a, b): rekalibrované logit = a + b · logit(p̂)."""
    if method == 'none':
        return 0.0, 1.0
    if method == 'intercept':
        return citl_fast(y, p), 1.0
    if method == 'intercept_slope':
        lr = LogisticRegression(C=np.inf, solver='lbfgs', max_iter=1000)
        lr.fit(logit(p).reshape(-1, 1), y)
        return float(lr.intercept_[0]), float(lr.coef_[0, 0])
    raise ValueError(method)


def apply_recal(p, ab):
    a, b = ab
    return expit(a + b * logit(p))
