"""Záznam jedného behu: verzia kódu, prostredie, konfigurácia, vstupné dáta a kontrolné súčty MD5
všetkých výsledkových súborov (.csv, .json). Dva záznamy z dvoch nezávislých behov porovná
18_porovnanie_behov.py.
Použitie: python 17_manifest_behu.py [názov_behu]   -> vysledky/manifest_<názov_behu>.json
"""
import sys, json, hashlib, platform, subprocess, datetime
from pathlib import Path
import numpy as np, pandas as pd, sklearn, xgboost, statsmodels, scipy, matplotlib
from common import OUTDIR, DATA, CFG

name = sys.argv[1] if len(sys.argv) > 1 else 'beh'
CODE = Path(__file__).resolve().parent
md5 = lambda f: hashlib.md5(Path(f).read_bytes()).hexdigest()


def git(*a):
    try:
        return subprocess.run(['git', *a], cwd=CODE, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


man = dict(
    beh=name, cas=datetime.datetime.now().isoformat(timespec='seconds'),
    kod=dict(git_commit=git('rev-parse', 'HEAD'), git_zmeny_necommitnute=bool(git('status', '--porcelain')),
             md5_skriptov={f.name: md5(f) for f in sorted(CODE.glob('*.py'))} | {'run_all.sh': md5(CODE / 'run_all.sh')}),
    prostredie=dict(python=platform.python_version(), platforma=platform.platform(), numpy=np.__version__,
                    pandas=pd.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__,
                    xgboost=xgboost.__version__, statsmodels=statsmodels.__version__,
                    matplotlib=matplotlib.__version__),
    konfiguracia=dict(md5_config=md5(CODE / 'config.json'), config=CFG),
    data=dict(md5_df_pkl=md5(DATA)),
    vysledky={f.name: md5(f) for f in sorted(OUTDIR.glob('*')) if f.suffix in ('.csv', '.json')
              and not f.name.startswith(('manifest_', 'porovnanie_behov'))},
)
json.dump(man, open(OUTDIR / f'manifest_{name}.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(f'manifest_{name}.json: {len(man["vysledky"])} súborov')
