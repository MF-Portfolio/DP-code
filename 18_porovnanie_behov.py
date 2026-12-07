"""Porovná dva záznamy behov (17_manifest_behu.py): kód, prostredie, konfiguráciu, dáta a MD5
všetkých výsledkových súborov. Výstup: porovnanie_behov.json a porovnanie_behov.csv.
Použitie: python 18_porovnanie_behov.py manifest_A.json manifest_B.json [výstupný_priečinok]
"""
import sys, json
from pathlib import Path
import pandas as pd

A, B = (json.load(open(f, encoding='utf-8')) for f in sys.argv[1:3])
out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(sys.argv[1]).parent
files = sorted(set(A['vysledky']) | set(B['vysledky']))
rows = [dict(subor=f, md5_A=A['vysledky'].get(f), md5_B=B['vysledky'].get(f),
             zhoda=A['vysledky'].get(f) is not None and A['vysledky'].get(f) == B['vysledky'].get(f)) for f in files]
T = pd.DataFrame(rows)
res = dict(
    beh_A=dict(beh=A['beh'], cas=A['cas']), beh_B=dict(beh=B['beh'], cas=B['cas']),
    rovnaky_kod=A['kod']['md5_skriptov'] == B['kod']['md5_skriptov'],
    git_commit_A=A['kod']['git_commit'], git_commit_B=B['kod']['git_commit'],
    rovnake_prostredie=A['prostredie'] == B['prostredie'], prostredie_A=A['prostredie'], prostredie_B=B['prostredie'],
    rovnaka_konfiguracia=A['konfiguracia']['md5_config'] == B['konfiguracia']['md5_config'],
    rovnake_data=A['data'] == B['data'],
    pocet_suborov=len(files), pocet_zhodnych=int(T.zhoda.sum()),
    nezhodne=T.loc[~T.zhoda, 'subor'].tolist(),
    kluc_predikcie={f: bool(T.set_index('subor').zhoda.get(f, False)) for f in files if 'predictions' in f or 'oof' in f},
)
res['vsetky_vysledky_identicke'] = res['pocet_zhodnych'] == res['pocet_suborov']
json.dump(res, open(out / 'porovnanie_behov.json', 'w'), indent=1, ensure_ascii=False)
T.to_csv(out / 'porovnanie_behov.csv', index=False)
print(json.dumps({k: v for k, v in res.items() if not k.startswith('prostredie_')}, indent=1, ensure_ascii=False))
