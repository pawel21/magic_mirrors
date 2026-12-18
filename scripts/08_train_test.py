"""Uczenie na kadrach normalnych (train) i szukanie anomalii luster na kadrach testowych (test).

    python scripts/08_train_test.py --train <katalog> --test <katalog> --out <katalog wyników>
                                    [--config config_train_test.yaml] [--variant max] [--skip-extract]

    Pełny opis argumentów: python scripts/08_train_test.py --help

Kroki:
 1. QC: każdy kadr (train i test) dostaje miary jakości; złe kadry (noc, mgła, przesunięcie
    kamery, brak siatki) odpadają. Zapamiętywane jest, z którego katalogu kadr pochodzi.
 2. Cechy: dla każdego z 249 luster liczone są cechy z config.yaml -> X [N, 249, F].
 3. Baseline zamrożony na train: referencjami mogą być wyłącznie kadry z train
    (baseline.ref_until = ostatni dzień train), dobrane po położeniu Słońca i klasie nieba.
    Reszta = odchylenie lustra od jego zachowania w referencjach (baseline.residuals).
 4. Podział train (split.cal_fraction): starsza część = fit (kowariancja dla mahalanobis), nowsza = kalibracja.
    Próg = percentyl wyniku na kalibracji (scoring.threshold_percentile). Kalibracja to
    też kadry normalne, więc próg mówi "takiego wyniku normalne lustro prawie nie osiąga".
 5. Test: wynik każdego lustra porównany z progiem. Wypisywane są lustra powyżej progu
    (bez prześwietlonych: sat_frac > scoring.sat_frac_veto, te idą do osobnej kolumny)
    oraz alarmy (powyżej progu w k z n kolejnych kadrów, scoring.persistence_*).
Wynik: anomalie_test.csv (jeden wiersz na plik testowy) i scores_test.parquet (kadr x lustro).
"""
import argparse
import os
import sys
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from magic_mirrors import load_config, frames, qc, geometry, features, baseline, scoring, store

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--train", required=True, metavar="KATALOG",
                    help="katalog z kadrami normalnymi (wzorzec), przeszukiwany rekurencyjnie (*.jpg)")
parser.add_argument("--test", required=True, metavar="KATALOG",
                    help="katalog z kadrami do sprawdzenia; daty muszą być późniejsze niż w train")
parser.add_argument("--out", required=True, metavar="KATALOG",
                    help="katalog wyników (tworzony, jeśli nie istnieje): anomalie_test.csv, scores_test.parquet, "
                         "config_used.yaml, qc.sqlite, X.npz")
parser.add_argument("--config", default="config_train_test.yaml", metavar="PLIK",
                    help="plik konfiguracyjny YAML (domyślnie: %(default)s)")
parser.add_argument("--variant", default="max", choices=list(scoring.VARIANTS),
                    help="sposób łączenia cech w jeden wynik lustra (domyślnie: %(default)s)")
parser.add_argument("--skip-extract", action="store_true",
                    help="pomiń QC i liczenie cech, użyj qc.sqlite i X.npz z katalogu --out "
                         "(gdy zmieniasz tylko baseline, split, scoring albo wariant)")
args = parser.parse_args()
train_dir, test_dir, out, cfg_path, variant = args.train, args.test, args.out, args.config, args.variant
if args.skip_extract and not all(os.path.exists(os.path.join(out, f)) for f in ("qc.sqlite", "X.npz")):
    sys.exit(f"--skip-extract: brak qc.sqlite lub X.npz w {out}; uruchom raz bez tej flagi.")
cfg = load_config(cfg_path)
store.prepare(out, cfg_path)

# ---------------------------------------------------------------- 1. QC
if not args.skip_extract:
    meta = pd.concat([frames.list_frames(train_dir, cfg).assign(source="train"),
                      frames.list_frames(test_dir, cfg).assign(source="test")])
    meta = meta.sort_values("time").reset_index(drop=True)
    print(f"[1] kadry: train {(meta['source'] == 'train').sum()}, test {(meta['source'] == 'test').sum()}")
    ref = cv2.cvtColor(cv2.imread(cfg["frame"]["reference_frame"]), cv2.COLOR_BGR2GRAY)
    rows, prev = [], None
    for path, alt in zip(meta["path"], meta["sun_alt"]):
        img = frames.load(path, cfg)
        rows.append(qc.qc_frame(img, alt, cfg, ref, prev))
        prev = img
    qdf = pd.concat([meta, pd.DataFrame(rows).drop(columns="sun_alt")], axis=1)
    store.save_qc(qdf, out)
    for src in ("train", "test"):
        d = qdf[qdf["source"] == src]
        print(f"    {src}: dobrych {(d['reject'] == '').sum()} z {len(d)}")
    bad = qdf.loc[qdf["reject"] != "", "reject"].str.split(",").explode()
    if len(bad):
        print("    powody odrzucenia:", bad.value_counts().to_dict())

    # ------------------------------------------------------------ 2. cechy
    good = qdf[qdf["reject"] == ""].reset_index(drop=True)
    names = cfg["features"]
    facets = geometry.Facets((cfg["frame"]["height"], cfg["frame"]["width"]), cfg["geometry"]["inset"])
    res = Parallel(n_jobs=-1)(delayed(lambda p: features.extract(frames.load(p, cfg), facets, names))(p)
                              for p in good["path"])
    X = np.stack([r[0] for r in res])
    sat = np.stack([r[1] for r in res])
    store.save_features(out, X, sat, good, names)
    print(f"[2] cechy X: {X.shape}  (kadry, lustra, cechy {names})")

X, sat, meta, names = store.load_features(out)
# źródło kadru (train/test) dociągamy z qc.sqlite po ścieżce
src_of = store.load_qc(out).set_index("path")["source"]
meta["source"] = meta["path"].map(src_of).values
is_train = (meta["source"] == "train").values
is_test = (meta["source"] == "test").values

# ---------------------------------------------------------------- 3. baseline z train
last_train_day = meta.loc[is_train, "time"].max().strftime("%Y-%m-%d")
cfg["baseline"]["ref_until"] = last_train_day
R, n_refs = baseline.residuals(X, meta, cfg, names)
# kadry test nie mogą być referencjami, nawet gdyby wpadły przed ref_until (pokrywające się daty)
assert not (is_test & (meta["time"].dt.strftime("%Y-%m-%d") <= last_train_day)).any(), \
    "Daty train i test się pokrywają; ref_until nie oddzieli zbiorów."
valid = np.isfinite(R).any(axis=(1, 2))
print(f"[3] referencje tylko z train (do {last_train_day}); kadry z resztą: "
      f"train {(valid & is_train).sum()}/{is_train.sum()}, test {(valid & is_test).sum()}/{is_test.sum()}")

# ---------------------------------------------------------------- 4. fit / kalibracja na train
idx = np.nonzero(valid & is_train)[0]
cal_fraction = (cfg.get("split") or {}).get("cal_fraction", 0.3)   # najnowsza część train -> kalibracja
n_cal = int(round(len(idx) * cal_fraction))
if len(idx) < 20 or n_cal == 0:
    sys.exit("Za mało kadrów train z referencjami - zwiększ train albo poluzuj baseline w configu.")
fit = np.zeros(len(X), bool); fit[idx[:-n_cal]] = True
cal = np.zeros(len(X), bool); cal[idx[-n_cal:]] = True
test = valid & is_test
S = scoring.per_mirror_scale(scoring.VARIANTS[variant](R, fit, names), cal)
thr = scoring.threshold(S, cal, cfg["scoring"]["threshold_percentile"])
print(f"[4] fit {fit.sum()} kadrów, kalibracja {cal.sum()} kadrów; wariant '{variant}', "
      f"próg (P{cfg['scoring']['threshold_percentile']}) = {thr:.2f}")

# ---------------------------------------------------------------- 5. test
# trwałość liczona tylko po kadrach testowych, żeby okno nie sięgało do train
ti = np.nonzero(test)[0]
saturated = sat[ti] > cfg["scoring"]["sat_frac_veto"]      # odblask Słońca: wynik niewiarygodny
above = (S[ti] > thr) & ~saturated
alarm = scoring.alarms(S[ti], thr, sat[ti], cfg, meta["time"].values[ti])
rows = []
for k, i in enumerate(ti):
    up = np.nonzero(above[k])[0]
    rows.append({"plik": os.path.basename(meta["path"][i]), "n_refs": int(n_refs[i]),
                 "n_powyzej_progu": len(up),
                 "lustra_powyzej_progu": up.tolist(),
                 "wyniki": [round(float(S[i, j]), 2) for j in up],
                 "alarmy": np.nonzero(alarm[k])[0].tolist(),
                 "przeswietlone_powyzej_progu": np.nonzero((S[i] > thr) & saturated[k])[0].tolist()})
# kadry test, które odpadły w QC albo nie miały referencji
qdf = store.load_qc(out)
skipped = qdf[(qdf["source"] == "test")].copy()
skipped["plik"] = skipped["path"].map(os.path.basename)
done = {r["plik"] for r in rows}
for _, r in skipped[~skipped["plik"].isin(done)].iterrows():
    rows.append({"plik": r["plik"], "n_refs": 0, "n_powyzej_progu": None, "lustra_powyzej_progu": None,
                 "wyniki": None, "alarmy": None,
                 "pominiety": r["reject"] or "brak referencji"})
res = pd.DataFrame(rows).sort_values("plik").reset_index(drop=True)
res.to_csv(os.path.join(out, "anomalie_test.csv"), index=False)

M = X.shape[1]
long = pd.DataFrame({"plik": np.repeat([os.path.basename(meta["path"][i]) for i in ti], M),
                     "idx": np.tile(np.arange(M), len(ti)), "score": S[ti].ravel(),
                     "powyzej_progu": above.ravel(), "alarm": alarm.ravel(), "sat_frac": sat[ti].ravel()})
long["thr"] = thr
long.to_parquet(os.path.join(out, "scores_test.parquet"), index=False)

print(f"[5] test: ocenionych {len(ti)}, pominiętych {res['n_powyzej_progu'].isna().sum()}, "
      f"z lustrem powyżej progu {(res['n_powyzej_progu'] > 0).sum()}, z alarmem {res['alarmy'].map(lambda a: bool(a)).sum()}")
print()
for r in res.itertuples():
    if r.lustra_powyzej_progu is None:
        print(f"{r.plik}: pominięty ({r.pominiety})")
    else:
        print(f"{r.plik}: {r.lustra_powyzej_progu}" + (f"  alarm: {r.alarmy}" if r.alarmy else ""))
print(f"\nWyniki: {out}/anomalie_test.csv, {out}/scores_test.parquet")
