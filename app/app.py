"""Przeglądarka anomalii luster: kadry + plik CSV w formacie anomalie_test.csv (scripts/08_train_test.py).

    streamlit run app/app.py

Na kadrze zaznaczane są lustra z CSV:
  czerwony   - alarm (powyżej progu w k z n kolejnych kadrów)
  pomarańcz. - powyżej progu, bez alarmu
  szary      - powyżej progu, ale prześwietlone (odblask Słońca, wynik niewiarygodny)
"""
import ast
import glob
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from magic_mirrors import geometry

DEFAULT_IMAGES = "/home/pgliwny/Praca/cv_projects/input/webcam_img/test"
DEFAULT_CSV = "/home/pgliwny/Praca/cv_projects/output/wyniki/train_test/anomalie_test.csv"
CROP = (300, 45, 585, 358)          # x0, y0, x1, y1: czasza w kadrze 830x480 (jak geometry.draw_overlay)
COLORS = {                          # BGR
    "alarm": (0, 0, 255),
    "powyżej progu": (0, 165, 255),
    "prześwietlone": (170, 170, 170),
}
LIST_COLS = ["lustra_powyzej_progu", "wyniki", "alarmy", "przeswietlone_powyzej_progu"]

st.set_page_config(page_title="Anomalie luster", layout="wide")


# ------------------------------------------------------------------ dane
def parse_list(v):
    """'[1, 2]' -> [1, 2]; puste / NaN -> None (kadr pominięty)."""
    if isinstance(v, list):
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
        return None
    return ast.literal_eval(str(v))


@st.cache_data
def load_csv(src):
    df = pd.read_csv(src)
    if "plik" not in df.columns:
        raise ValueError("CSV musi mieć kolumnę 'plik'")
    for c in LIST_COLS:
        df[c] = df[c].map(parse_list) if c in df.columns else None
    if "pominiety" not in df.columns:
        df["pominiety"] = np.nan
    return df.sort_values("plik").reset_index(drop=True)


@st.cache_data
def index_images(folder):
    """nazwa pliku -> pełna ścieżka (rekurencyjnie, jpg/png)."""
    out = {}
    for ext in ("jpg", "jpeg", "png"):
        for p in glob.glob(os.path.join(folder, "**", f"*.{ext}"), recursive=True):
            out[os.path.basename(p)] = p
    return out


@st.cache_resource
def polys():
    return geometry.polygons(0.0)


def draw(img, marks, scale, crop, labels, thickness):
    """marks: {idx: kategoria}. Rysuje na powiększonym kadrze; zwraca RGB."""
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    P = polys()
    if labels == "wszystkie":
        for i, q in enumerate(P):
            cv2.polylines(big, [np.round(q * scale * 16).astype(np.int32)], True, (90, 90, 90), 1,
                          cv2.LINE_AA, shift=4)
    # kolejność: najpierw słabsze kategorie, alarm na wierzchu
    for kind in ("prześwietlone", "powyżej progu", "alarm"):
        for i, k in marks.items():
            if k != kind:
                continue
            cv2.polylines(big, [np.round(P[i] * scale * 16).astype(np.int32)], True, COLORS[k],
                          thickness, cv2.LINE_AA, shift=4)
    show = range(len(P)) if labels == "wszystkie" else marks if labels == "zaznaczone" else []
    for i in show:
        cx, cy = P[i].mean(0) * scale
        org = (int(cx) - 4 * len(str(i)), int(cy) + 4)
        cv2.putText(big, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(big, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    if crop:
        x0, y0, x1, y1 = CROP
        big = big[y0 * scale:y1 * scale, x0 * scale:x1 * scale]
    return cv2.cvtColor(big, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ panel boczny
with st.sidebar:
    st.header("Dane")
    img_dir = st.text_input("Katalog z kadrami", DEFAULT_IMAGES)
    up = st.file_uploader("Plik CSV (jak anomalie_test.csv)", type="csv")
    csv_path = st.text_input("…albo ścieżka do CSV", DEFAULT_CSV, disabled=up is not None)

    st.header("Filtr")
    only = st.radio("Pokaż kadry", ["wszystkie", "z lustrem powyżej progu", "z alarmem", "pominięte"])
    mirror = st.number_input("Tylko kadry z lustrem nr (-1 = dowolne)", -1, geometry.N_MIRRORS - 1, -1)

    st.header("Widok")
    show_kinds = st.multiselect("Zaznaczaj", list(COLORS), default=list(COLORS))
    crop = st.checkbox("Przytnij do czaszy", True)
    width = st.slider("Szerokość obrazu [px]", 300, 1600, 650, step=50)
    scale = st.slider("Rozdzielczość rysunku (ostrość linii i numerów)", 1, 6, 3)
    thickness = st.slider("Grubość linii", 1, 5, 2)
    labels = st.radio("Numery luster", ["zaznaczone", "wszystkie", "brak"], horizontal=True)

try:
    df = load_csv(up if up is not None else csv_path)
except Exception as e:                       # brak pliku, zły format
    st.error(f"Nie można wczytać CSV: {e}")
    st.stop()
images = index_images(img_dir) if os.path.isdir(img_dir) else {}
if not images:
    st.error(f"Brak obrazów w katalogu: {img_dir}")
    st.stop()


# ------------------------------------------------------------------ filtrowanie
def has(lst):
    return isinstance(lst, list) and len(lst) > 0


sel = df
if only == "z lustrem powyżej progu":
    sel = sel[sel["lustra_powyzej_progu"].map(has)]
elif only == "z alarmem":
    sel = sel[sel["alarmy"].map(has)]
elif only == "pominięte":
    sel = sel[sel["lustra_powyzej_progu"].isna()]
if mirror >= 0:
    sel = sel[sel.apply(lambda r: any(isinstance(r[c], list) and mirror in r[c] for c in LIST_COLS
                                      if c != "wyniki"), axis=1)]
missing = (~df["plik"].isin(images)).sum()
st.caption(f"CSV: {len(df)} plików, po filtrze: {len(sel)}"
           + (f" · {missing} plików z CSV nie ma w katalogu kadrów" if missing else ""))
if sel.empty:
    st.warning("Żaden kadr nie spełnia filtra.")
    st.stop()

# ------------------------------------------------------------------ nawigacja
files = sel["plik"].tolist()
if "pos" not in st.session_state or st.session_state.get("files") != files:
    st.session_state.files, st.session_state.pos = files, 0
c1, c2, c3 = st.columns([1, 6, 1])
if c1.button("◀ poprzedni", width="stretch"):
    st.session_state.pos = max(0, st.session_state.pos - 1)
if c3.button("następny ▶", width="stretch"):
    st.session_state.pos = min(len(files) - 1, st.session_state.pos + 1)
pos = c2.selectbox("Plik", range(len(files)), index=st.session_state.pos,
                   format_func=lambda i: f"{i + 1}/{len(files)}  {files[i]}", label_visibility="collapsed")
st.session_state.pos = pos
row = sel.iloc[pos]

# ------------------------------------------------------------------ kadr
marks = {}
if "prześwietlone" in show_kinds:
    marks.update({i: "prześwietlone" for i in row["przeswietlone_powyzej_progu"] or []})
if "powyżej progu" in show_kinds:
    marks.update({i: "powyżej progu" for i in row["lustra_powyzej_progu"] or []})
if "alarm" in show_kinds:
    marks.update({i: "alarm" for i in row["alarmy"] or []})

left, right = st.columns([3, 1])
path = images.get(row["plik"])
with left:
    if path is None:
        st.error(f"Nie ma pliku {row['plik']} w {img_dir}")
    else:
        img = cv2.imread(path)
        if img is None:
            st.error(f"Nie można odczytać {path}")
        else:
            if img.shape[:2] != (480, 830):
                st.warning(f"Kadr ma rozmiar {img.shape[1]}x{img.shape[0]}, geometria luster zakłada 830x480.")
            st.image(draw(img, marks, scale, crop, labels, thickness), caption=row["plik"],
                     width=width)
    st.markdown(" ".join(f"<span style='color:rgb{c[::-1]}'>■</span> {k}" for k, c in COLORS.items()),
                unsafe_allow_html=True)

with right:
    st.subheader(row["plik"])
    if row["lustra_powyzej_progu"] is None:
        st.info(f"Kadr pominięty: {row['pominiety'] if isinstance(row['pominiety'], str) else 'brak oceny'}")
    else:
        a, b = st.columns(2)
        a.metric("powyżej progu", len(row["lustra_powyzej_progu"]))
        b.metric("alarmy", len(row["alarmy"] or []))
        if "n_refs" in row:
            st.caption(f"referencji: {int(row['n_refs'])}")
        alarms = set(row["alarmy"] or [])
        scores = row["wyniki"] or [None] * len(row["lustra_powyzej_progu"])
        t = pd.DataFrame({"lustro": row["lustra_powyzej_progu"], "wynik": scores,
                          "alarm": [i in alarms for i in row["lustra_powyzej_progu"]]})
        if not t.empty:
            st.dataframe(t.sort_values("wynik", ascending=False), hide_index=True, width="stretch")
        if row["przeswietlone_powyzej_progu"]:
            st.caption(f"prześwietlone powyżej progu: {row['przeswietlone_powyzej_progu']}")
