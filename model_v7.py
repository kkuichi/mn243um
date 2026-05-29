import warnings
warnings.filterwarnings("ignore")
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, fbeta_score, precision_score, recall_score,
    confusion_matrix,
)
from xgboost import XGBClassifier


# ══════════════════════════════════════════════════════════════════════════════
# NASTAVENIA
# ══════════════════════════════════════════════════════════════════════════════

BETA          = 3
RANDOM_STATE  = 42
EXPECTED_MEAS = 6
MIN_MEAS_FRAC = 0.80
MIN_MEAS      = max(1, int(EXPECTED_MEAS * MIN_MEAS_FRAC))
DROPOUT_THR   = 10.0
MIN_FAULT_HRS = 10

V_COLS = ["u1_norm", "u2_norm", "u3_norm"]
I_COLS = ["i1_norm", "i2_norm", "i3_norm"]

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
NEW_DATA_DIR = PROJECT_DIR / "new_data"

PORUCHY_XLSX_PATH = NEW_DATA_DIR / "Poruchy.xlsx"
PRIEBEHY_PARQUET_PATH = NEW_DATA_DIR / "priebehy.parquet"
DESCRIPTIVE_STATS_CSV_PATH = SCRIPT_DIR / "descriptive_stats_v7.csv"
HOURLY_FEATURES_CSV_PATH = SCRIPT_DIR / "hourly_features_v7.csv"
CORRELATION_HEATMAP_PNG_PATH = SCRIPT_DIR / "correlation_heatmap_v7.png"
METRICS_BINARY_CSV_PATH = SCRIPT_DIR / "metrics_binary_v7.csv"
METRICS_MULTILABEL_CSV_PATH = SCRIPT_DIR / "metrics_multilabel_v7.csv"
METRICS_PERCLASS_CSV_PATH = SCRIPT_DIR / "metrics_perclass_v7.csv"
FEATURE_IMPORTANCE_PNG_PATH = SCRIPT_DIR / "feature_importance_v7.png"
BINARY_RESULTS_PNG_PATH = SCRIPT_DIR / "binary_results_v7.png"
PERCLASS_RESULTS_PNG_PATH = SCRIPT_DIR / "perclass_results_v7.png"


def f32(x):
    return np.asarray(x, dtype="float32")


def kurt_series(x):
    return x.kurt()


# ══════════════════════════════════════════════════════════════════════════════
# POMOCNÉ FUNKCIE – METRIKY
# ══════════════════════════════════════════════════════════════════════════════

def find_best_threshold(y_true, proba, beta=BETA):
    """Threshold maximalizujúci F-beta score (krok 0.01)."""
    best_score, best_thr = -1.0, 0.5
    for thr in np.arange(0.01, 0.98, 0.01):
        score = fbeta_score(y_true, (proba >= thr).astype(int),
                            beta=beta, zero_division=0)
        if score > best_score:
            best_score, best_thr = score, float(thr)
    return best_thr, best_score


def binary_metrics(name, proba, y_true, beta=BETA, threshold=None):
    if threshold is None:
        thr, fb = find_best_threshold(y_true, proba, beta)
    else:
        thr = threshold
        fb = fbeta_score(y_true, (proba >= thr).astype(int), beta=beta, zero_division=0)
    pred = (proba >= thr).astype(int)
    return {
        "model":     name,
        f"F{beta}":  round(fb, 4),
        "F1":        round(f1_score(y_true, pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, pred, zero_division=0), 4),
        "Precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "Threshold": round(thr, 2),
        "_proba": proba, "_y": y_true,
    }


def print_binary_metrics(m, beta=BETA):
    print(f"\n{'─'*55}\n  {m['model']}\n{'─'*55}")
    for k in [f"F{beta}", "F1", "Recall", "Precision", "Threshold"]:
        print(f"  {k:<12}: {m[k]}")
    pred = (m["_proba"] >= m["Threshold"]).astype(int)
    print(f"  Konfúzna matica:\n{confusion_matrix(m['_y'], pred)}")


def get_multilabel_probas(model, X, n_labels):
    """Vráti list probability arrays (jeden per label)."""
    out = model.predict_proba(X)
    if isinstance(out, list):
        return [p[:, 1] for p in out][:n_labels]
    return [out[:, i] for i in range(min(n_labels, out.shape[1]))]


def multilabel_metrics(name, model, X, Y_true, label_cols, beta=BETA, thresholds=None):
    """Macro + micro F-beta metriky pre multi-label klasifikáciu."""
    probas = get_multilabel_probas(model, X, len(label_cols))
    Y_pred = np.zeros_like(Y_true, dtype=int)
    found_thresholds = []
    for i in range(len(label_cols)):
        if thresholds is not None:
            thr = thresholds[i]
        else:
            thr = 0.5
            if i < len(probas) and Y_true[:, i].sum() > 0:
                thr, _ = find_best_threshold(Y_true[:, i], probas[i], beta)
        found_thresholds.append(thr)
        if i < len(probas):
            Y_pred[:, i] = (probas[i] >= thr).astype(int)
    return {
        "model":           name,
        f"F{beta}_macro":  round(fbeta_score(Y_true, Y_pred, beta=beta, average="macro",  zero_division=0), 4),
        f"F{beta}_micro":  round(fbeta_score(Y_true, Y_pred, beta=beta, average="micro",  zero_division=0), 4),
        "F1_macro":        round(f1_score(Y_true, Y_pred, average="macro",  zero_division=0), 4),
        "F1_micro":        round(f1_score(Y_true, Y_pred, average="micro",  zero_division=0), 4),
        "Recall_macro":    round(recall_score(Y_true, Y_pred, average="macro",  zero_division=0), 4),
        "Precision_macro": round(precision_score(Y_true, Y_pred, average="macro", zero_division=0), 4),
        "_thresholds":     found_thresholds,
    }


def perclass_metrics(model, X, Y_true, label_cols, beta=BETA, thresholds=None):
    """Per-class F-beta, Recall, Precision pre každý typ poruchy."""
    probas = get_multilabel_probas(model, X, len(label_cols))
    rows = []
    for i, col in enumerate(label_cols):
        fault_type = col.replace("fault_type_", "").replace("_hour", "")
        if thresholds is not None:
            thr = thresholds[i]
        else:
            thr = 0.5
            if i < len(probas) and Y_true[:, i].sum() > 0:
                thr, _ = find_best_threshold(Y_true[:, i], probas[i], beta)
        y_pred_i = (probas[i] >= thr).astype(int) if i < len(probas) else np.zeros(len(Y_true), dtype=int)
        rows.append({
            "Typ":           fault_type,
            f"F{beta}":      round(fbeta_score(Y_true[:, i], y_pred_i, beta=beta, zero_division=0), 4),
            "F1":            round(f1_score(Y_true[:, i], y_pred_i, zero_division=0), 4),
            "Recall":        round(recall_score(Y_true[:, i], y_pred_i, zero_division=0), 4),
            "Precision":     round(precision_score(Y_true[:, i], y_pred_i, zero_division=0), 4),
            "Threshold":     round(thr, 2),
            "Hodín (test)":  int(Y_true[:, i].sum()),
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 1 – NAČÍTANIE A PRÍPRAVA PORUCHY.XLSX
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 1: Poruchy.xlsx – labely porúch")
print("═" * 65)

poruchy_raw = pd.read_excel(PORUCHY_XLSX_PATH)
print(f"  Shape: {poruchy_raw.shape}")
print(f"  Stĺpce: {poruchy_raw.columns.tolist()}")


col_map = {}
for c in poruchy_raw.columns:
    cl = c.lower().strip()
    if "eic" in cl:                                   col_map[c] = "eic"
    elif ("vznik" in cl or "začiat" in cl) and "ukončen" not in cl:
                                                       col_map[c] = "fault_start"
    elif "ukončen" in cl or "koniec" in cl:            col_map[c] = "fault_end"
    elif "typ" in cl:                                  col_map[c] = "fault_type"
poruchy = poruchy_raw.rename(columns=col_map).copy()
print(f"  Mapovanie: {col_map}")


for dc in ["fault_start", "fault_end"]:
    if dc not in poruchy.columns:
        continue
    poruchy[dc] = pd.to_datetime(poruchy[dc], errors="coerce")
    if poruchy[dc].dt.tz is None:
        try:
            poruchy[dc] = (poruchy[dc]
                           .dt.tz_localize("Europe/Bratislava",
                                           ambiguous="infer",
                                           nonexistent="shift_forward")
                           .dt.tz_convert("UTC"))
        except Exception:
            poruchy[dc] = poruchy[dc].dt.tz_localize("UTC")

print(f"\n  Null hodnoty:\n{poruchy[['eic','fault_start','fault_end']].isnull().sum().to_string()}")


_MIN_N = 5
_raw_c = poruchy_raw.rename(columns=col_map).dropna(subset=["fault_start", "fault_end"]).copy()
_raw_c["_dur"] = (pd.to_datetime(_raw_c["fault_end"]) -
                  pd.to_datetime(_raw_c["fault_start"])).dt.days
_raw_c = _raw_c[_raw_c["_dur"] > 0]
_overall_med = float(_raw_c["_dur"].median())
_type_stats  = _raw_c.groupby("fault_type")["_dur"].agg(["count", "median"])
_type_win    = {int(t): pd.Timedelta(days=int(r["median"]))
                for t, r in _type_stats.iterrows() if r["count"] >= _MIN_N}
_fallback    = pd.Timedelta(days=int(_overall_med))

print(f"\n  Per-typ DEFAULT_WIN (n ≥ {_MIN_N}) – APROXIMÁCIA:")
for t, w in sorted(_type_win.items()):
    print(f"    Typ {t:2d}: {w.days} dní  (n={int(_type_stats.loc[t, 'count'])})")
print(f"  Fallback (n < {_MIN_N}): {_fallback.days} dní")

poruchy_valid = poruchy.dropna(subset=["eic"]).copy()

def _get_win(ft):
    return _type_win.get(int(ft), _fallback)

for idx in poruchy_valid.index[poruchy_valid["fault_start"].isna()]:
    w = _get_win(poruchy_valid.at[idx, "fault_type"])
    if pd.notna(poruchy_valid.at[idx, "fault_end"]):
        poruchy_valid.at[idx, "fault_start"] = poruchy_valid.at[idx, "fault_end"] - w

for idx in poruchy_valid.index[poruchy_valid["fault_end"].isna()]:
    w = _get_win(poruchy_valid.at[idx, "fault_type"])
    if pd.notna(poruchy_valid.at[idx, "fault_start"]):
        poruchy_valid.at[idx, "fault_end"] = poruchy_valid.at[idx, "fault_start"] + w

poruchy_valid = poruchy_valid.dropna(subset=["fault_start", "fault_end"])

n_before = len(poruchy_valid)
poruchy_valid = poruchy_valid[poruchy_valid["fault_end"] > poruchy_valid["fault_start"]]
if n_before - len(poruchy_valid):
    print(f"  Zahodené invertované záznamy: {n_before - len(poruchy_valid)}")

print(f"  Platné záznamy pre labeling: {len(poruchy_valid)} / {len(poruchy)}")

FAULT_TYPES = sorted(poruchy_valid["fault_type"].dropna().unique())
FAULT_COLS  = [f"fault_type_{int(t)}" for t in FAULT_TYPES]
print(f"  Typy porúch v dátach: {[int(t) for t in FAULT_TYPES]}")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 2 – NAČÍTANIE PRIEBEHY.PARQUET
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 2: priebehy.parquet – 10-min merania")
print("═" * 65)

print("Načítavam...")
raw = pd.read_parquet(PRIEBEHY_PARQUET_PATH)
print(f"  Pôvodný shape: {raw.shape}")


if "elektromer" in raw.columns:
    raw = raw.drop(columns=["elektromer"])
    print("  ✓ Zahodený stĺpec 'elektromer' (identifikátor zariadenia)")

if raw["t_utc"].dt.tz is None:
    raw["t_utc"] = raw["t_utc"].dt.tz_localize("UTC")

raw = raw.sort_values(["eic", "t_utc"]).reset_index(drop=True)
print(f"  Shape: {raw.shape}")
print(f"  EIC: {raw['eic'].nunique()} unikátnych odberných miest")
print(f"  Časové rozpätie: {raw['t_utc'].min().date()} – {raw['t_utc'].max().date()}")

sig_cols = [c for c in V_COLS + I_COLS if c in raw.columns]


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 3 – POPISNÉ ŠTATISTIKY SUROVÝCH SIGNÁLOV
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 3: Popisné štatistiky surových signálov (pred imputáciou)")
print("═" * 65)

desc = raw[sig_cols].describe().T.copy()
desc["missing"]  = raw[sig_cols].isna().sum()
desc["missing%"] = (raw[sig_cols].isna().mean() * 100).round(2)
desc["skew"]     = raw[sig_cols].skew().round(4)
desc["kurt"]     = raw[sig_cols].kurt().round(4)
print(desc[["count", "mean", "std", "min", "50%", "max",
            "skew", "kurt", "missing", "missing%"]].to_string())
desc.to_csv(DESCRIPTIVE_STATS_CSV_PATH)
print("→ Uložené: descriptive_stats_v7.csv")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 4 – IMPUTÁCIA NaN
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 4: Imputácia chýbajúcich hodnôt")
print("═" * 65)





print("  Per-EIC medián pre NaN...")
for c in sig_cols:
    per_eic_med = raw.groupby("eic")[c].transform("median")
    raw[c] = f32(raw[c].fillna(per_eic_med))

nan_after = raw[sig_cols].isna().sum().sum()
print(f"  NaN po imputácii: {nan_after}")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 5 – 10-MIN FEATURES: NEMA ASYMETRIA + VÝPADOK FÁZY
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 5: 10-min features (NEMA asymetria, výpadok fázy)")
print("═" * 65)

if len(V_COLS) == 3 and all(c in raw.columns for c in V_COLS):
    raw["v_mean"] = f32(raw[V_COLS].mean(axis=1))
    v_dev = raw[V_COLS].sub(raw["v_mean"], axis=0)
    raw["v_asym_nema"] = f32(v_dev.abs().max(axis=1) / (raw["v_mean"] + 1e-6))
    v_live = (raw[V_COLS] > DROPOUT_THR).any(axis=1)
    raw["v_any_dropout"] = f32(((raw[V_COLS] <= 0).any(axis=1)) & v_live)
    print(f"  v_asym_nema:   mean={raw['v_asym_nema'].mean():.4f}  "
          f"max={raw['v_asym_nema'].max():.4f}")
    print(f"  v_any_dropout: {int(raw['v_any_dropout'].sum()):,} meraní  "
          f"({raw['v_any_dropout'].mean():.2%})")

if len(I_COLS) == 3 and all(c in raw.columns for c in I_COLS):
    raw["i_mean"] = f32(raw[I_COLS].mean(axis=1))
    i_dev = raw[I_COLS].sub(raw["i_mean"], axis=0)
    i_safe = raw["i_mean"].replace(0, np.nan).fillna(1.0)
    raw["i_asym_nema"] = f32(i_dev.abs().max(axis=1) / (i_safe + 1e-6))
    i_live = (raw[I_COLS] > DROPOUT_THR).any(axis=1)
    raw["i_any_dropout"] = f32(((raw[I_COLS] <= 0).any(axis=1)) & i_live)
    print(f"  i_asym_nema:   mean={raw['i_asym_nema'].mean():.4f}  "
          f"max={raw['i_asym_nema'].max():.4f}")
    print(f"  i_any_dropout: {int(raw['i_any_dropout'].sum()):,} meraní  "
          f"({raw['i_any_dropout'].mean():.2%})")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 6 – LABELING NA 10-MIN ÚROVNI
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 6: Labeling – fault_any + per-typ (10-min úroveň)")
print("═" * 65)

all_label_cols = ["fault_any"] + FAULT_COLS
label_arrays   = {c: np.zeros(len(raw), dtype=np.int8) for c in all_label_cols}

t_ns  = raw["t_utc"].values.astype(np.int64)
eic_a = raw["eic"].values

for eic_val, grp in poruchy_valid.groupby("eic"):
    mask     = (eic_a == eic_val)
    if not mask.any():
        continue
    idx_mask = np.where(mask)[0]
    t_eic    = t_ns[idx_mask]
    for _, row in grp.iterrows():
        fs   = int(row["fault_start"].value)
        fe   = int(row["fault_end"].value)
        in_f = (t_eic >= fs) & (t_eic <= fe)
        label_arrays["fault_any"][idx_mask] = np.maximum(
            label_arrays["fault_any"][idx_mask], in_f.astype(np.int8))
        fc = f"fault_type_{int(row['fault_type'])}"
        if fc in label_arrays:
            label_arrays[fc][idx_mask] = np.maximum(
                label_arrays[fc][idx_mask], in_f.astype(np.int8))

for c, arr in label_arrays.items():
    raw[c] = arr
del t_ns, eic_a, label_arrays
gc.collect()

print(f"  fault_any (10-min): {raw['fault_any'].mean():.4f}  "
      f"({raw['fault_any'].sum():,} / {len(raw):,})")
for fc in FAULT_COLS:
    if raw[fc].sum() > 0:
        print(f"  {fc:<22}: {raw[fc].sum():,} meraní  ({raw[fc].mean():.4f})")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 7 – AGREGÁCIA NA HODINOVÉ ZÁZNAMY
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 7: Agregácia na hodinové záznamy (1 EIC × 1 hodina = 1 riadok)")
print("═" * 65)









print("  Konverzia timestampov do Europe/Bratislava...")
raw["date_hour"] = (raw["t_utc"]
                    .dt.tz_convert("Europe/Bratislava")
                    .dt.tz_localize(None)
                    .dt.floor("h"))


eic_cat   = raw["eic"].astype("category")
eic_codes = dict(zip(eic_cat.cat.categories, range(len(eic_cat.cat.categories))))
raw["eic_id"] = eic_cat.cat.codes.astype("int16")

print("  Agregácia signálov (mean / max / min / skew / kurt)...")
hourly_sig = (raw.groupby(["eic_id", "date_hour"])[sig_cols]
                 .agg(["mean", "max", "min", "skew", kurt_series])
                 .reset_index())
hourly_sig.columns = (["eic_id", "date_hour"] +
                      [f"{c}_{s}" for c in sig_cols
                       for s in ["mean", "max", "min", "skew", "kurt_series"]])
hourly_sig = hourly_sig.rename(columns=lambda c: c.replace("_kurt_series", "_kurt")
                               if isinstance(c, str) else c)


asym_drop_cols = [c for c in ["v_asym_nema", "i_asym_nema",
                               "v_any_dropout", "i_any_dropout"]
                  if c in raw.columns]
if asym_drop_cols:
    hourly_ad = (raw.groupby(["eic_id", "date_hour"])[asym_drop_cols]
                    .agg(["mean", "max"])
                    .reset_index())
    hourly_ad.columns = (["eic_id", "date_hour"] +
                         [f"{c}_{s}" for c in asym_drop_cols
                          for s in ["mean", "max"]])


hourly_cnt = (raw.groupby(["eic_id", "date_hour"])
                 .size()
                 .rename("meas_count")
                 .reset_index())



hourly_lbl = (raw.groupby(["eic_id", "date_hour"])[all_label_cols]
                 .max()
                 .reset_index()
                 .rename(columns={c: f"{c}_hour" for c in all_label_cols}))


hourly = hourly_sig.merge(hourly_cnt, on=["eic_id", "date_hour"])
if asym_drop_cols:
    hourly = hourly.merge(hourly_ad, on=["eic_id", "date_hour"])
hourly = hourly.merge(hourly_lbl, on=["eic_id", "date_hour"])


hourly["hour"]         = hourly["date_hour"].dt.hour.astype("int8")
hourly["weekday"]      = hourly["date_hour"].dt.weekday.astype("int8")
hourly["month"]        = hourly["date_hour"].dt.month.astype("int8")
hourly["is_weekend"]   = (hourly["weekday"] >= 5).astype("int8")
hourly["is_night"]     = ((hourly["hour"] <= 5) | (hourly["hour"] >= 22)).astype("int8")
hourly["is_work_hour"] = ((hourly["hour"] >= 8) & (hourly["hour"] <= 17)).astype("int8")
hourly["hour_sin"]     = np.sin(2 * np.pi * hourly["hour"] / 24).astype("float32")
hourly["hour_cos"]     = np.cos(2 * np.pi * hourly["hour"] / 24).astype("float32")

print(f"  Hodinové záznamy (pred filtrom): {len(hourly):,}")
print(f"  fault_any_hour rate: {hourly['fault_any_hour'].mean():.4f}  "
      f"({hourly['fault_any_hour'].sum():,} / {len(hourly):,})")


n_before = len(hourly)
hourly = hourly[hourly["meas_count"] >= MIN_MEAS].reset_index(drop=True)
n_removed = n_before - len(hourly)
if n_removed:
    print(f"  Vyradené hodiny s < {MIN_MEAS} meraniami: {n_removed:,}  "
          f"(zostatok: {len(hourly):,})")

del raw
gc.collect()

for fc in FAULT_COLS:
    fh = f"{fc}_hour"
    if fh in hourly.columns and hourly[fh].sum() > 0:
        print(f"  {fh:<26}: {hourly[fh].sum():,} hodín  ({hourly[fh].mean():.4f})")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 8 – PREHĽAD HODINOVÉHO DATASETU
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 8: Prehľad hodinového datasetu")
print("═" * 65)

n_total = len(hourly)
n_fault = int(hourly["fault_any_hour"].sum())
print(f"  Hodinové záznamy celkom:  {n_total:,}")
print(f"  Poruchové hodiny:         {n_fault:,}  ({n_fault / n_total:.2%})")
print(f"  Bezporuchové hodiny:      {n_total - n_fault:,}  "
      f"({(n_total - n_fault) / n_total:.2%})")
print(f"  EIC: {hourly['eic_id'].nunique()}  "
      f"  Features (zatiaľ): {hourly.shape[1]}")

hourly.to_csv(HOURLY_FEATURES_CSV_PATH, index=False)
print("→ Uložené: hourly_features_v7.csv")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 9 – PEARSON / SPEARMAN KORELÁCIE
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 9: Spearman korelácie atribútov s cieľovým atribútom")
print("═" * 65)

_excl = ({"eic_id", "date_hour", "meas_count"} |
         {c for c in hourly.columns if c.endswith("_hour")})
feat_cols_corr = [c for c in hourly.columns if c not in _excl]

if "fault_any_hour" in hourly.columns:

    _corr_sample = hourly.sample(min(50_000, len(hourly)), random_state=RANDOM_STATE)
    corr_with_target = _corr_sample[feat_cols_corr + ["fault_any_hour"]].corr(method="spearman")
    top_corr = (corr_with_target["fault_any_hour"]
                .drop("fault_any_hour", errors="ignore")
                .abs()
                .sort_values(ascending=False)
                .head(20))
    print("\n  Top 20 atribútov (|Spearman r| s fault_any_hour):")
    for feat, val in top_corr.items():
        print(f"    {feat:<44} {val:.4f}")
    top_feats = top_corr.head(min(25, len(top_corr))).index.tolist()
else:
    top_feats = feat_cols_corr[:25]

corr_top = _corr_sample[top_feats].corr(method="spearman")
plt.figure(figsize=(14, 11))
sns.heatmap(corr_top, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
            annot=False, linewidths=0.3, square=True)
plt.title(f"Spearman korelácie – top {len(top_feats)} atribútov", fontsize=12)
plt.tight_layout()
plt.savefig(CORRELATION_HEATMAP_PNG_PATH, dpi=120)
plt.close()
print("→ Uložené: correlation_heatmap_v7.png")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 10 – TRAIN / VALID / TEST SPLIT  (60 / 20 / 20)
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 10: Train / Valid / Test split (60 / 20 / 20, stratifikovaný)")
print("═" * 65)

_label_hour_cols = {f"{c}_hour" for c in all_label_cols}
_excl_feats      = {"eic_id", "date_hour", "meas_count"} | _label_hour_cols
FEAT_COLS = [c for c in hourly.columns if c not in _excl_feats]

X     = hourly[FEAT_COLS].copy()
y_bin = hourly["fault_any_hour"].astype(int)


valid_ml_cols = [f"{fc}_hour" for fc in FAULT_COLS
                 if f"{fc}_hour" in hourly.columns
                 and hourly[f"{fc}_hour"].sum() >= MIN_FAULT_HRS]
Y_ml = hourly[valid_ml_cols].astype(int)
print(f"  Multi-label typy ({len(valid_ml_cols)}): {valid_ml_cols}")
if len(valid_ml_cols) < len(FAULT_COLS):
    skipped = [f for f in [f"{fc}_hour" for fc in FAULT_COLS]
               if f not in valid_ml_cols]
    print(f"  Preskočené (< {MIN_FAULT_HRS} príkladov): {skipped}")

med_x = X.median(numeric_only=True)
X = X.fillna(med_x)


X_tr, X_tmp, y_tr, y_tmp, Y_ml_tr, Y_ml_tmp = train_test_split(
    X, y_bin, Y_ml,
    test_size    = 0.40,
    stratify     = y_bin,
    random_state = RANDOM_STATE,
)

X_va, X_te, y_va, y_te, Y_ml_va, Y_ml_te = train_test_split(
    X_tmp, y_tmp, Y_ml_tmp,
    test_size    = 0.50,
    stratify     = y_tmp,
    random_state = RANDOM_STATE,
)
del X_tmp, y_tmp, Y_ml_tmp
gc.collect()

print(f"  Train: {len(X_tr):,}  anomaly_rate={y_tr.mean():.4f}")
print(f"  Valid: {len(X_va):,}  anomaly_rate={y_va.mean():.4f}")
print(f"  Test:  {len(X_te):,}  anomaly_rate={y_te.mean():.4f}")

neg_tr = int((y_tr == 0).sum())
pos_tr = int((y_tr == 1).sum())
spw    = (neg_tr / pos_tr) if pos_tr > 0 else 10.0
print(f"  scale_pos_weight (binárna): {spw:.1f}")


scaler  = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr)
X_va_sc = scaler.transform(X_va)
X_te_sc = scaler.transform(X_te)


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 11 – BINÁRNA KLASIFIKÁCIA (fault_any_hour)
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 11: Binárna klasifikácia  →  fault_any_hour")
print("═" * 65)

models_bin = {}

print("\n  [1/3] Logistická regresia...")
lr = LogisticRegression(
    C=0.1, class_weight="balanced",
    max_iter=500, random_state=RANDOM_STATE, n_jobs=-1,
)
lr.fit(X_tr_sc, y_tr)
models_bin["LR"] = lr

print("  [2/3] Random Forest...")
rf = RandomForestClassifier(
    n_estimators=300, max_depth=10,
    class_weight="balanced",
    random_state=RANDOM_STATE, n_jobs=-1,
)
rf.fit(X_tr, y_tr)
models_bin["RF"] = rf

print("  [3/3] XGBoost...")
xgb = XGBClassifier(
    n_estimators=500, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=spw,
    objective="binary:logistic", eval_metric="aucpr",
    early_stopping_rounds=50,
    random_state=RANDOM_STATE, n_jobs=-1,
    verbosity=0, tree_method="hist",
)
xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
models_bin["XGB"] = xgb

print("\n── Validačná množina ─────────────────────────────────────────────")
rows_bin_va = []
val_thresholds_bin = {}
for name, mdl in models_bin.items():
    X_eval = X_va_sc if name == "LR" else X_va
    m = binary_metrics(name, mdl.predict_proba(X_eval)[:, 1], y_va)
    val_thresholds_bin[name] = m["Threshold"]
    print_binary_metrics(m)
    rows_bin_va.append({k: m[k] for k in m if not k.startswith("_")} | {"split": "valid"})

print("\n── Testovacia množina  (FINÁLNE VÝSLEDKY) ────────────────────────")
rows_bin_te = []
for name, mdl in models_bin.items():
    X_eval = X_te_sc if name == "LR" else X_te
    m = binary_metrics(name, mdl.predict_proba(X_eval)[:, 1], y_te,
                       threshold=val_thresholds_bin[name])
    print_binary_metrics(m)
    rows_bin_te.append({k: m[k] for k in m if not k.startswith("_")} | {"split": "test"})

metrics_bin_df = pd.DataFrame(rows_bin_va + rows_bin_te)
metrics_bin_df.to_csv(METRICS_BINARY_CSV_PATH, index=False)
print("\n→ Uložené: metrics_binary_v7.csv")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 12 – MULTI-LABEL KLASIFIKÁCIA (per typ poruchy)
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print(f"ČASŤ 12: Multi-label klasifikácia  →  {len(valid_ml_cols)} typov porúch")
print("═" * 65)

rows_ml_va, rows_ml_te = [], []

if len(valid_ml_cols) == 0:
    print(f"  Žiadny typ poruchy nemá ≥ {MIN_FAULT_HRS} príkladov – preskočené.")
else:
    Y_tr_ml = Y_ml_tr.values
    Y_va_ml = Y_ml_va.values
    Y_te_ml = Y_ml_te.values

    models_ml = {}

    print("\n  [1/3] MultiOutput Logistická regresia...")
    lr_ml = MultiOutputClassifier(
        LogisticRegression(C=0.1, class_weight="balanced",
                           max_iter=500, random_state=RANDOM_STATE, n_jobs=1),
        n_jobs=-1,
    )
    lr_ml.fit(X_tr_sc, Y_tr_ml)
    models_ml["OvR-LR"] = ("lr", lr_ml)

    print("  [2/3] Random Forest (natívna multi-output podpora)...")
    rf_ml = RandomForestClassifier(
        n_estimators=300, max_depth=10,
        class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf_ml.fit(X_tr, Y_tr_ml)
    models_ml["RF"] = ("std", rf_ml)

    print("  [3/3] MultiOutput XGBoost...")
    xgb_ml = MultiOutputClassifier(
        XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective="binary:logistic",
            random_state=RANDOM_STATE, n_jobs=1,
            verbosity=0, tree_method="hist",
        ),
        n_jobs=-1,
    )
    xgb_ml.fit(X_tr, Y_tr_ml)
    models_ml["OvR-XGB"] = ("std", xgb_ml)

    print("\n── Validačná množina ─────────────────────────────────────────────")
    val_thresholds_ml = {}
    for name, (kind, mdl) in models_ml.items():
        X_eval = X_va_sc if kind == "lr" else X_va
        m = multilabel_metrics(name, mdl, X_eval, Y_va_ml, valid_ml_cols)
        val_thresholds_ml[name] = m["_thresholds"]
        print(f"\n  {m['model']}:")
        for k, v in m.items():
            if k != "model" and not k.startswith("_"): print(f"    {k:<22}: {v}")
        rows_ml_va.append({k: v for k, v in m.items() if not k.startswith("_")} | {"split": "valid"})

    print("\n── Testovacia množina  (FINÁLNE VÝSLEDKY) ────────────────────────")
    for name, (kind, mdl) in models_ml.items():
        X_eval = X_te_sc if kind == "lr" else X_te
        m = multilabel_metrics(name, mdl, X_eval, Y_te_ml, valid_ml_cols,
                               thresholds=val_thresholds_ml[name])
        print(f"\n  {m['model']}:")
        for k, v in m.items():
            if k != "model" and not k.startswith("_"): print(f"    {k:<22}: {v}")
        rows_ml_te.append({k: v for k, v in m.items() if not k.startswith("_")} | {"split": "test"})

    metrics_ml_df = pd.DataFrame(rows_ml_va + rows_ml_te)
    metrics_ml_df.to_csv(METRICS_MULTILABEL_CSV_PATH, index=False)
    print("\n→ Uložené: metrics_multilabel_v7.csv")


    print("\n── Per-class metriky OvR-XGB – Testovacia množina ──────────────────")
    _, xgb_ml_model = models_ml["OvR-XGB"]
    pc_df = perclass_metrics(xgb_ml_model, X_te, Y_te_ml, valid_ml_cols,
                             thresholds=val_thresholds_ml["OvR-XGB"])
    print(pc_df.to_string(index=False))
    pc_df.to_csv(METRICS_PERCLASS_CSV_PATH, index=False)
    print(f"\n→ Uložené: {METRICS_PERCLASS_CSV_PATH.name}")


    fig, ax = plt.subplots(figsize=(11, 5))
    x_pos = np.arange(len(pc_df))
    w = 0.25
    ax.bar(x_pos - w, pc_df[f"F{BETA}"],    w, label=f"F{BETA}",   color="#1976D2", alpha=0.85)
    ax.bar(x_pos,     pc_df["Recall"],       w, label="Recall",     color="#388E3C", alpha=0.85)
    ax.bar(x_pos + w, pc_df["Precision"],    w, label="Precision",  color="#F57C00", alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Typ {t}" for t in pc_df["Typ"]], fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title(
        f"Per-class metriky OvR-XGB – testovacia množina  (F{BETA}, Recall, Precision)",
        fontsize=10,
    )
    ax.set_ylabel("Hodnota metriky")
    for i, row in pc_df.iterrows():
        for offset, key, clr in [(-w, f"F{BETA}", "#1976D2"), (0, "Recall", "#388E3C"), (w, "Precision", "#F57C00")]:
            ax.text(x_pos[i] + offset, row[key] + 0.015, f"{row[key]:.3f}",
                    ha="center", va="bottom", fontsize=6.5, rotation=90, color=clr)
    plt.tight_layout()
    plt.savefig(PERCLASS_RESULTS_PNG_PATH, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"→ Uložené: {PERCLASS_RESULTS_PNG_PATH.name}")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 13 – FEATURE IMPORTANCE (Random Forest)
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ČASŤ 13: Dôležitosť atribútov (Random Forest – binárna klasifikácia)")
print("═" * 65)

fi = pd.Series(rf.feature_importances_, index=FEAT_COLS).sort_values(ascending=False)
print("\n  Top 20 atribútov:")
for feat, val in fi.head(20).items():
    print(f"    {feat:<44} {val:.4f}")

fig, ax = plt.subplots(figsize=(10, 8))
fi.head(20).plot.barh(ax=ax, color="#1976D2", alpha=0.85)
ax.invert_yaxis()
ax.set_xlabel("Dôležitosť (Gini impurity reduction)")
ax.set_title("Top 20 atribútov – Random Forest (binárna klasifikácia)", fontsize=11)
ax.grid(alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(FEATURE_IMPORTANCE_PNG_PATH, dpi=120)
plt.close()
print("→ Uložené: feature_importance_v7.png")


# ══════════════════════════════════════════════════════════════════════════════
# ČASŤ 14 – GRAFY VÝSLEDKOV
# ══════════════════════════════════════════════════════════════════════════════

print("\nGenerujem grafy výsledkov...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(
    f"Binárna klasifikácia – testovacia množina  "
    f"(hlavná metrika: F{BETA}-score, beta={BETA})",
    fontsize=12, fontweight="bold",
)

ax = axes[0]
model_names_bin = [r["model"] for r in rows_bin_te]
metrics_plot    = [f"F{BETA}", "F1", "Recall", "Precision"]
colors_plot     = ["#1976D2", "#388E3C", "#F57C00", "#7B1FA2"]
x = np.arange(len(model_names_bin))
w = 0.20
for i, (metric, color) in enumerate(zip(metrics_plot, colors_plot)):
    vals = [r[metric] for r in rows_bin_te]
    bars = ax.bar(x + i * w - 1.5 * w, vals, w,
                  label=metric, color=color, alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels(model_names_bin, fontsize=10)
ax.set_ylim(0, 1.10)
ax.legend(fontsize=9)
ax.grid(alpha=0.3, axis="y")
ax.set_title("F3, F1, Recall, Precision per model")
ax.set_ylabel("Hodnota metriky")

best_row   = max(rows_bin_te, key=lambda r: r[f"F{BETA}"])
best_name  = best_row["model"]
mdl_best   = models_bin[best_name]
X_eval_b   = X_te_sc if best_name == "LR" else X_te
proba_best = mdl_best.predict_proba(X_eval_b)[:, 1]
pred_best  = (proba_best >= best_row["Threshold"]).astype(int)
cm = confusion_matrix(y_te, pred_best)
ax2 = axes[1]
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2,
            xticklabels=["Bez poruchy", "Porucha"],
            yticklabels=["Bez poruchy", "Porucha"])
ax2.set_title(f"Konfúzna matica – {best_name}  "
              f"(thr={best_row['Threshold']},  F{BETA}={best_row[f'F{BETA}']})")
ax2.set_xlabel("Predikované")
ax2.set_ylabel("Skutočné")

plt.tight_layout()
plt.savefig(BINARY_RESULTS_PNG_PATH, dpi=120, bbox_inches="tight")
plt.close()
print("→ Uložené: binary_results_v7.png")


# ══════════════════════════════════════════════════════════════════════════════
# ZÁVEREČNÝ SÚHRN
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 70)
print("ZÁVEREČNÝ SÚHRN")
print("═" * 70)

print(f"\n── BINÁRNA KLASIFIKÁCIA – TESTOVACIA MNOŽINA ─────────────────────────")
disp_keys = ["model", f"F{BETA}", "F1", "Recall", "Precision", "Threshold"]
print(pd.DataFrame([{k: r[k] for k in disp_keys} for r in rows_bin_te]).to_string(index=False))

if rows_ml_te:
    print(f"\n── MULTI-LABEL KLASIFIKÁCIA – TESTOVACIA MNOŽINA ─────────────────────")
    print(pd.DataFrame(rows_ml_te).to_string(index=False))

print(f"""
  descriptive_stats_v7.csv    – popisné štatistiky surových signálov
  metrics_binary_v7.csv       – metriky binárnej klasifikácie
  correlation_heatmap_v7.png  – Spearman korelácie
  binary_results_v7.png       – porovnanie modelov + konfúzna matica
""")
print("=" * 70)
print("HOTOVO.")
print("=" * 70)
