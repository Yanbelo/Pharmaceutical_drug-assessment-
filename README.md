# Pharmaceutical_drug-assessment-
# save_stacked_model.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, argparse, unicodedata, pickle
from typing import Dict, List
import numpy as np
import pandas as pd

# RDKit
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.DataStructs.cDataStructs import ConvertToNumpyArray

# Sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, BaggingClassifier, StackingClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ===== Canonical labels we train on =====
CANON_LABELS = [
    "Skin sensitization",
    "Genotoxic",
    "Non-genotoxic carcinogenicity",
]
SMILES_COL = "SMILES"

# ===== SMARTS alerts & weights (must match deploy-time app) =====
ALERTS_EXTENDED: Dict[str, List[str]] = {
    "aromatic_amine_primary": ["[NX3;H2][cX3;a]"],
    "aromatic_amine_secondary": ["[NX3;H1]([cX3;a])[cX3;a]"],
    "aromatic_amine_tertiary": ["[NX3;H0]([cX3;a])([cX3;a])[cX3;a]"],
    "anilide": ["[cX3;a]-[NX3]-C(=O)[#6]"],
    "organophosphorus_phosphate_ester": ["P(=O)(O)(O)", "OP(=O)(O)O"],
    "organophosphorus_phosphonate": ["P(=O)(O)[#6]"],
    "organophosphorus_phosphorothioate": ["P(=S)(O)O", "OP(=S)O"],
    "carbamate": ["O=C(OC)[NX3]", "O=C(OC)[NX3H1]", "O=C(OC)[NX3H0]"],
    "epoxide": ["[OX2r3][CX4r3][CX4r3]"],
    "azo": ["[#6]-N=N-[#6]", "c-N=N-c"],
    "aliphatic_halide": ["[CX4;H2,H1,H0][F,Cl,Br,I]"],
    "nitrosamine": ["[NX3][NX2]=O", "[NX3H1][NX2]=O"],
    "michael_acceptor": ["C=CC(=O)[O,N,S]", "[CH2]=[CH]-C(=O)O", "[CH]=C-[CX3](=O)[NX3]"],
    "quinone": ["O=C1C=CC(=O)C=CC1=O", "O=C1C=CC(=O)c2cccc12"],
    "sulfonate_ester": ["S(=O)(=O)(O)[#6]"],
}
NAME_HINTS = {  # optional name-based flags; keep keys stable across train/predict
    "azo_like_name": re.compile(r"\b(azo|azobenz|azo\-)\b", re.IGNORECASE),
}
HAZARD_WEIGHTS: Dict[str, float] = {
    "nitrosamine": 3.0,
    "organophosphorus_phosphorothioate": 2.5,
    "organophosphorus_phosphate_ester": 2.0,
    "organophosphorus_phosphonate": 2.0,
    "azo": 2.0,
    "epoxide": 2.0,
    "michael_acceptor": 1.5,
    "quinone": 1.5,
    "sulfonate_ester": 1.2,
    "aliphatic_halide": 1.2,
    "carbamate": 1.0,
    "aromatic_amine_primary": 1.0,
    "aromatic_amine_secondary": 1.0,
    "aromatic_amine_tertiary": 0.8,
    "anilide": 0.8,
    "azo_like_name": 0.5,
}

# ===== header normalization (handles synonyms) =====
def normalize(s: str) -> str:
    if not isinstance(s, str): s = str(s)
    s = s.replace("\xa0", " ")
    s = unicodedata.normalize("NFKD", s).lower().strip()
    s = re.sub(r"[\-_/]+", " ", s)
    s = re.sub(r"[(),:;]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s

SYNONYMS = {
    "Skin sensitization": [
        "skin sensitization", "skin sensitisation", "skin-sensitization",
        "sensitization skin", "sensitisation skin",
    ],
    "Genotoxic": [
        "genotoxic", "genotoxicity", "genotoxic carcinogenicity mutagenicity",
        "genotoxic carcinogenicity", "mutagenicity", "geno",
    ],
    "Non-genotoxic carcinogenicity": [
        "non genotoxic carcinogenicity", "non-genotoxic carcinogenicity",
        "nongenotoxic carcinogenicity", "non genotoxic", "non-genotoxic",
        "non genotoxicity carcinogenicity",
    ],
}

def map_label_columns(df: pd.DataFrame) -> Dict[str, str]:
    """Return mapping canonical -> actual column names in df."""
    norm_to_actual = {normalize(c): c for c in df.columns}
    mapping = {}
    for canon, syns in SYNONYMS.items():
        found = None
        for s in syns:
            ns = normalize(s)
            if ns in norm_to_actual:
                found = norm_to_actual[ns]; break
        if not found and canon in df.columns:
            found = canon
        if found:
            mapping[canon] = found
    return mapping

# ===== feature builders =====
def morgan_fp(smiles: str, radius=2, nBits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros((nBits,), dtype=int)
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=nBits)
    arr = np.zeros((nBits,), dtype=int)
    ConvertToNumpyArray(bv, arr)
    return arr

def check_alerts_for_smiles(smiles: str) -> Dict[str, int]:
    res = {k: 0 for k in ALERTS_EXTENDED}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return res
    for name, smarts_list in ALERTS_EXTENDED.items():
        for s in smarts_list:
            patt = Chem.MolFromSmarts(s)
            if patt is not None and mol.HasSubstructMatch(patt):
                res[name] = 1; break
    return res

def name_hint_flags(name: str | None):
    out = {k: 0 for k in NAME_HINTS}
    if not name or not isinstance(name, str):
        return out
    for key, patt in NAME_HINTS.items():
        if patt.search(name): out[key] = 1
    return out

def hazard_score(flags: dict) -> float:
    return sum(HAZARD_WEIGHTS.get(k, 0.0) for k, v in flags.items() if v)

def build_features(df: pd.DataFrame) -> np.ndarray:
    # optional name column
    name_col = next((c for c in ("Name","Compound","CompoundName","Compound_Name") if c in df.columns), None)

    X_fp = np.vstack([morgan_fp(s) for s in df[SMILES_COL].tolist()])
    smarts_flags_rows, hints_rows, hz_list = [], [], []
    for _, row in df.iterrows():
        s = row[SMILES_COL]
        smarts = check_alerts_for_smiles(s)
        hints = name_hint_flags(row[name_col]) if name_col else {k: 0 for k in NAME_HINTS}
        smarts_flags_rows.append(smarts)
        hints_rows.append(hints)
        hz_list.append(hazard_score({**smarts, **hints}))

    alert_df = pd.DataFrame(smarts_flags_rows).astype(int)
    hints_df = pd.DataFrame(hints_rows).astype(int)
    num_alerts = (alert_df.sum(axis=1) + hints_df.sum(axis=1)).values.reshape(-1, 1)
    hazard_scores = np.array(hz_list, dtype=float).reshape(-1, 1)

    # keep column order stable
    flag_mat = alert_df[[*ALERTS_EXTENDED.keys()]].values
    hint_mat = hints_df[[*NAME_HINTS.keys()]].values if not hints_df.empty else np.zeros((len(df), 0))
    X = np.hstack([X_fp, flag_mat, hint_mat, num_alerts, hazard_scores]).astype(float)
    return X

# ===== data I/O =====
def read_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xlsx": return pd.read_excel(path)
    if ext == ".csv":  return pd.read_csv(path)
    raise ValueError("Input must be .xlsx or .csv")

def ensure_smiles_ok(df: pd.DataFrame) -> pd.DataFrame:
    if SMILES_COL not in df.columns:
        nmap = {normalize(c): c for c in df.columns}
        if "smiles" in nmap:
            df = df.rename(columns={nmap["smiles"]: SMILES_COL})
        else:
            raise ValueError(f"Missing SMILES column. Found: {list(df.columns)}")
    ok = df[SMILES_COL].apply(lambda s: Chem.MolFromSmiles(s) is not None)
    df = df.loc[ok].reset_index(drop=True)
    if df.empty: raise ValueError("No valid SMILES after filtering.")
    return df

# ===== model =====
def define_base_learners():
    svm_pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", SVC(kernel="rbf", probability=True, C=2.0, gamma="scale", random_state=RANDOM_STATE)),
    ])
    knn_pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", KNeighborsClassifier(n_neighbors=15)),
    ])
    mlp_pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", MLPClassifier(hidden_layer_sizes=(256, 64), max_iter=400, random_state=RANDOM_STATE)),
    ])
    return [
        ("rf",  RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=RANDOM_STATE)),
        ("et",  ExtraTreesClassifier(n_estimators=400, n_jobs=-1, random_state=RANDOM_STATE)),
        ("gb",  GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ("ada", AdaBoostClassifier(n_estimators=300, random_state=RANDOM_STATE)),
        ("bag", BaggingClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)),
        ("svm", svm_pipe),
        ("knn", knn_pipe),
        ("mlp", mlp_pipe),
        ("gnb", GaussianNB()),
        ("dt",  DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ]

def build_stacker() -> MultiOutputClassifier:
    base = define_base_learners()
    meta = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    stack = StackingClassifier(
        estimators=base,
        final_estimator=meta,
        stack_method="predict_proba",
        passthrough=True,
        n_jobs=-1
    )
    return MultiOutputClassifier(stack, n_jobs=-1)

# ===== argparse =====
def parse_args():
    p = argparse.ArgumentParser(description="Train stacking model and save as .pkl")
    p.add_argument("--train", required=True, help="Labeled .xlsx/.csv with SMILES + 3 endpoints")
    p.add_argument("--out",   default="model_env_stack.pkl", help="Output .pkl path")
    p.add_argument("--holdout", type=float, default=TEST_SIZE, help="Holdout fraction for quick metrics (default 0.2)")
    args, _ = p.parse_known_args()  # notebook-safe
    return args

def main():
    args = parse_args()
    df = ensure_smiles_ok(read_table(args.train))

    # Map label columns (canonical -> actual), then rename actual -> canonical
    mapping = map_label_columns(df)
    if len(mapping) != 3:
        raise ValueError(f"Could not find all 3 label columns. Detected: {mapping}. "
                         f"Available: {list(df.columns)}")
    inv = {v: k for k, v in mapping.items()}
    df = df.rename(columns=inv)

    # Build features/labels
    X = build_features(df)
    Y = df[CANON_LABELS].astype(int).values
    print(f"[INFO] Features: {X.shape[1]} | Samples: {X.shape[0]}")

    # Quick holdout metrics, then refit on all data for saving
    X_tr, X_te, y_tr, y_te = train_test_split(X, Y, test_size=args.holdout, random_state=RANDOM_STATE)
    model = build_stacker()
    print("[INFO] Training (holdout for metrics)...")
    model.fit(X_tr, y_tr)

    # Evaluate
    y_pred = model.predict(X_te)
    prob_list = model.predict_proba(X_te)
    print("\n=== Holdout metrics ===")
    for i, lbl in enumerate(CANON_LABELS):
        y_true = y_te[:, i]
        y_hat  = y_pred[:, i]
        y_prob = prob_list[i][:, 1]
        acc = accuracy_score(y_true, y_hat)
        prec = precision_score(y_true, y_hat, zero_division=0)
        rec = recall_score(y_true, y_hat, zero_division=0)
        f1 = f1_score(y_true, y_hat, zero_division=0)
        mcc = matthews_corrcoef(y_true, y_hat) if len(np.unique(y_true)) > 1 else np.nan
        auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
        print(f"- {lbl:32s} Acc={acc:.3f} Prec={prec:.3f} Rec={rec:.3f} F1={f1:.3f} MCC={mcc:.3f} AUC={auc:.3f}")

    # Refit on full data and SAVE as .pkl
    print("\n[INFO] Re-fitting on full dataset and saving .pkl ...")
    final_model = build_stacker()
    final_model.fit(X, Y)
    with open(args.out, "wb") as f:
        pickle.dump(final_model, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"✅ Saved stacked model to: {args.out}")

if __name__ == "__main__":
    main()
