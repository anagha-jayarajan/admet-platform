"""Train one XGBoost model per Tox21 endpoint, using a scaffold split."""
import os
from collections import defaultdict

import joblib
import mlflow
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from admet.features import smiles_to_fp

DATA_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
ENDPOINTS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
             "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]


def scaffold_split(smiles_list, train_frac=0.8):
    """Group molecules by core scaffold so test molecules are structurally new."""
    groups = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol else ""
        groups[scaf].append(i)
    n_train = int(train_frac * len(smiles_list))
    train, test = [], []
    for g in sorted(groups.values(), key=len, reverse=True):
        (train if len(train) + len(g) <= n_train else test).extend(g)
    return np.array(train), np.array(test)


def main():
    df = pd.read_csv(DATA_URL)
    fps, keep = [], []
    for i, smi in enumerate(df["smiles"]):
        fp = smiles_to_fp(smi)
        if fp is not None:
            fps.append(fp)
            keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    X = np.vstack(fps)
    train_idx, test_idx = scaffold_split(df["smiles"].tolist())
    print(f"molecules: {len(df)} | train: {len(train_idx)} | test: {len(test_idx)}")

    params = dict(n_estimators=200, max_depth=5, learning_rate=0.1,
                  subsample=0.8, colsample_bytree=0.5, n_jobs=-1,
                  eval_metric="logloss")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("tox21-admet")
    models, aucs = {}, []

    with mlflow.start_run(run_name="xgb-morgan-scaffold"):
        mlflow.log_params(params)
        mlflow.log_param("split", "scaffold 80/20")
        for ep in ENDPOINTS:
            y = df[ep].values
            tr = train_idx[~np.isnan(y[train_idx])]
            te = test_idx[~np.isnan(y[test_idx])]
            model = XGBClassifier(**params)
            model.fit(X[tr], y[tr].astype(int))
            if len(set(y[te])) > 1:
                auc = roc_auc_score(y[te].astype(int), model.predict_proba(X[te])[:, 1])
                aucs.append(auc)
                mlflow.log_metric(f"auc_{ep}", auc)
                print(f"{ep:15s} AUC = {auc:.3f}")
            models[ep] = model
        mlflow.log_metric("auc_mean", float(np.mean(aucs)))
        print(f"MEAN AUC = {np.mean(aucs):.3f}")

        os.makedirs("models", exist_ok=True)
        joblib.dump(models, "models/admet_models.joblib", compress=3)
        mlflow.log_artifact("models/admet_models.joblib")


if __name__ == "__main__":
    main()