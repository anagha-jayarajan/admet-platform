import joblib
import numpy as np
import pandas as pd
from rdkit import Chem

from .features import drug_likeness, smiles_to_fp


def load_models(path):
    return joblib.load(path)


def risk_level(score):
    if pd.isna(score):
        return "INVALID"
    if score >= 0.5:
        return "HIGH"
    if score >= 0.2:
        return "MEDIUM"
    return "LOW"


def score_smiles(smiles_list, models):
    """Return a DataFrame with per-endpoint probabilities, risk and drug-likeness."""
    valid_idx, fps = [], []
    for i, smi in enumerate(smiles_list):
        fp = smiles_to_fp(smi)
        if fp is not None:
            valid_idx.append(i)
            fps.append(fp)

    out = pd.DataFrame({"smiles": smiles_list})
    out["valid"] = False
    out.loc[valid_idx, "valid"] = True

    if fps:
        X = np.vstack(fps)
        probs = pd.DataFrame(
            {ep: m.predict_proba(X)[:, 1].astype(float) for ep, m in models.items()},
            index=valid_idx,
        ).round(4)
        props = pd.DataFrame(
            [drug_likeness(Chem.MolFromSmiles(smiles_list[i])) for i in valid_idx],
            index=valid_idx,
        )
        out = out.join(probs).join(props)
        out["risk_score"] = probs.max(axis=1)
        out["top_alert"] = probs.idxmax(axis=1)

    out["risk_level"] = out.get("risk_score", pd.Series(dtype=float)).apply(risk_level)
    return out