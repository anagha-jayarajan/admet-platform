import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from admet.scoring import load_models, score_smiles  # noqa: E402

st.set_page_config(page_title="ADMET Toxicity Screening", layout="wide")


@st.cache_resource
def get_models():
    return load_models(ROOT / "models" / "admet_models.joblib")


models = get_models()

st.title("ADMET Toxicity Screening")
st.write(
    "Predicts activity across 12 Tox21 assay endpoints and drug-likeness "
    "(Lipinski rule of five). Mean ROC-AUC 0.743 on a scaffold split. "
    "This is a screening aid, not a validated safety prediction."
)

tab1, tab2 = st.tabs(["Paste SMILES", "Upload CSV"])
smiles_list, extra = [], None

with tab1:
    text = st.text_area(
        "One SMILES per line",
        "CC(=O)OC1=CC=CC=C1C(=O)O\nCC(C)(C1=CC=C(O)C=C1)C1=CC=C(O)C=C1\n"
        "CC12CCC3C(C1CCC2O)CCC4=C3C=CC(=C4)O",
        height=150,
    )
    if st.button("Predict", type="primary"):
        smiles_list = [s.strip() for s in text.splitlines() if s.strip()]

with tab2:
    up = st.file_uploader("CSV with a 'smiles' column", type="csv")
    if up is not None:
        df_in = pd.read_csv(up)
        col = next((c for c in df_in.columns if c.strip().lower() == "smiles"), None)
        if col is None:
            st.error("The CSV needs a 'smiles' column.")
        else:
            if len(df_in) > 2000:
                st.warning("Only the first 2000 rows are scored.")
                df_in = df_in.head(2000)
            smiles_list = df_in[col].astype(str).tolist()
            extra = df_in.drop(columns=[col]).reset_index(drop=True)

if smiles_list:
    res = score_smiles(smiles_list, models)
    if extra is not None:
        res = pd.concat([extra, res], axis=1)
    res = res.sort_values("risk_score", ascending=False, na_position="last")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Molecules", len(res))
    c2.metric("Invalid", int((~res["valid"]).sum()))
    c3.metric("High risk", int((res["risk_level"] == "HIGH").sum()))
    c4.metric("Medium risk", int((res["risk_level"] == "MEDIUM").sum()))

    counts = res["risk_level"].value_counts().reindex(
        ["HIGH", "MEDIUM", "LOW", "INVALID"]).fillna(0)
    st.bar_chart(counts)

    cols = [c for c in ["name", "smiles", "risk_level", "risk_score", "top_alert",
                        "lipinski_pass", "mol_weight", "logp"] if c in res.columns]
    st.dataframe(res[cols], use_container_width=True)
    st.download_button("Download full results (CSV)",
                       res.to_csv(index=False).encode(), "admet_results.csv", "text/csv")