import pandas as pd

URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"

df = pd.read_csv(URL).sample(500, random_state=1)
out = df[["mol_id", "smiles"]].rename(columns={"mol_id": "name"})
out.to_csv("data/demo_input.csv", index=False)
print("wrote data/demo_input.csv with", len(out), "molecules")