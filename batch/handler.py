import io
import os
import urllib.parse

import boto3
import pandas as pd

from admet.scoring import load_models, score_smiles

s3 = boto3.client("s3")

# Loaded once per container, so warm invocations skip this step
MODELS = load_models(os.environ["MODEL_PATH"])


def lambda_handler(event, context):
    written = []
    for rec in event["Records"]:
        bucket = rec["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(rec["s3"]["object"]["key"])

        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        df = pd.read_csv(io.BytesIO(body))

        col = next((c for c in df.columns if c.strip().lower() == "smiles"), None)
        if col is None:
            raise ValueError("Input CSV needs a 'smiles' column")

        scored = score_smiles(df[col].astype(str).tolist(), MODELS)

        # Keep any extra columns from the input (e.g. 'name'), put them first
        extra = df.drop(columns=[col]).reset_index(drop=True)
        scored = pd.concat([extra, scored], axis=1)

        name = os.path.splitext(os.path.basename(key))[0]
        out_key = f"output/{name}_scored.csv"
        s3.put_object(
            Bucket=bucket,
            Key=out_key,
            Body=scored.to_csv(index=False).encode(),
            ContentType="text/csv",
        )
        print(f"scored {len(scored)} molecules -> s3://{bucket}/{out_key}")
        written.append(out_key)

    return {"written": written}