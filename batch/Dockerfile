FROM python:3.11-slim

# libgomp1: needed by xgboost at runtime
# build tools: needed to compile awslambdaric (the Lambda runtime client)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 g++ make cmake unzip libcurl4-openssl-dev autoconf automake libtool \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /var/task

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt boto3 awslambdaric

COPY admet/ admet/
COPY models/ models/
COPY batch/handler.py .

ENV MODEL_PATH=/var/task/models/admet_models.joblib

ENTRYPOINT ["python", "-m", "awslambdaric"]
CMD ["handler.lambda_handler"]