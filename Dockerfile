# one image for api, streamlit and mlflow
FROM python:3.12-slim AS deps
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM deps
COPY src ./src
COPY api ./api
COPY app ./app
COPY models ./models
COPY data/demo ./data/demo
# not root: if somebody breaks the app, he cant change the system
RUN useradd -m -u 1000 app && chown app /app
USER app
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
