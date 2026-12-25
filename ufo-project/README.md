# UFO Sightings Intelligence

A second complete local Streamlit + FastAPI/uvicorn project.

```text
Streamlit :8502  --- HTTP --->  FastAPI/uvicorn :8001
      |                               |
      | explorations                 | predict reported shape
      +-------------------------------+--> joblib pipeline
```

## Data

- 80,328 public UFO sighting records.
- 152 countries and territories, years 1906-2014.
- Source CSV mirror: `bancos23/ufo_sightings` on GitHub (`ufo-sightings.csv`).
- Eight extremely rare shape labels with fewer than 30 records are grouped into
  `Other` so stratified evaluation is possible.

Cleaned data is in `data/processed/ufo_clean.csv`.

## Model

Input features:

- country, region, season
- year, month, hour
- latitude, longitude
- encounter duration in seconds

Target: witness-reported UFO shape.

The pipeline uses median/constant imputation, one-hot encoding for categorical
features, and `HistGradientBoostingClassifier`.

| Metric | Result |
| --- | ---: |
| Test rows | 16,066 |
| Majority-class baseline | 20.62% |
| Top-1 accuracy | 22.86% |
| Top-3 accuracy | 46.48% |
| Macro F1 | 0.061 |

The modest result is part of the lesson: time and location explain some shape
reporting patterns, but witness descriptions are noisy and weakly determined by
context. The app states this limitation and does not claim the model can
identify an object.

## Local run

Backend:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn ufo_backend:app --host 127.0.0.1 --port 8001
```

Frontend:

```powershell
$env:UFO_BACKEND_URL="http://127.0.0.1:8001"
python -m streamlit run ufo_app.py --server.address 127.0.0.1 --server.port 8502
```

Open:

- Frontend: http://127.0.0.1:8502
- Swagger API: http://127.0.0.1:8001/docs
- Health: http://127.0.0.1:8001/health
- Model card: http://127.0.0.1:8001/model

## Retrain and test

```powershell
python scripts/train_ufo_model.py
python -m pytest -q
```

## Docker

```bash
docker compose up --build
```

This starts the backend on 8001 and frontend on 8502. Docker CLI is unavailable
on the current machine, so containers were not executed locally.
