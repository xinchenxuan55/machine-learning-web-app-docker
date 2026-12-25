# Machine Learning Web Applications — Local Deployment Runbook

This workspace completes the two requested projects step by step:

1. **MNIST Canvas Lab** — Streamlit drawable canvas -> FastAPI/uvicorn -> improved digit model.
2. **UFO Sightings Intelligence** — Streamlit analytics/prediction frontend -> FastAPI/uvicorn -> shape model.

Both projects have independent source code, trained artifacts, tests, Dockerfiles,
and `docker-compose.yml` files.

## Step-by-step course mapping

| Course step | MNIST implementation | UFO implementation |
| --- | --- | --- |
| Get inspired / define problem | Recognize a freehand digit and explain confidence | Explore 80,328 sightings and predict reported shape |
| Train model | `scripts/train_model.py` on canonical 60k MNIST | `scripts/train_ufo_model.py` on public sightings CSV |
| Frontend prototype | Drawable canvas in `mnist-project/app.py` | Prediction form and EDA tabs in `ufo-project/ufo_app.py` |
| Local architecture | Streamlit HTTP client -> FastAPI -> joblib artifact | Same architecture with independent ports |
| Backend / FastAPI / uvicorn | `mnist-project/backend.py`, port 8000 | `ufo-project/ufo_backend.py`, port 8001 |
| Frontend / Streamlit | `mnist-project/app.py`, port 8501 | `ufo-project/ufo_app.py`, port 8502 |
| Localhost demo | `http://127.0.0.1:8501` | `http://127.0.0.1:8502` |
| Docker | `mnist-project/Dockerfile` + compose | `ufo-project/Dockerfile` + compose |

## Currently deployed locally

| Service | URL |
| --- | --- |
| MNIST Streamlit frontend | http://127.0.0.1:8501 |
| MNIST FastAPI docs | http://127.0.0.1:8000/docs |
| MNIST health | http://127.0.0.1:8000/health |
| UFO Streamlit frontend | http://127.0.0.1:8502 |
| UFO FastAPI docs | http://127.0.0.1:8001/docs |
| UFO health | http://127.0.0.1:8001/health |

To restart manually, open separate terminals in the project folders and use
the commands in each README.

## Cloud Docker verification

`.github/workflows/docker.yml` is the checkable Docker evidence package. It
runs on Ubuntu and actually:

1. validates both Compose files;
2. builds `mlweb-mnist:local` and `mlweb-ufo:local`;
3. starts both frontends and both FastAPI backends;
4. waits for health endpoints;
5. sends a real normalized MNIST prediction and a real UFO sighting JSON request;
6. records `docker compose ps`, `docker images`, container logs, and stats;
7. uploads the evidence as the Actions artifacts `mnist-docker-evidence` and
   `ufo-docker-evidence`;
8. stops and removes all containers.

On successful `push` runs, the workflow also publishes both images to GitHub
Container Registry:

- `ghcr.io/xinchenxuan55/ml-web-app-docker-mnist:latest`
- `ghcr.io/xinchenxuan55/ml-web-app-docker-ufo:latest`

Teacher inspection can therefore use any machine with Docker:

```bash
docker pull ghcr.io/xinchenxuan55/ml-web-app-docker-mnist:latest
docker pull ghcr.io/xinchenxuan55/ml-web-app-docker-ufo:latest
```

## Docker note

The Dockerfiles and compose files are included for both projects. This Windows
machine does not have the `docker` CLI installed, so image builds could not be
executed locally. On a machine with Docker Desktop:

```bash
cd mnist-project
docker compose up --build
```

```bash
cd ufo-project
docker compose up --build
```

## Verification summary

- MNIST: 7 tests passed; real HTTP image prediction succeeded; UI AppTest no exceptions.
- MNIST accuracy: **98.20%** on 10,000 held-out official MNIST images.
- Simulated freehand robustness: direct resize **29.48%** -> normalized pipeline **96.54%** on 5,000 synthetic drawings.
- UFO: 3 tests passed; real HTTP prediction succeeded; UI AppTest no exceptions.
- UFO model: Top-1 **22.86%**, Top-3 **46.48%**, majority baseline **20.62%**.
