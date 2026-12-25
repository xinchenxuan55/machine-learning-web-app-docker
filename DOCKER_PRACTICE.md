# Docker Practice — ML Web Applications

## Architecture

```text
Browser
  |
  | localhost:8501 / 8502
  v
Streamlit container (frontend)
  |
  | Docker Compose private network
  | http://backend:8000  or  http://backend:8001
  v
FastAPI container (backend, uvicorn)
  |
  | joblib model loaded from image
  v
prediction response
```

Docker provides two important things here:

1. **Reproducible runtime:** the same Python version and pinned packages are
   installed in both images.
2. **Service discovery:** inside Compose, the frontend uses `backend` as the
   hostname. On the host, users access published ports 8000/8001 and 8501/8502.

## MNIST image

`mnist-project/Dockerfile` builds one reusable image named
`mlweb-mnist:local`. Compose runs that image twice:

- `mnist-backend`: `uvicorn backend:app`, port 8000
- `mnist-frontend`: `streamlit run app.py`, port 8501, `BACKEND_URL=http://backend:8000`

The image includes the trained MLP artifact and preprocessing code. Raw MNIST
training CSV/NPZ files are excluded by `.dockerignore`, so they are not copied
into the production image.

## UFO image

`ufo-project/Dockerfile` builds `mlweb-ufo:local`, reused for:

- `ufo-backend`: `uvicorn ufo_backend:app`, port 8001
- `ufo-frontend`: `streamlit run ufo_app.py`, port 8502, `UFO_BACKEND_URL=http://backend:8001`

The image includes the trained UFO model and cleaned exploration data. The
large original raw CSV is excluded by `.dockerignore`.

## Commands to run MNIST

From `mnist-project/`:

```powershell
docker compose config
docker compose build
docker compose up -d
docker compose ps
docker compose logs --tail=100
```

Published image alternative from any machine:

```powershell
docker pull ghcr.io/xinchenxuan55/ml-web-app-docker-mnist:latest
docker run --rm --name mnist-api -p 8000:8000 ghcr.io/xinchenxuan55/ml-web-app-docker-mnist:latest
```

Verify:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Open http://127.0.0.1:8501 and http://127.0.0.1:8000/docs.

Stop:

```powershell
docker compose down
```

## Commands to run UFO

From `ufo-project/`:

```powershell
docker compose config
docker compose build
docker compose up -d
docker compose ps
docker compose logs --tail=100
```

Published image alternative:

```powershell
docker pull ghcr.io/xinchenxuan55/ml-web-app-docker-ufo:latest
docker run --rm --name ufo-api -p 8001:8001 ghcr.io/xinchenxuan55/ml-web-app-docker-ufo:latest
```

Verify:

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
```

Open http://127.0.0.1:8502 and http://127.0.0.1:8001/docs.

## Equivalent low-level Docker commands

Build:

```powershell
docker build -t mlweb-mnist:local .
```

Run the API:

```powershell
docker run --rm --name mnist-api -p 8000:8000 mlweb-mnist:local
```

Run the frontend in a second terminal:

```powershell
docker run --rm --name mnist-ui -p 8501:8501 `
  -e BACKEND_URL=http://host.docker.internal:8000 `
  mlweb-mnist:local `
  streamlit run app.py --server.address=0.0.0.0 --server.port=8501
```

Compose is preferred because it creates a private network and automatically
maps `backend` to the backend container.

## Common Docker interview questions

- **Image vs container:** image is the immutable filesystem/startup definition;
  container is a running instance with a writable layer and isolated process.
- **Dockerfile vs Compose:** Dockerfile builds one image; Compose defines and
  runs a multi-container application, networks, ports, and environment.
- **Why publish ports?** Container ports are private. `-p 8000:8000` maps host
  port 8000 to container port 8000.
- **Why use a container network?** The frontend can call `http://backend:8000`
  without hard-coding a machine IP.
- **Why does `.dockerignore` matter?** It prevents datasets, caches, virtual
  environments, and secrets from bloating images or being copied accidentally.
- **Are models baked into the image?** Yes for this practice prototype. A
  production design may store model artifacts in a registry/object store and
  mount or download versioned artifacts.
- **Is data persisted?** These apps are stateless demos. Production databases
  should use named volumes or managed storage.
- **How do you debug?** `docker compose ps`, `docker compose logs`, and
  `docker compose exec backend ...`.

## Current machine status

- Docker Desktop 4.103.0 installed.
- Docker CLI 29.10.2 and Compose v5.8.1 work.
- Both Compose files passed `docker compose config --quiet`.
- Windows has both WSL optional features marked Enabled and the boot
  hypervisor launch type set to Auto.
- The Windows image is missing the `vmcompute` service, so Docker Desktop's
  WSL 2 engine reports `Virtual Machine Platform not enabled`.
- `dism /online /cleanup-image /restorehealth` was started to repair the
  component store. Actual `docker build/up` remains pending until Windows
  virtualization is healthy.
