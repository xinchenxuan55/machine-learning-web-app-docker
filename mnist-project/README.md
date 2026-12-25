# MNIST Canvas Lab

A complete local ML web application:

```text
Drawable Streamlit canvas
        |
        | PNG over HTTP
        v
FastAPI + uvicorn :8000
        |
        | MNIST-aware preprocessing + MLP
        v
digit + confidence + 10 probabilities
```

## Why the original drawing demo was unreliable

The model was trained on centered 28x28 digits, but a browser canvas is a large
320px image. Directly shrinking the entire canvas preserves the digit's random
position, scale, rotation, and large empty margins. The result is out of
distribution even when the base classifier is good.

This version improves both sides:

1. **Model:** an MLP `784 -> 384 -> 192 -> 10` trained on 60,000 official MNIST
   images plus 20,000 small rotation/translation augmentations.
2. **Input pipeline:** crop to ink, preserve aspect ratio, fit the longest side
   to 20 pixels, center by center of mass in 28x28, normalize, then predict.
3. **UX:** shows confidence margin, top-three candidates, normalized input, and
   low-confidence warnings instead of silently presenting a weak guess.

## Measured results

| Evaluation | Accuracy |
| --- | ---: |
| Course 6k training set, initial MLP | 95.80% |
| Official MNIST 10k test set, improved model | **98.20%** |
| Simulated drawings, direct canvas resize | 29.48% |
| Simulated drawings, improved preprocessing | **96.54%** |

The robustness test simulates 5,000 320px drawings with random sizes 115-235px,
rotation -14 to +14 degrees, and center jitter -35 to +35px. The improvement is
**+67.06 percentage points** and a **95.1% reduction in residual errors**.

Full metrics, per-class recall, confusion matrix, and robustness settings are in
`artifacts/metrics.json`.

## Local run

Use Python 3.12 and two terminals.

Backend:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend:app --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open:

- Frontend: http://127.0.0.1:8501
- Swagger API: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

## Retrain and test

```powershell
python scripts/train_model.py
python scripts/evaluate_robustness.py
python -m pytest -q
```

`data/mnist.npz` is the canonical 60k/10k file from TensorFlow's public MNIST
mirror. The two course CSVs are retained as the small comparison dataset.

## API examples

Upload canvas PNG:

```python
import requests

with open("canvas.png", "rb") as image:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        files={"img": image},
    )
print(response.json())
```

Normalized 784-pixel JSON:

```python
requests.post(
    "http://127.0.0.1:8000/predict/normalized",
    json={"image": pixels},
)
```

## Docker

```bash
docker compose up --build
```

This starts `mnist-backend` on 8000 and `mnist-frontend` on 8501. Docker CLI is
not installed on the current Windows machine, so the compose files were
validated structurally but not built here.
