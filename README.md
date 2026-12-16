# Capsule Defect Localization Under Simulated Lighting Changes — research website

Computer Vision final project by Zuhra Rahimova (230104), Fotima Rahimova (230108) and Aziza Hamidova (230268).

A small React website with a FastAPI backend. It runs **real inference** with the two fitted PatchCore
models from `Capsule_PatchCore_Reviewed.ipynb` (baseline and brightness + contrast augmented) and shows the
recorded seed-42 results. Nothing is trained by the website.

```
capsule-site/
├── README.md
├── backend/                     Python, FastAPI
│   ├── app.py                   API routes and request validation
│   ├── inference.py             model loading, preprocessing, overlays (mirrors the notebook)
│   ├── examples.py              dataset examples by server-side ID, reference masks
│   ├── config.py                paths, limits, CORS (all overridable by environment variables)
│   ├── requirements.txt
│   ├── .env.example
│   ├── models/                  ← put capsule_baseline.pt, capsule_augmented.pt, heatmap_max.npy here
│   ├── examples/                MVTec AD capsule test images, masks, manifest.json
│   ├── scripts/fetch_examples.py   optional: download example images from the notebook's data source
│   └── tests/test_backend.py
└── frontend/                    React + Vite, plain CSS
    ├── package.json
    ├── .env.example             VITE_API_URL
    ├── index.html
    └── src/
        ├── App.jsx              header and page sections
        ├── api.js               calls to the backend
        ├── styles.css
        ├── data/results.js      the recorded Pixel AP table (fixed numbers)
        └── components/          Demo, HeatmapLegend, Results, BarChart, Method, Limitations, Team
```

## 1. Requirements

- Python 3.10–3.12 (tested with 3.12.4)
- Node.js 18 or newer (tested with 22.24)
- About 1.5 GB of disk for PyTorch and anomalib. A GPU is optional: without CUDA the backend runs on CPU,
  and each analysis takes a few seconds instead of a fraction of a second.

## 2. Place the model files

Download `capsule_progress_backup.zip` from the notebook (section 16) and copy these files into `backend/models/`:

| File | Created in the notebook by | Required |
|---|---|---|
| `capsule_baseline.pt` | `torch.save(network.state_dict(), "/content/capsule_baseline.pt")` (section 8) | yes |
| `capsule_augmented.pt` | `torch.save(augmented_network.state_dict(), ...)` (section 13) | yes |
| `heatmap_max.npy` | `np.save("/content/heatmap_max.npy", heatmap_max)` (section 18) | recommended |

`heatmap_max.npy` is not part of the backup ZIP, so download it from `/content` separately.
If it is missing, the backend uses the value the notebook printed, **23.174863815307617**
("Shared heatmap scale", the 99.5th percentile of both models' scores on the 44 normal validation images).
The page shows which source was used.

The checkpoints are state dictionaries, not whole models. The backend builds the same anomalib 2.7.1
`Patchcore(backbone="wide_resnet50_2", layers=["layer2", "layer3"])` network, gives its empty `memory_bank`
buffer the saved shape (13,720 × 1,536), and loads the state dictionary with `strict=True`.
Each checkpoint also holds every WideResNet50-2 weight, so **no ImageNet weights are downloaded** at startup
(the network is built with `pre_trained=False`, then all weights are replaced by the checkpoint).
Model files stay in `backend/models/` and are never served to the browser.

## 3. Dataset examples (optional)

`backend/examples/` already contains 7 MVTec AD capsule **test** images (2 normal, crack, scratch, poke,
faulty imprint, squeeze) with their ground-truth masks. They were downloaded with
`python scripts/fetch_examples.py` from the Hugging Face mirror the notebook uses (`TheoM55/mvtec_all_objects_split`,
split `capsule.test`); the number in each ID is the notebook's test index (e.g. `crack_000` = `test/crack/000.png`).

To use other images, add them to `examples/images/` and `examples/masks/` and list them in
`examples/manifest.json`:

```json
{"examples": [
  {"id": "crack_000", "defect_type": "crack", "image": "images/crack_000.png",
   "mask": "masks/crack_000_mask.png", "source": "MVTec AD capsule, test split, notebook index 000"},
  {"id": "good_067", "defect_type": "good", "image": "images/good_067.png", "mask": null, "source": "..."}
]}
```

A defective example without a mask file is skipped and reported by `/health` and `/examples`.
MVTec AD is licensed CC BY-NC-SA 4.0 (non-commercial use).

## 4. Run the backend

```bash
cd capsule-site/backend
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --port 8000
```

The models load once in the background, which takes about 5–20 s. Check http://localhost:8000/health:
`"status": "ready"` means both models are loaded; `"error"` includes the reason (for example a missing checkpoint).

Settings come from environment variables (see `backend/.env.example`; no secrets are needed):
`CAPSULE_ALLOWED_ORIGINS`, `CAPSULE_MODELS_DIR`, `CAPSULE_EXAMPLES_DIR`, `CAPSULE_DEVICE`, `CAPSULE_MAX_UPLOAD_MB`.
Example: `CAPSULE_DEVICE=cpu uvicorn app:app --port 8000`.

## 5. Run the frontend

```bash
cd capsule-site/frontend
cp .env.example .env                  # change VITE_API_URL if the backend is not on localhost:8000
npm install
npm run dev
```

Open http://localhost:5173. For a static build: `npm run build` (output in `frontend/dist/`). If the site is served
from another address, add that origin to `CAPSULE_ALLOWED_ORIGINS`.

## 6. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | `status` (`loading` / `ready` / `error`), `error`, `device`, `memory_bank_sizes`, `display_scale` {vmin, vmax, source, colormap}, `examples_available`, `example_problems` |
| GET | `/examples` | `{"examples": [{id, defect_type, is_normal, source}], "problems": [...]}`. No file paths are exposed. |
| GET | `/examples/{id}/image` | PNG thumbnail of an example (max 320 px) |
| POST | `/analyze` | Run both models |

`POST /analyze` takes `multipart/form-data` with **either** `image` (PNG/JPEG file, ≤ 10 MB) **or** `example_id`
(an ID from `/examples`), plus `brightness` and `contrast` (0.6–1.4, default 1.0). Response:

```json
{
  "source": "upload | example",
  "example": {"id": "...", "defect_type": "crack", "is_normal": false, "source": "..."} | null,
  "brightness": 1.2, "contrast": 1.0,
  "adjusted_image": "data:image/png;base64,...",      // 224×224, after adjustment, resize and crop
  "baseline":  {"overlay": "data:image/png;base64,...", "image_score": 31.2, "map_max": 35.0, "saturated": true},
  "augmented": {"overlay": "...", "image_score": ..., "map_max": ..., "saturated": ...},
  "reference_mask": "data:image/png;base64,..." | null,   // null for uploads, never generated
  "display_scale": {"vmin": 0, "vmax": 23.17, "source": "...", "colormap": "inferno", "overlay": "0.6 x image + 0.4 x heatmap"},
  "device": "cpu", "inference_seconds": 1.8
}
```

Errors: 422 (no image / both inputs / slider out of range / undecodable file), 413 (too large), 415 (not PNG or JPEG),
404 (unknown example ID), 503 (models not loaded, with the reason). `image_score` and `map_max` are raw PatchCore
scores, not probabilities.

## 7. Main functions

**backend/inference.py**
- `adjust_lighting(image, brightness, contrast)`: the notebook's alteration: `clip(pixels × brightness)`, then
  `clip(contrast × (pixels − mean) + mean)` with one scalar mean, rounded to `uint8`. Applied before resizing.
- `crop_view(image)`: Resize (256, 256), then center crop (224, 224), the notebook's `display_transform`.
  Masks use nearest-neighbour.
- `to_model_tensor(image)`: `crop_view` + `ToTensor` + ImageNet normalization, the notebook's `transform`.
  This is the only preprocessing; the network is called directly, so nothing is normalized twice.
- `build_network()` / `load_network(path)`: create the anomalib PatchCore network and load a state dictionary
  (including the memory bank), then `eval()`.
- `overlay_heatmap(view, score_map, heatmap_max)`: `clip(score_map / heatmap_max, 0, 1)` → inferno →
  `0.6 × image + 0.4 × colors × 255`. Same fixed scale for both models; nothing is normalized per image.
- `PatchCoreModels.load()` loads both models once at startup and records any error.
  `PatchCoreModels.analyze(...)` is the notebook's `analyze_capsule`, run under `torch.inference_mode()`.

**backend/examples.py**
- `load_examples()` reads `manifest.json`, keeps paths inside the examples folder, and rejects defective examples without masks.
- `reference_mask(example)` resizes and crops the ground-truth mask like the image; normal images get an empty mask.

**backend/app.py**: the routes above, slider/upload validation, and restricted CORS.

**frontend/src/components/Demo.jsx**: polls `/health` for the connection status, handles upload or example choice,
the sliders, Analyze and Reset, and shows the three result panels, legend and reference mask.
`Results.jsx` + `BarChart.jsx` draw the recorded table and a grouped SVG bar chart (0–1 axis).

## 8. Tests

```bash
cd capsule-site/backend
python -m pytest -q
```

Tests that need the checkpoints are skipped when `backend/models/` is empty.

## 9. Verification checklist

| # | Check | Expected |
|---|---|---|
| 1 | Normal dataset example (`good_067`), 1.0 / 1.0 | Three panels; reference mask is empty; ground truth "Normal" |
| 2 | Defective example (`crack_000`) | Mask shows the crack; ground truth "crack" |
| 3 | Brightness 1.2 → Analyze | Adjusted input is brighter; panels note 1.2 |
| 4 | Contrast 1.2 → Analyze | Adjusted input has higher contrast |
| 5 | Reset adjustments | Both sliders return to 1.0; results show the "sliders changed" notice until re-analyzed |
| 6 | Upload tab, Analyze without a file | Message "Please upload a PNG or JPEG capsule image first." |
| 7 | Stop the backend | Status "Model not connected"; Analyze disabled |
| 8 | Upload an arbitrary photo | "Reference mask unavailable" plus the out-of-scope explanation |

## 10. What has been tested (15 Dec 2026)

Tested without the team's real checkpoints, which were not available:
- Backend tests: 12 passed and 5 skipped without checkpoints; 17 passed with **test-only** checkpoints. Those were
  built in the same format from 5 training images, are not included here, and are not the team's models.
- The loader reproduces a saved PatchCore network exactly: anomaly-map and score differences were 0.0 after a
  save/load round trip. The network built with the notebook's `pre_processor` has the same 260 state-dict keys.
- In the browser (with the test-only checkpoints): checklist items 1–8 above, a corrupt PNG, the results table and
  chart values, a 1366 × 768 laptop layout and a 375 px mobile layout.
- Not yet tested: the real `capsule_baseline.pt` / `capsule_augmented.pt` (loading, memory bank 13,720 × 1,536,
  and what the heatmaps look like) and a real `heatmap_max.npy`; CUDA (only CPU was used); Windows.
