# Dataset Documentation — Kvasir-VQA (`SimulaMet-HOST/Kvasir-VQA`)

## 1. Overview & Source

- **Dataset Name:** Kvasir-VQA
- **Hugging Face Dataset ID:** `SimulaMet-HOST/Kvasir-VQA`
- **Hugging Face URL:** https://huggingface.co/datasets/SimulaMet-HOST/Kvasir-VQA
- **Official Documentation:** https://datasets.simula.no/kvasir-vqa/
- **Split Used:** `raw`
- **License:** **CC BY-NC 4.0** (Attribution-NonCommercial 4.0 International)

### Required Citation

> Gautam et al., "Kvasir-VQA: A Text-Image Pair GI Tract Dataset", 2024.  
> DOI: https://doi.org/10.1145/3689096.3689458

---

## 2. Streaming Access Policy

The dataset is accessed programmatically using Hugging Face `datasets` in streaming mode:

```python
from datasets import load_dataset

stream = load_dataset("SimulaMet-HOST/Kvasir-VQA", split="raw", streaming=True)
```

### Important Bandwidth & Storage Notes

- **Streaming still transfers network data:** `streaming=True` reads underlying Parquet/shard files progressively over HTTP as rows are iterated. It avoids downloading and extracting the entire ~1.55 GB archive upfront, and allows stopping early or keeping only selected images on disk, **but reading through shards still transfers shard data over the network**.
- **No silent full-download fallback:** `ml-model/src/dataset.py` (`load_kvasir_vqa_stream`) strictly enforces `streaming=True` and raises `StreamingDatasetError` if streaming fails instead of silently downloading the full dataset.
- **No dataset files in GitHub or Google Drive:** Extracted images and split manifests are written only to temporary runtime storage (e.g., `/content/gastro_data` on Google Colab) and are excluded via `.gitignore`.

---

## 3. Schema & Classification Target

Expected Kvasir-VQA `raw` columns (validated at runtime in `validate_stream_schema`):

| Column | Role in Pipeline | Description |
| :--- | :--- | :--- |
| `image` | Model input | Endoscopic image (`PIL.Image.Image`) |
| `source` | **Classification target** | Image category / clinical finding label |
| `img_id` | Deduplication key | Unique image identifier shared across multiple QA rows |
| `question` | Exploratory metadata only | Visual question text (not used as classification target) |
| `answer` | Exploratory metadata only | Answer text (not used as classification target) |

---

## 4. Categories & Target Classes

Kvasir-VQA comprises approximately 58,849 question-answer rows across ~6,500 unique endoscopic images spanning five `source` categories:

| Category (`source`) | Approximate Unique Images | Initial Experiment Status |
| :--- | :--- | :--- |
| `Normal` | ~2,500 | **Included** (Target Class 0) |
| `Polyps` | ~1,000 | **Included** (Target Class 1) |
| `Esophagitis` | ~1,000 | **Included** (Target Class 2) |
| `Ulcerative Colitis` | ~1,000 | **Included** (Target Class 3) |
| `Instrument` | ~1,000 | **Excluded initially** |

> Exact counts, unique `source` values, image dimensions, and image formats are verified dynamically in `notebooks/01_dataset_exploration.ipynb`.

---

## 5. Deduplication, Sampling & Leakage Prevention

1. **Image-Level Deduplication (`img_id`):** Because multiple question-answer rows reference the same endoscopic image, rows are deduplicated by `img_id` before any image saving or train/validation/test splitting. Repeated QA rows can never leak across splits.
2. **Configurable Sampling (`MAX_IMAGES_PER_CLASS`):**
   - Development/debugging default: `MAX_IMAGES_PER_CLASS = 300` (using reproducible seeded reservoir sampling with `RANDOM_SEED = 42`, or optional `early_stop` mode).
   - Full-experiment mode: `MAX_IMAGES_PER_CLASS = None`.
3. **Stratified Splitting (`70% / 15% / 15%`):**
   - Stratified on `source` labels with `RANDOM_SEED = 42`.
   - Zero `img_id` overlap is asserted both during split creation and when splits are reloaded.
4. **Known Limitation — No Patient Identifiers:**
   - Kvasir-VQA does not include patient or procedure identifiers. Therefore, **image-level separation by `img_id` does not guarantee patient-level separation** across splits; multiple frames from the same clinical procedure could exist in different splits.
5. **Non-Clinical / Non-Commercial Limitations:**
   - Released under **CC BY-NC 4.0** (non-commercial research only).
   - Cannot be interpreted as clinical diagnostic certainty.
