# blockchain-gastro-ai
A secure AI-powered healthcare framework that uses deep learning to classify gastrointestinal diseases from endoscopic images, blockchain to ensure clinical record integrity, and traceable access management to maintain secure and transparent patient data handling.

## Project Title
**A Secure Blockchain-Enabled Deep Learning Framework for Gastrointestinal Disease Classification and Clinical Data Management**

> **Scope of Current Implementation:** This repository includes the complete **Deep Learning & Data Pipeline** (`ml-model/`, `notebooks/`, `docs/`) and the **Python + Django Full-Stack Web Application** (`webapp/`), providing EfficientNet-B0 endoscopic image inference, Grad-CAM localization, Colab checkpoint management, role-based clinician access, and a SHA-256 + HMAC cryptographic blockchain integrity ledger.

---

## Repository Structure

```text
blockchain-gastro-ai/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_image_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
├── ml-model/
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── dataset.py
│   │   ├── preprocessing.py
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   └── requirements.txt
├── webapp/
│   ├── manage.py
│   ├── requirements.txt
│   ├── gastro_ai/          # Django settings, URLs, WSGI/ASGI
│   ├── apps/
│   │   ├── accounts/       # Role-based clinician/researcher/auditor auth
│   │   ├── diagnosis/      # EfficientNet-B0 inference, Grad-CAM, case records & REST API
│   │   └── blockchain/     # SHA-256 + HMAC integrity ledger & traceable access logs
│   ├── templates/          # Django HTML frontend
│   └── static/             # CSS & interactive JS
├── docs/
│   ├── dataset_documentation.md
│   └── model_documentation.md
├── .gitignore
└── README.md
```

---

## Dataset & Streaming Design

- **Dataset:** [`SimulaMet-HOST/Kvasir-VQA`](https://huggingface.co/datasets/SimulaMet-HOST/Kvasir-VQA) (`split="raw"`, `streaming=True`)
- **Documentation:** https://datasets.simula.no/kvasir-vqa/
- **Target Classes (4):** `Normal`, `Polyps`, `Esophagitis`, `Ulcerative Colitis` (`Instrument` is excluded in the initial classification experiment)
- **Classification Target:** `source` column (not `question` or `answer`), deduplicated by `img_id` before any train/val/test splitting.
- **Storage Hygiene:** Streaming avoids downloading the full 1.55 GB dataset upfront (though streaming still transfers shard bytes over the network as rows are read). Selected images and checkpoints are stored only in temporary Colab paths (`/content/gastro_data` and `/content/checkpoints`) and are excluded from GitHub via `.gitignore`.

### Dataset License & Citation

Kvasir-VQA is released under **CC BY-NC 4.0**.

> Gautam et al., "Kvasir-VQA: A Text-Image Pair GI Tract Dataset", 2024.  
> DOI: https://doi.org/10.1145/3689096.3689458

---

## Google Colab Execution Order

Run the four notebooks sequentially in Google Colab (recommended runtime: **T4 GPU**, with automatic CPU fallback):

1. [`notebooks/01_dataset_exploration.ipynb`](notebooks/01_dataset_exploration.ipynb) — Environment/GPU check, streaming schema validation, `source` & `img_id` exploration, sample images, and class distribution charts.
2. [`notebooks/02_image_preprocessing.ipynb`](notebooks/02_image_preprocessing.ipynb) — Progressive streaming extraction (`MAX_IMAGES_PER_CLASS = 300` by default, or `None` for full run), RGB & quality validation, stratified `70/15/15` splitting with zero `img_id` overlap, and transform verification.
3. [`notebooks/03_model_training.ipynb`](notebooks/03_model_training.ipynb) — EfficientNet-B0 transfer learning (head warmup + fine-tuning), class-weighted `CrossEntropyLoss`, `AdamW`, cosine LR scheduling, early stopping, mixed precision (`torch.amp`), and checkpoint saving to `/content/checkpoints/`.
4. [`notebooks/04_model_evaluation.ipynb`](notebooks/04_model_evaluation.ipynb) — Untouched test-set evaluation (accuracy, balanced accuracy, macro/weighted precision/recall/F1, confusion matrix, ROC-AUC), training/validation curves, and single-image `predict_image()` demo.

---

## Modular Python Usage

```python
from src.config import ExperimentConfig
from src.dataset import load_saved_splits
from src.train import train_model
from src.evaluate import evaluate_model_on_test
from src.predict import predict_image

# Single-image inference example (after training a checkpoint)
result = predict_image(
    image_path="/content/gastro_data/images/polyps/example.jpg",
    model_checkpoint="/content/checkpoints/best_efficientnet_b0.pt",
)
print(result["predicted_class"], result["confidence"])
```

---

## Web Application (Python + Django)

The `webapp/` directory provides a full-stack **Python + Django** clinical portal and REST API backed by the `ml-model/src/` EfficientNet-B0 pipeline:

1. **Create and activate a virtual environment, then install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r webapp\requirements.txt
   ```
2. **Initialize the database and create an initial account:**
   ```powershell
   python webapp\manage.py makemigrations accounts diagnosis blockchain
   python webapp\manage.py migrate
   python webapp\manage.py createsuperuser
   ```
3. **Load your Google Colab-trained checkpoint (`best_efficientnet_b0.pt`):**
   - Copy `/content/checkpoints/best_efficientnet_b0.pt` from Google Colab into `checkpoints\best_efficientnet_b0.pt`, **or** upload it directly from the browser on the **Model & Colab Checkpoint** page (`/model-status/`).
4. **Run the Django server:**
   ```powershell
   python webapp\manage.py runserver
   ```
   Open `http://127.0.0.1:8000/`.

---

## Clinical Disclaimer & Limitations

- **Research Prototype Only:** Model confidence scores represent softmax probabilities over the four trained classes and **must not be interpreted as clinical diagnostic certainty**.
- **Patient-Level Leakage Caveat:** Kvasir-VQA provides `img_id` but no patient identifiers; deduplication prevents repeated QA-row leakage across splits, not necessarily patient-level overlap.
- **Additional Documentation:** See [`docs/dataset_documentation.md`](docs/dataset_documentation.md) and [`docs/model_documentation.md`](docs/model_documentation.md).
