# Model Documentation — Gastrointestinal Endoscopy Classifier

## 1. Architecture Overview

- **Backbone:** `torchvision.models.efficientnet_b0` initialized with `EfficientNet_B0_Weights.IMAGENET1K_V1` pretrained weights.
- **Classifier Head:** Replaced for 4-class classification (`Normal`, `Polyps`, `Esophagitis`, `Ulcerative Colitis`) using:
  - `nn.Dropout(p=0.2, inplace=True)`
  - `nn.Linear(in_features=1280, out_features=4)`
- **Module Implementation:** [`ml-model/src/model.py`](../ml-model/src/model.py)

---

## 2. Preprocessing & Augmentation Pipeline

Implemented in [`ml-model/src/preprocessing.py`](../ml-model/src/preprocessing.py):

- **Validation & RGB Conversion (`validate_and_convert_rgb`):**
  - Rejects unreadable/corrupted images, images smaller than `16x16` px, and degenerate/blank images (`min_channel_std < 1.0`).
  - Converts all valid images to `RGB`.
- **Training Transforms (`get_train_transforms`):**
  - Resize to `224 x 224`
  - Random horizontal flip (`p=0.5`) and random vertical flip (`p=0.5`)
  - Random rotation (`±15°`)
  - Mild `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10)` (hue jitter omitted to preserve mucosal color fidelity)
  - `ToTensor()` + ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- **Validation / Test / Inference Transforms (`get_eval_transforms`):**
  - Resize to `224 x 224`
  - `ToTensor()` + ImageNet normalization

---

## 3. Training Strategy & Configuration

Implemented in [`ml-model/src/train.py`](../ml-model/src/train.py) and [`ml-model/src/config.py`](../ml-model/src/config.py):

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| `IMAGE_SIZE` | `224` | Input spatial resolution (`224 x 224`) |
| `BATCH_SIZE` | `32` | Mini-batch size |
| `EPOCHS` | `15` | Total maximum epochs |
| `WARMUP_EPOCHS` | `3` | Phase 1 frozen-backbone classifier warmup epochs |
| `LEARNING_RATE` | `0.0001` | Phase 2 backbone fine-tuning LR (`head_learning_rate=0.001` in Phase 1) |
| `WEIGHT_DECAY` | `0.0001` | `AdamW` decoupled weight decay |
| `EARLY_STOPPING_PATIENCE` | `5` | Epochs without validation loss improvement before stopping |
| `RANDOM_SEED` | `42` | Seed across Python, NumPy, and PyTorch |

### Optimization Details

- **Two-Phase Transfer Learning:**
  1. **Phase 1 (Epochs 1–3):** Backbone weights frozen; only the 4-class classifier head is trained with `AdamW` (`lr=1e-3`).
  2. **Phase 2 (Epochs 4–15):** Full network unfrozen; feature extractor trained at `LEARNING_RATE` (`1e-4`) and classifier head at `2 * LEARNING_RATE` (`2e-4`) with `CosineAnnealingLR`.
- **Class Imbalance Handling:** `CrossEntropyLoss` weighted by balanced class weights (`sklearn.utils.class_weight.compute_class_weight`) computed strictly from the **training** split.
- **Hardware & Precision:** Automatic CUDA detection (supporting Google Colab T4 GPU) with `torch.amp` mixed precision enabled on CUDA and clean CPU fallback when GPU is unavailable.
- **Checkpoint Contents (`/content/checkpoints/best_efficientnet_b0.pt`):**
  - `model_state_dict`, `class_names`, `class_to_idx`, `idx_to_class`, `image_size`, `normalization`, `architecture`, `training_config`, `best_val_metrics`, and `history`.

---

## 4. Evaluation & Inference

- **Evaluation (`ml-model/src/evaluate.py`):** Evaluates the saved best checkpoint strictly on the untouched 15% test split, reporting Accuracy, Balanced Accuracy, Macro/Weighted Precision, Recall, F1-score, per-class metrics, Confusion Matrix, and Multiclass One-vs-Rest ROC-AUC (when all classes are present).
- **Single-Image Prediction (`ml-model/src/predict.py`):** `predict_image(image_path, model_checkpoint)` loads the saved model and exact training preprocessing parameters, validates and converts the input image to RGB, runs `torch.no_grad()` inference, and returns `predicted_class`, `probabilities`, `confidence`, and an explicit clinical disclaimer.

---

## 5. Limitations & Responsible Use

1. **No Patient-Level Split Guarantee:** Because Kvasir-VQA lacks patient IDs, image-level deduplication cannot prevent frames from the same patient/procedure appearing across splits.
2. **Closed-World 4-Class Assumption:** Inputs containing surgical instruments (`Instrument` was excluded), out-of-distribution artifacts, or other GI pathologies are forced into one of the four trained softmax classes.
3. **Not a Clinical Diagnostic Device:** Softmax confidence scores measure relative model evidence over the four classes and **must never be interpreted as clinical diagnostic certainty**.
4. **Metrics Not Fabricated:** Actual training, validation, and test metrics are generated only when the user executes Notebooks 03 and 04 on Google Colab (with T4 GPU recommended) or a local GPU/CPU environment.
