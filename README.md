# Malaria Parasite Detection in Blood Cell Images
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khaled-adam/malaria-parasite-detection/blob/main/demo.ipynb)

An end-to-end deep learning and computer vision pipeline for classifying thin blood smear cell images as **Parasitized** or **Uninfected**, built with TensorFlow/Keras on the NIH Malaria dataset.

> **Disclaimer:** This project is strictly for educational and research purposes. It is **not** a certified medical device or clinical diagnostic tool.

---

## Key Engineering Highlights

* **Leakage-free splitting:** Extracted `patient_id` from filenames and used `StratifiedGroupKFold` so images from the same patient never appear across train, validation, and test splits.
* **Controlled architecture comparison:** Benchmarked three models under the same `tf.data` pipeline (`128x128` input) and evaluation protocol:
  1. **Baseline CNN** (1,142,081 parameters)
  2. **Improved CNN** (406,369 parameters)
  3. **EfficientNetB0** transfer learning + fine-tuning (4,050,852 parameters)
* **Recall-aware threshold tuning:** Selected each model's decision threshold on the validation set targeting `97%` recall, since missing an infected cell (false negative) is typically the costlier error in screening workflows.
* **Uncertainty & explainability:** Includes patient-level error analysis, 1,000-resample patient-level bootstrap 95% confidence intervals (Section 7.1 of the notebook), and Grad-CAM visualizations.

---

## Dataset

* **Source:** US National Institutes of Health (NIH) Malaria Dataset (via Kaggle).
* **Size:** 27,558 cell images (balanced between `Parasitized` and `Uninfected`), spanning roughly 200 patients estimated from filenames.
* **Preprocessing:** Duplicate nested archive folder skipped cleanly; images resized to `128x128`. The dataset is **not** redistributed in this repository—download it directly via Kaggle using your own credentials.
* **Test set composition (unseen patients):** 3,574 images (`2,001` Uninfected, `1,573` Parasitized).
* **Demo samples:** A small set of unseen test cell images (from the patient-level test split) is included in `samples/` solely for quick testing in the Gradio demo—not the full dataset.
---

## Model Training Summary

* **Baseline CNN:** Stopped early at Epoch 9/25; training loss dropped to `0.0542` (`accuracy: 0.9816`, `auc: 0.9976`) while validation loss rose from `0.1366` (Epoch 6) to `0.1820` (Epoch 9, `val_accuracy: 0.9515`, `val_auc: 0.9851`), showing clear overfitting.
* **Improved CNN:** Completed all 25/25 epochs with tight train/validation convergence (Epoch 25: `loss: 0.0976`, `accuracy: 0.9649`, `auc: 0.9928`, `val_loss: 0.1076`, `val_accuracy: 0.9624`, `val_auc: 0.9911`).
* **EfficientNetB0:** Fine-tuning raised validation AUC from ~`0.972` after Phase 1 to ~`0.985` by the end of training (final epoch: `loss: 0.1263`, `accuracy: 0.9531`, `auc: 0.9895`, `val_loss: 0.1521`, `val_accuracy: 0.9473`, `val_auc: 0.9848`). Despite having ~10x more parameters than Improved CNN, it did not outperform the smaller custom CNNs—likely due to domain mismatch between `128x128` blood smear cells and ImageNet photos, frozen batch normalization layers, and a short fine-tuning schedule.

---

## Evaluation Results (Test Set — Unseen Patients)

The best model was selected by **validation ROC-AUC** (`Improved CNN`: `0.9914`).

| Model | Parameters | Val ROC-AUC | Threshold | Accuracy | Recall | Specificity | Precision | F1 | ROC-AUC | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline CNN** | 1,142,081 | 0.9892 | 0.3060 | 0.9398 | 0.9498 | 0.9320 | 0.9166 | 0.9329 | 0.9830 | 0.9830 |
| **Improved CNN** *(selected)* | **406,369** | **0.9914** | 0.1851 | **0.9457** | 0.9409 | **0.9495** | **0.9361** | **0.9385** | **0.9863** | **0.9846** |
| **EfficientNetB0** | 4,050,852 | 0.9854 | 0.1732 | 0.9068 | **0.9644** | 0.8616 | 0.8456 | 0.9011 | 0.9804 | 0.9802 |

### Confusion Matrix Counts (Test Set: 3,574 images)

| Model | TN (Uninfected) | FP (False Alarm) | FN (Missed Infected) | TP (Parasitized) |
| :--- | ---: | ---: | ---: | ---: |
| **Baseline CNN** | 1,865 | 136 | 79 | 1,494 |
| **Improved CNN** | 1,900 | 101 | 93 | 1,480 |
| **EfficientNetB0** | 1,724 | 277 | 56 | 1,517 |

### Selected Model (`Improved CNN`) Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **Uninfected** | 0.9533 | 0.9495 | 0.9514 | 2,001 |
| **Parasitized** | 0.9361 | 0.9409 | 0.9385 | 1,573 |
| **Accuracy** | | | **0.9457** | 3,574 |
| **Macro avg** | 0.9447 | 0.9452 | 0.9450 | 3,574 |
| **Weighted avg** | 0.9458 | 0.9457 | 0.9457 | 3,574 |

---

## Visualizations

### Training Curves

**Baseline CNN**
<img width="1738" height="410" alt="image" src="https://github.com/user-attachments/assets/eeed1191-0b50-4a87-ab84-6e088b6608f5" />

**Improved CNN**
<img width="1711" height="398" alt="image" src="https://github.com/user-attachments/assets/c3affe11-4b19-4aa5-bc17-1b587bd124d4" />

**EfficientNetB0**
<img width="1721" height="420" alt="image" src="https://github.com/user-attachments/assets/079125d5-46ae-4297-a713-a7d208063345" />

### Confusion Matrices
<img width="1708" height="482" alt="image" src="https://github.com/user-attachments/assets/090473e2-cb9e-4e45-a010-18da27eca850" />

### Patient-Level Infection Estimation
<img width="570" height="586" alt="image" src="https://github.com/user-attachments/assets/531278e7-3756-4857-8dea-1d6cc3e001dc" />

---
## Interactive Web Interface (Gradio)

A simple **Gradio** web interface (`app.py`) is included to test the trained **Improved CNN** model on uploaded blood cell images.

<img width="1320" height="395" alt="image" src="https://github.com/user-attachments/assets/690c1af1-786f-4262-8f21-e4af0d83fc53" />
<img width="1282" height="347" alt="Screenshot 2026-12-17 185505" src="https://github.com/user-attachments/assets/a6c22850-6d61-4288-9e33-3d5bdfa916c7" />


To run locally: install `requirements.txt`, place `improved_cnn.keras` next to `app.py`, and run `python app.py`.
--
## Key Takeaways & Error Analysis

* **Small custom CNN wins on efficiency and balance:** `Improved CNN` outperforms `Baseline CNN` by `+0.0033` test ROC-AUC while using roughly **2.8x fewer parameters**, and achieves stronger accuracy, specificity, precision, and AUC than `EfficientNetB0` with **~10x fewer parameters**.
* **Threshold shift across unseen patients:** Although all models met the `97%` recall target on the validation set, none reached it on the unseen test patients (highest was `96.44%` for `EfficientNetB0`, achieved via a low `0.1732` threshold that pushed specificity down to `86.16%` and generated 277 false alarms). A threshold tuned on one group of patients does not transfer identically to new patients.
* **Patient-level infection estimation:** Aggregating predictions per test patient yielded a **Mean Absolute Error (MAE) of `3.3%`** between actual and predicted infected cell fractions (with one notable outlier patient where actual ≈ `0.23` and predicted ≈ `0.56`).

---

## How to Run

1. Open `Malaria_Detection_Project_updated.ipynb` in **Google Colab** (recommended: enable a GPU runtime) or locally with Jupyter/VS Code.
2. Provide your own Kaggle API credentials (`kaggle.json`) to download the dataset—**never commit `kaggle.json` to version control**.
3. Run all cells sequentially to reproduce data splitting, training, evaluation, bootstrap confidence intervals, and Grad-CAM visualizations.

---

## Repository Security & Hygiene

Sensitive credentials, raw dataset archives, and large artifacts are excluded via `.gitignore`:

```text
kaggle.json
malaria_data/
*.zip
*.h5
*.keras
.ipynb_checkpoints/
__pycache__/
```

## Author

**Khaled Adam**  
[GitHub](https://github.com/khaled-adam)|[LinkedIn](https://www.linkedin.com/in/khaled-ahmed-a9951a250)
