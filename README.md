# Detecting AI-Generated vs Real Images Using CNNs

This project trains and compares two CNN models for binary image classification:
- `basic` CNN: shallow baseline model
- `advanced` CNN: deeper model with batch normalization and stronger regularization

The task is to classify images as:
- `ai`
- `real`

## 1. Project Structure

```text
.
|-- data/
|   |-- train/
|   |   |-- ai/
|   |   `-- real/
|   |-- val/
|   |   |-- ai/
|   |   `-- real/
|   `-- test/
|       |-- ai/
|       `-- real/
|-- outputs/
|   |-- checkpoints/
|   |-- figures/
|   `-- metrics/
|-- scripts/
|   |-- train_models.py
|   |-- evaluate_clean.py
|   `-- evaluate_robustness.py
|-- src/
|   |-- config.py
|   |-- data.py
|   |-- models.py
|   |-- train.py
|   |-- evaluate.py
|   `-- robustness.py
`-- requirements.txt
```

## 2. Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## 3. Train Models

```bash
python -m scripts.train_models
```

This saves:
- model checkpoints in `outputs/checkpoints/`
- training metrics JSON in `outputs/metrics/`
- report-ready figures in `outputs/figures/`:
	- `class_distribution.png`
	- `training_curves_basic.png`
	- `training_curves_advanced.png`
	- `best_val_accuracy_comparison.png`

## 4. Evaluate on Clean Test Set

```bash
python -m scripts.evaluate_clean
```

This saves:
- evaluation metrics JSON (`eval_*_clean.json`)
- confusion matrices in `outputs/figures/`

## 5. Robustness Tests (Blur/Noise/Resize)

```bash
python -m scripts.evaluate_robustness
```

This runs test-time corruption experiments and saves per-corruption metrics plus:
- `outputs/metrics/robustness_summary.json`
- `outputs/figures/robustness_comparison.png`

## 6. Start Over (Fresh Results)

If you updated your dataset and want to regenerate everything from scratch, run:

```bash
python -c "import shutil; shutil.rmtree('outputs', ignore_errors=True)"
python -m scripts.train_models
python -m scripts.evaluate_clean
python -m scripts.evaluate_robustness
```

This will recreate all checkpoints, metrics, and figures using the current data folders.

## 7. Notes for Your Course Project

This code directly supports deep learning/computer vision topics:
- CNN architecture comparison (baseline vs deeper network)
- regularization (dropout + weight decay)
- optimization with mini-batch training
- robustness analysis against image degradations (blur/noise/resize)
- confusion matrix and failure-case analysis foundation

## 8. Dataset Requirement

Place images in class folders exactly as:
- `data/train/ai`, `data/train/real`
- `data/val/ai`, `data/val/real`
- `data/test/ai`, `data/test/real`

Images can be `.jpg`, `.jpeg`, or `.png`.
