# OCHESAF

Code and results for our journal paper on PPE compliance detection and injury
severity prediction, with detection classes chosen against Philippine injury
statistics.

Group 1 — Department of Computer Engineering

## What this does

Two separate things that the paper evaluates independently:

**Vision.** Trains YOLOv8n and YOLOv8s on a PPE dataset, then trains four
classifiers (a CNN built from scratch, MobileNetV3-Small, ResNet50,
EfficientNet-B0) on cropped PPE regions to tell compliant from non-compliant.
We run the classification twice, once for helmets and once for gloves, because
PSA data says hand injuries are 39.1% of Philippine lost-workday cases and we
wanted a number for that specifically.

**Tabular.** Trains five models on OSHA incident records to predict whether an
injury involved an amputation, then uses SHAP to see which features matter.

## Data

We did not collect any of this ourselves. Both sources are public.

| Source | What | Size | Licence |
|---|---|---|---|
| Safety_PPE v20, Roboflow Universe | PPE images, 11 classes | 11,176 images / 53,960 instances | CC BY 4.0 |
| OSHA Severe Injury Reports | US incident records | 105,996 rows | Public domain |

Safety_PPE: https://universe.roboflow.com/safety-jmser/safety_ppe
OSHA SIR: https://www.osha.gov/severe-injury-reports

The images and the CSV are not in this repo. The script downloads the dataset
from Roboflow, and the OSHA file has to be downloaded manually (see below).

## Running it

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install "ultralytics>=8.3.0" xgboost lightgbm shap ImageHash timm pandas ^
            matplotlib scikit-learn pyyaml opencv-python tabulate roboflow
```

Python 3.12. Not 3.14 — the CUDA wheels were not available for it when we
tried, and you end up on a CPU-only build without realising.

Two things to set before running:

1. `ROBOFLOW_API_KEY` in Part A of `ochesaf_experiments.py` (free account,
   key is under Settings → API Keys)
2. Download the OSHA SIR CSV and save it as
   `ochesaf_work/incident_data.csv`

Then:

```
python ochesaf_experiments.py
```

For the glove numbers, change `CROP_TASK = "helmet"` to `"glove"` in Part D
and run again. Detector weights are cached so it skips retraining.

`run_parte.py` runs only the risk prediction part if you just want to redo
that without touching the vision models.

## Timing

On an RTX 4050 laptop GPU (6 GB):

- YOLOv8n, 40 epochs: about 4.9 hours
- YOLOv8s, 40 epochs: about 4.5 hours
- Four classifiers, 15 epochs each: about 40 minutes
- Risk models, 5-fold CV on 106k rows: about 20 minutes

Batch size is 8 because 16 runs out of memory on 6 GB. If you have a bigger
card you can raise it in CONFIG.

## Results

Detection, test split:

| Detector | mAP@0.5 | mAP@0.5:0.95 | Params |
|---|---|---|---|
| YOLOv8n | 0.5232 | 0.2906 | 3.01M |
| YOLOv8s | 0.4996 | 0.2785 | 11.13M |

The smaller model won. We think the larger one overfits on a training set this
size, but with one seed each we cannot say that with confidence.

Compliance classification:

| Model | Helmet acc. | Glove acc. |
|---|---|---|
| Baseline CNN | 92.15 | 86.48 |
| MobileNetV3-Small | 98.68 | 93.64 |
| ResNet50 | 98.47 | 92.23 |
| EfficientNet-B0 | 97.96 | 92.53 |

Every model does worse on gloves. Same story in detection — No_Glove gets
0.270 mAP against 0.738 for No_Helmet.

Risk prediction, XGBoost was best at ROC-AUC 0.9817 and Brier 0.0423.

## One thing worth knowing

Our first version of the risk model got 99.27% accuracy and all five models
landed within 0.0002 AUC of each other, which was suspicious. SHAP showed the
top three features were all categories of the nature-of-injury field, which
literally says "Amputations" when the target is amputation. It was reading the
answer.

We dropped that field and re-ran. AUC went to 0.9817, the models separated
properly, and the top features became finger and hand locations plus
caught-in-machinery events. Both versions are discussed in the paper.

## Files

```
ochesaf_experiments.py     full pipeline
run_parte.py               risk prediction only
ochesaf_work/
  paper_outputs/           tables, figures, provenance
  runs/                    YOLO training runs
  ppe_data/                downloaded dataset (gitignored)
  incident_data.csv        OSHA data (gitignored, download it yourself)
```

## Notes

Results vary a bit between runs even with a fixed seed — we saw up to 1.3
percentage points on the classifiers. GPU kernel selection is
non-deterministic. Ideally we would average over several seeds but that was
more compute time than we had.

Latency numbers also depend on what else the machine is doing. Ours were taken
on an otherwise idle laptop; under load the same config measured five times
slower.
