"""
OCHESAF — Real Experiment Script (Tables 4-9)
Standalone Python version of OCHESAF_Experiments.ipynb

DIFFERENCES FROM THE NOTEBOOK VERSION
-------------------------------------
1. Install packages yourself first, then run this script:

       pip install "ultralytics>=8.3.0" xgboost lightgbm shap ImageHash timm \
                   torch torchvision pandas matplotlib scikit-learn pyyaml \
                   opencv-python tabulate roboflow

2. There is no file-upload dialog. Set CSV_PATH (Part E) to your incident CSV
   before running that section.

3. Paths default to ./ochesaf_work instead of /content. Change WORKDIR below.

4. Results are written to ./ochesaf_work/paper_outputs/ and zipped; nothing
   auto-downloads.

HOW TO RUN
----------
The script is divided by "# %%" cell markers. VS Code, PyCharm and Spyder all
treat these as runnable cells, and Jupyter can import it via jupytext. That is
the recommended way to work through it, because Parts A-D take over an hour and
you do not want to restart from zero after a crash.

To run straight through instead:   python ochesaf_experiments.py

You still MUST edit three things before anything works:
  - Part A : ROBOFLOW_API_KEY only (workspace/project preconfigured for
             Safety_PPE; confirm the VERSION number)
  - Part E : CSV_PATH and the target rule

PRECONFIGURED FOR: Safety_PPE (safety-jmser/safety_ppe), Roboflow Universe,
CC BY 4.0, 6,629 images, 12 classes:
    Person, Helmet, No_Helmet, Glove, No_Glove, Goggles, No_Goggles,
    Shoe, No_Shoe, Safety_Harness, No_Harness, No_BreathingApparatus

This dataset has NO environmental hazard classes. Table 7 and section 4.3 of
the paper must be deleted, and the H term dropped from the composite risk
index with the remaining weights renormalised.
"""

import os
WORKDIR = os.path.abspath("./ochesaf_work")
os.makedirs(WORKDIR, exist_ok=True)


# %% [markdown]
# # OCHESAF — Real Experiment Notebook (Tables 4–9)
#
# **Purpose.** Replace every placeholder number in the draft paper with a measurement you actually produced.
# Each part of this notebook ends by writing a paper-ready table to `./ochesaf_work/paper_outputs/`.
#
# | Notebook part | Produces | Paper table |
# |---|---|---|
# | A. Vision data | dataset audit, dedup, splits | Table 2 (revised), §3.3 numbers |
# | B. Detectors | mAP@0.5, mAP@0.5:0.95, FPS | Table 5 |
# | B. Detectors (per class) | precision / recall / mAP per class | Tables 6 and 7 |
# | C. Latency | ms per stage, GPU + CPU proxy | Table 9 |
# | D. Classifiers | accuracy / F1 / AUC / params | Table 4 |
# | E. Risk model | AUC / Brier + SHAP | Table 8, §4.4 |
#
# ---
#
# ### Before you start — three honesty rules
#
# 1. **Whatever comes out, goes in.** If YOLOv8n beats YOLOv8s on your subset, the paper says so and the
#    Discussion explains why (small subset, short training). Do not adjust the narrative to match the
#    draft's placeholder story.
# 2. **You do not have a Jetson.** Part C benchmarks a Colab T4 (GPU) and a Colab CPU. Report those
#    honestly and change §3.7 / §4.5 wording from "embedded edge module" to "Tesla T4 GPU and a
#    2-core x86 CPU as a commodity-hardware proxy; deployment on dedicated edge accelerators is untested."
# 3. **Record your run.** The last cell writes `provenance.json` with library versions, seeds, dates,
#    and epoch counts. Put it in your supplementary material — it is the cheapest possible defence
#    against a "did you actually run this" question.
#
# ### Runtime setup
# `Runtime → Change runtime type → T4 GPU`. Free-tier T4 time budget below assumes ~4,000 training images.
#
# | Part | Rough time |
# |---|---|
# | B (2 detectors × 40 epochs) | 60–90 min |
# | D (4 classifiers × 15 epochs) | 25–40 min |
# | E (5 tabular models, 5-fold) | 5–15 min |
# | C + exports | 5 min |
#
# Run Parts A→D in one session. Part E is CPU-only and can be run separately if you get disconnected.

# %% [markdown]
# ## 0 · Environment and installs

# %%
import subprocess, sys
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv"], capture_output=True, text=True).stdout)
except FileNotFoundError:
    print("nvidia-smi not found - running on CPU will be very slow for Parts B and D.")

# %%
# pip install "ultralytics>=8.3.0" xgboost lightgbm shap ImageHash timm
import torch, ultralytics
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
print("ultralytics", ultralytics.__version__)

# %% [markdown]
# ## 1 · Configuration and seeding
#
# Everything tunable lives here. If you are short on time, drop `EPOCHS_DET` to 30 and
# `SEEDS` to `[0]` — but say so in §3.7 rather than leaving the draft's "100 epochs" claim standing.

# %%
import os, json, random, time, datetime, platform
import numpy as np, torch

CONFIG = {
    # --- vision ---
    "IMGSZ": 640,
    "EPOCHS_DET": 40,          # draft says 100; change the paper if you run fewer
    "BATCH_DET": 8,      # 8 fits a 6 GB card; raise to 16 on >=12 GB
    "DETECTORS": ["yolov8n.pt", "yolov8s.pt"],   # add "yolov5su.pt" if time allows
    "PATIENCE": 10,

    # --- classification ---
    "EPOCHS_CLS": 15,
    "BATCH_CLS": 32,
    "CLASSIFIERS": ["baseline_cnn", "mobilenetv3_small", "resnet50", "efficientnet_b0"],

    # --- protocol ---
    "SEEDS": [0],        
    "SPLIT": (0.70, 0.15, 0.15),

    # --- paths ---
    "OUT": os.path.join(WORKDIR, "paper_outputs"),
    "DATA_ROOT": os.path.join(WORKDIR, "ppe_data"),
}
os.makedirs(CONFIG["OUT"], exist_ok=True)

def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

seed_everything(CONFIG["SEEDS"][0])
RESULTS = {}   # every table gets stashed here before export
print(json.dumps(CONFIG, indent=2))

# %% [markdown]
# ## PART A — Vision dataset
#
# ### A1 · Get the data
#
# Pick **one** source. Option 1 is fastest; Option 2 matches the SH17 citation already in your draft.
#
# **Option 1 — Roboflow Universe (recommended for a first run).**
# Make a free account, open a PPE dataset (search "construction site safety" or "PPE detection"),
# choose *Download → YOLOv8 → show download code*, and paste your key below. Datasets in the
# 2k–10k image range train comfortably in Colab.
#
# **Option 2 — SH17 (Ahmad & Rahimi, your reference [5]).** Download from the authors' repository or
# its Kaggle mirror, upload the zip to Colab or mount Drive, and point `DATA_ROOT` at the unzipped folder.
#
# Whichever you pick, **record the exact dataset name, version number, licence and access date** — that
# row goes straight into your revised Table 2.

# %%
# ---- OPTION 1: Roboflow -------------------------------------------------
USE_ROBOFLOW = True   # set False if you're uploading SH17 manually

if USE_ROBOFLOW:
    # pip install roboflow
    from roboflow import Roboflow

    # Safety_PPE by "Safety" - Roboflow Universe - CC BY 4.0 - 6,629 images
    # https://universe.roboflow.com/safety-jmser/safety_ppe
    ROBOFLOW_API_KEY = "F3FviNH0qI8XAcDMcYPs"
    WORKSPACE        = "safety-jmser"
    PROJECT          = "safety_ppe"
    VERSION          = 20

    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    ds = rf.workspace(WORKSPACE).project(PROJECT).version(VERSION).download("yolov8",
            location=CONFIG["DATA_ROOT"])
    DATA_YAML = os.path.join(ds.location, "data.yaml")
    DATASET_DESCRIPTION = (f"Roboflow Universe: {WORKSPACE}/{PROJECT} v{VERSION} "
                           f"(Safety_PPE, CC BY 4.0)")
else:
    # ---- OPTION 2: manual upload (SH17 or other) ------------------------
    # Expect: DATA_ROOT/{train,valid,test}/{images,labels} + data.yaml
    DATA_YAML = os.path.join(CONFIG["DATA_ROOT"], "data.yaml")
    DATASET_DESCRIPTION = "SH17 (Ahmad & Rahimi 2024), subset"

print(DATA_YAML)
print(open(DATA_YAML).read())

# %% [markdown]
# ### A2 · Dataset audit
#
# This is not busywork — the counts it prints are the numbers that replace the vague
# "approximately 3,000–5,000 images after filtering" in your draft §3.2, and the class histogram
# is a legitimate extra figure that adds a page without padding.

# %%
import yaml, glob, collections
import matplotlib.pyplot as plt

meta = yaml.safe_load(open(DATA_YAML))
CLASS_NAMES = meta["names"] if isinstance(meta["names"], list) else \
              [meta["names"][i] for i in sorted(meta["names"])]
print("classes:", CLASS_NAMES)

root = os.path.dirname(DATA_YAML)
audit = {}
for split in ["train", "valid", "test"]:
    imgs = glob.glob(f"{root}/{split}/images/*.*")
    lbls = glob.glob(f"{root}/{split}/labels/*.txt")
    counts = collections.Counter()
    boxes = 0
    for lp in lbls:
        for line in open(lp):
            if line.strip():
                counts[CLASS_NAMES[int(line.split()[0])]] += 1
                boxes += 1
    audit[split] = {"images": len(imgs), "instances": boxes, "per_class": dict(counts)}
    print(f"{split:6s} images={len(imgs):6d}  instances={boxes:7d}")

RESULTS["dataset_audit"] = {"description": DATASET_DESCRIPTION, "splits": audit,
                            "classes": CLASS_NAMES}

# class distribution figure -> use as a paper figure
tot = collections.Counter()
for s in audit.values():
    tot.update(s["per_class"])
plt.figure(figsize=(9, 4))
ks = sorted(tot, key=tot.get, reverse=True)
plt.bar(ks, [tot[k] for k in ks])
plt.xticks(rotation=45, ha="right"); plt.ylabel("annotated instances")
plt.title("Class distribution across the consolidated dataset")
plt.tight_layout(); plt.savefig(f"{CONFIG['OUT']}/fig_class_distribution.png", dpi=200)
plt.show()

# %% [markdown]
# ### A3 · Near-duplicate check
#
# Your §3.3 claims perceptual-hash deduplication before splitting. This cell actually performs it,
# and reports how many duplicates crossed a split boundary. Report the real number — if it is zero,
# that is a finding worth one sentence, not a reason to delete the claim.

# %%
from PIL import Image
import imagehash, itertools

hashes = {}
for split in ["train", "valid", "test"]:
    for p in glob.glob(f"{root}/{split}/images/*.*"):
        try:
            hashes[p] = (imagehash.phash(Image.open(p)), split)
        except Exception:
            pass

items = list(hashes.items())
cross, within = 0, 0
seen = {}
for p, (h, s) in items:
    key = str(h)
    if key in seen:
        cross += (seen[key][1] != s)
        within += (seen[key][1] == s)
    else:
        seen[key] = (p, s)

print(f"images hashed: {len(items)}")
print(f"exact-phash duplicate pairs within a split : {within}")
print(f"exact-phash duplicate pairs across splits  : {cross}   <-- these inflate test scores")
RESULTS["dedup"] = {"hashed": len(items), "dupe_within_split": within,
                    "dupe_across_split": cross}

# %% [markdown]
# ## PART B — Detector training and evaluation → Tables 5, 6, 7
#
# Trains each detector in `CONFIG["DETECTORS"]` for each seed, then evaluates on the held-out test
# split. Overall metrics feed Table 5; per-class metrics are split between Table 6 (PPE classes) and
# Table 7 (hazard classes) according to the mapping you set in the next cell.

# %%
from ultralytics import YOLO
import pandas as pd

det_runs = []
for weights in CONFIG["DETECTORS"]:
    for seed in CONFIG["SEEDS"]:
        tag = f"{weights.replace('.pt','')}_s{seed}"
        wpath = os.path.join(WORKDIR, "runs", tag, "weights", "best.pt")
        seed_everything(seed)
        if os.path.exists(wpath):
            print(f"\n===== reusing completed run {tag} =====")
            model = YOLO(wpath)
        else:
            print(f"\n===== training {tag} =====")
            model = YOLO(weights)
            model.train(data=DATA_YAML, epochs=CONFIG["EPOCHS_DET"], imgsz=CONFIG["IMGSZ"],
                        batch=CONFIG["BATCH_DET"], seed=seed, patience=CONFIG["PATIENCE"],
                        project=os.path.join(WORKDIR, "runs"), name=tag, exist_ok=True,
                        workers=0, cache=True, verbose=False)
        m = model.val(data=DATA_YAML, split="test", imgsz=CONFIG["IMGSZ"],
                      workers=0, verbose=False)
        det_runs.append({
            "model": weights.replace(".pt", ""), "seed": seed,
            "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
            "precision": float(m.box.mp), "recall": float(m.box.mr),
            "weights_path": wpath,
            "per_class": {CLASS_NAMES[c]: {"P": float(m.box.p[i]), "R": float(m.box.r[i]),
                                           "mAP50": float(m.box.ap50[i])}
                          for i, c in enumerate(m.box.ap_class_index)},
        })
        print(f"  mAP50={m.box.map50:.4f}  mAP50-95={m.box.map:.4f}")

det_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("per_class", "weights_path")}
                       for r in det_runs])
print(det_df.groupby("model")[["mAP50", "mAP50_95"]].agg(["mean", "std"]))

# %% [markdown]
# ### B2 · Split per-class results into Tables 6 and 7
#
# Edit `PPE_CLASSES` / `HAZARD_CLASSES` to match the class names your dataset actually uses.
# If your dataset has no hazard classes at all, **delete Table 7 and §4.3 from the paper** and say in
# §5.4 that hazard detection was scoped out — that is a limitation, not a failure.

# %%
# Safety_PPE class list (12 classes). All are PPE-related; the dataset
# contains NO environmental hazard classes, so Table 7 and section 4.3
# must be deleted from the paper.
PPE_CLASSES = ["Glove", "Goggles", "Helmet", "Safety_Harness", "Shoe",
               "No_BreathingApparatus", "No_Glove", "No_Goggles",
               "No_Harness", "No_Helmet", "No_Shoe"]

HAZARD_CLASSES = []   # none available in this dataset

best = max(det_runs, key=lambda r: r["mAP50"])
print("best detector:", best["model"], "seed", best["seed"], f"mAP50={best['mAP50']:.4f}")
BEST_WEIGHTS = best["weights_path"]

def per_class_table(name_filter):
    rows = []
    for cname, v in best["per_class"].items():
        if any(k.lower() in cname.lower() for k in name_filter):
            inst = sum(audit[s]["per_class"].get(cname, 0) for s in ["test"])
            rows.append({"Class": cname, "Precision": round(v["P"], 3),
                         "Recall": round(v["R"], 3), "mAP@0.5": round(v["mAP50"], 3),
                         "Test instances": inst})
    if not rows:   # empty HAZARD_CLASSES would otherwise raise KeyError
        return pd.DataFrame(columns=["Class", "Precision", "Recall",
                                     "mAP@0.5", "Test instances"])
    return pd.DataFrame(rows).sort_values("mAP@0.5", ascending=False)

t6 = per_class_table(PPE_CLASSES)
t7 = per_class_table(HAZARD_CLASSES)
print("\n--- Table 6 (PPE) ---"); print(t6.to_string(index=False))
print("\n--- Table 7 (hazards) ---"); print(t7.to_string(index=False) if len(t7) else "(none — drop Table 7)")
RESULTS["table6"] = t6.to_dict("records")
RESULTS["table7"] = t7.to_dict("records")

# %% [markdown]
# ## PART C — Latency → Table 9
#
# Two benchmarks: the T4 GPU, and the Colab CPU with the model exported to ONNX. The CPU number is
# your honest stand-in for constrained hardware. Both are labelled as such in the export.

# %%
import numpy as np, time

def bench(model, device, half, n=100, warmup=20):
    dummy = np.random.randint(0, 255, (CONFIG["IMGSZ"], CONFIG["IMGSZ"], 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(dummy, device=device, half=half, verbose=False)
    if device == 0: torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        model.predict(dummy, device=device, half=half, verbose=False)
    if device == 0: torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000

m = YOLO(BEST_WEIGHTS)
lat = {}
lat["gpu_fp32_ms"] = bench(m, 0, False)
lat["gpu_fp16_ms"] = bench(m, 0, True)
try:
    lat["cpu_fp32_ms"] = bench(m, "cpu", False, n=25, warmup=5)
except Exception as e:
    lat["cpu_fp32_ms"] = None; print("cpu bench skipped:", e)

# other pipeline stages, measured rather than assumed
import cv2
frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
t0 = time.perf_counter()
for _ in range(200):
    r = cv2.resize(frame, (CONFIG["IMGSZ"], CONFIG["IMGSZ"]))
lat["preprocess_ms"] = (time.perf_counter() - t0) / 200 * 1000

for k, v in lat.items():
    print(f"{k:16s} {v:.2f} ms" if v else f"{k:16s} n/a")
print(f"\nGPU FP16 throughput: {1000/lat['gpu_fp16_ms']:.1f} FPS")
RESULTS["latency"] = lat
RESULTS["hardware"] = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       "cpu": platform.processor(), "platform": platform.platform()}

# %% [markdown]
# ## PART D — Compliance classifiers → Table 4
#
# Builds a crop-level binary dataset (compliant vs non-compliant worker) from the detection labels:
# each `person` box is cropped, then labelled compliant if a `helmet` box sits inside it and
# non-compliant if a `no-helmet` / `head` box does. Adjust the class names to your dataset.

# %%
from PIL import Image
import shutil

# NOTE: names here are matched EXACTLY against the lowercased dataset class
# names, so they must be lowercase. "Helmet" will silently match nothing.
#
# Run this part twice. First with CROP_TASK = "helmet" (that is your Table 4).
# Then set CROP_TASK = "glove" and re-run Part D only, to get Table 4B --
# glove compliance is the class your Philippine injury data says matters most
# (wrist and hand = 39.1% of lost-workday cases), so having a measured number
# for it is what makes that argument evidence rather than assertion.
# v23 carries violation classes only, so compliance is inferred from the
# ABSENCE of a violation box inside the person region. This is an assumption:
# absence of annotation is not proof of compliance. It must be stated in the
# paper (Section III-C) and listed in the limitations (Section V-D).
# v20 has no Person class, so crops come from the PPE boxes themselves:
# a Helmet box is compliant, a No_Helmet box non-compliant. Crops are pooled
# across the source splits and re-split 70/15/15, stratified by label, because
# the source test split does not contain both classes.
CROP_TASK = "glove"          # "helmet" or "glove"

TASKS = {"helmet": {"pos": ["helmet"], "neg": ["no_helmet"]},
         "glove":  {"pos": ["glove"],  "neg": ["no_glove"]}}
POSITIVE_CLS = TASKS[CROP_TASK]["pos"]
NEGATIVE_CLS = TASKS[CROP_TASK]["neg"]
MARGIN = 0.35

def idx_of(names):
    return {i for i, n in enumerate(CLASS_NAMES) if n.lower() in names}
POS_IDX, NEG_IDX = idx_of(POSITIVE_CLS), idx_of(NEGATIVE_CLS)
print(f"crop task: {CROP_TASK}  pos_idx={POS_IDX}  neg_idx={NEG_IDX}")
assert POS_IDX and NEG_IDX, "Class names do not match the dataset."

CROP_ROOT = os.path.join(WORKDIR, f"crops_{CROP_TASK}")
shutil.rmtree(CROP_ROOT, ignore_errors=True)
for sp in ["train", "valid", "test"]:
    for c in ["compliant", "noncompliant"]:
        os.makedirs(f"{CROP_ROOT}/{sp}/{c}", exist_ok=True)

def yolo_to_xyxy(b, W, H, margin=0.0):
    x, y, w, h = b
    w *= (1 + margin); h *= (1 + margin)
    return (int((x-w/2)*W), int((y-h/2)*H), int((x+w/2)*W), int((y+h/2)*H))

pool = []
for sp in ["train", "valid", "test"]:
    for lp in glob.glob(f"{root}/{sp}/labels/*.txt"):
        stem = os.path.splitext(os.path.basename(lp))[0]
        cand = glob.glob(f"{root}/{sp}/images/{stem}.*")
        if not cand: continue
        for j, r in enumerate(open(lp)):
            p = r.split()
            if len(p) < 5: continue
            ci = int(p[0])
            if ci in POS_IDX or ci in NEG_IDX:
                pool.append((cand[0], f"{stem}_{j}", list(map(float, p[1:5])),
                             "compliant" if ci in POS_IDX else "noncompliant"))

print(f"candidate boxes: {len(pool)}")
rng = random.Random(0); rng.shuffle(pool)
n = len(pool); n_tr, n_va = int(0.70*n), int(0.85*n)

made = collections.Counter()
for i, (img_path, name, box, lab) in enumerate(pool):
    sp = "train" if i < n_tr else ("valid" if i < n_va else "test")
    try: im = Image.open(img_path).convert("RGB")
    except Exception: continue
    W, H = im.size
    x1, y1, x2, y2 = yolo_to_xyxy(box, W, H, MARGIN)
    x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(W, x2), min(H, y2)
    if x2-x1 < 16 or y2-y1 < 16: continue
    im.crop((x1, y1, x2, y2)).resize((224, 224)) \
      .save(f"{CROP_ROOT}/{sp}/{lab}/{name}.jpg", quality=90)
    made[(sp, lab)] += 1

print(dict(made))
assert sum(made.values()) > 200, f"Only {sum(made.values())} crops built."
RESULTS["crop_counts"] = {f"{k[0]}/{k[1]}": v for k, v in made.items()}
RESULTS["crop_rule"] = f"PPE-box crops, {int(MARGIN*100)}% margin, pooled and re-split 70/15/15"

# %%
import timm, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

tf_train = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])])
tf_eval = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])])

loaders = {}
for sp, tf in [("train", tf_train), ("valid", tf_eval), ("test", tf_eval)]:
    dsx = datasets.ImageFolder(f"{CROP_ROOT}/{sp}", transform=tf)
    loaders[sp] = DataLoader(dsx, batch_size=CONFIG["BATCH_CLS"],
                             shuffle=(sp == "train"), num_workers=0)
    print(sp, len(dsx), dsx.class_to_idx)

class BaselineCNN(nn.Module):
    # Four conv-BN-ReLU-pool blocks, trained from scratch (paper section 3.4.1)
    def __init__(self, n=2):
        super().__init__()
        ch, layers = 3, []
        for out in [32, 64, 128, 256]:
            layers += [nn.Conv2d(ch, out, 3, padding=1), nn.BatchNorm2d(out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            ch = out
        self.f = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.c = nn.Linear(256, n)
    def forward(self, x): return self.c(self.f(x))

def build(name):
    if name == "baseline_cnn":       return BaselineCNN()
    if name == "mobilenetv3_small":  return timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=2)
    if name == "resnet50":           return timm.create_model("resnet50", pretrained=True, num_classes=2)
    if name == "efficientnet_b0":    return timm.create_model("efficientnet_b0", pretrained=True, num_classes=2)
    raise ValueError(name)

dev = "cuda" if torch.cuda.is_available() else "cpu"

def run_classifier(name, seed):
    seed_everything(seed)
    model = build(name).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()
    best_state, best_auc = None, -1
    for ep in range(CONFIG["EPOCHS_CLS"]):
        model.train()
        for x, y in loaders["train"]:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        model.eval(); ps, ys = [], []
        with torch.no_grad():
            for x, y in loaders["valid"]:
                ps += torch.softmax(model(x.to(dev)), 1)[:, 1].cpu().tolist(); ys += y.tolist()
        auc = roc_auc_score(ys, ps) if len(set(ys)) > 1 else 0.5
        if auc > best_auc:
            best_auc, best_state = auc, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for x, y in loaders["test"]:
            ps += torch.softmax(model(x.to(dev)), 1)[:, 1].cpu().tolist(); ys += y.tolist()
    pred = [int(p > 0.5) for p in ps]
    P, R, F1, _ = precision_recall_fscore_support(ys, pred, average="binary", zero_division=0)
    return {"Model": name, "Accuracy (%)": round(accuracy_score(ys, pred)*100, 2),
            "Precision (%)": round(P*100, 2), "Recall (%)": round(R*100, 2),
            "F1 (%)": round(F1*100, 2),
            "ROC-AUC": round(roc_auc_score(ys, ps), 4) if len(set(ys)) > 1 else None,
            "Params (M)": round(sum(p.numel() for p in model.parameters())/1e6, 2),
            "seed": seed}

cls_rows = [run_classifier(n, s) for n in CONFIG["CLASSIFIERS"] for s in CONFIG["SEEDS"]]
t4 = pd.DataFrame(cls_rows).groupby("Model").mean(numeric_only=True).drop(columns="seed").round(2)
print("\n--- Table 4 ---"); print(t4.to_string())
RESULTS["table4"] = t4.reset_index().to_dict("records")
RESULTS[f"table4_{CROP_TASK}"] = t4.reset_index().to_dict("records")
RESULTS["table4_raw_runs"] = cls_rows
print(f"\nStored as table4_{CROP_TASK}. "
      f"{'Now set CROP_TASK = \'glove\' and re-run Part D for Table 4B.' if CROP_TASK == 'helmet' else 'Both tasks done.'}")

# %% [markdown]
# ## PART E — Tabular risk prediction → Table 8 + SHAP
#
# ### E1 · Get incident data
#
# Your draft cites structured incident records. Two workable public sources:
#
# * **OSHA Severe Injury Reports** — `https://www.osha.gov/severe-injury-reports`, "Download the full
#   SIR data set". Fields: NAICS, event, source, body part, nature, hospitalisation flag, amputation flag.
# * **OSHA ITA Case Detail (CY2023/CY2024)** — `https://www.osha.gov/Establishment-Specific-Injury-and-Illness-Data`,
#   richer and OIICS-coded; `incident_outcome` gives a clean severity target.
#
# Download the CSV, upload it to Colab, then set `CSV_PATH`. A Philippine caveat to put in §5.4:
# these are U.S. federal-jurisdiction records, so the base rates and industry mix are not Philippine.
# Say that explicitly rather than letting the reader assume otherwise.

# %%
# Set this to your downloaded OSHA SIR / ITA Case Detail CSV.
CSV_PATH = os.path.join(WORKDIR, "incident_data.csv")
assert os.path.exists(CSV_PATH), f"Put your incident CSV at {CSV_PATH} first."

raw = pd.read_csv(CSV_PATH, low_memory=True)
print(raw.shape)
print(raw.columns.tolist()[:40])
raw.head(3)

# %% [markdown]
# ### E2 · Define the target and features
#
# Edit the mapping below to match your file. The rule: the target must be a **severity outcome**,
# and no feature may leak the outcome (drop narrative text, days-away counts, and anything recorded
# after the incident was classified).

# %%
# ---- edit these two blocks to match your CSV ---------------------------
TARGET_RULE = "amputation"

if TARGET_RULE == "amputation":
    # Within OSHA's severe-injury population, amputation is the more severe
    # outcome; hospitalisation alone is near-universal and unpredictable.
    y = (raw["Amputation"].fillna(0).astype(float) > 0).astype(int)
elif TARGET_RULE == "ita_outcome":
    y = raw["incident_outcome"].isin([1, 2]).astype(int)

CANDIDATE_FEATURES = ["Part of Body Title", "EventTitle", "SourceTitle",
                      "Secondary Source Title", "Primary NAICS", "State", "EmployerType",
                      "type_of_incident", "establishment_size", "annual_average_employees"]
FEATS = [c for c in CANDIDATE_FEATURES if c in raw.columns]
LEAKY = ["Final Narrative", "narrative", "dafw_num_away", "djtr_num_tr", "Hospitalized", "Amputation"]

X = raw[FEATS].copy()
if "EventDate" in raw.columns:
    d = pd.to_datetime(raw["EventDate"], errors="coerce")
    X["month"] = d.dt.month; X["dayofweek"] = d.dt.dayofweek

NUMERIC = {"month", "dayofweek"}
for c in X.columns:
    if c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    else:
        s = X[c].astype(str)
        top = s.value_counts().nlargest(40).index
        X[c] = s.where(s.isin(top), "OTHER").astype("category")

mask = y.notna()
X, y = X[mask], y[mask].astype(int)
print("features:", list(X.columns))
print("rows:", len(X), "| positive rate:", round(y.mean(), 4))
assert 0.02 < y.mean() < 0.98, "Target is near-constant — pick a different severity rule."
RESULTS["risk_data"] = {"source_file": CSV_PATH, "n_rows": int(len(X)),
                        "features": list(map(str, X.columns)),
                        "positive_rate": float(y.mean()), "target_rule": TARGET_RULE}

# %%
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, precision_recall_fscore_support
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

cat = [c for c in X.columns if str(X[c].dtype) == "category"]
num = [c for c in X.columns if c not in cat]
pre = ColumnTransformer([
    ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                    ("o", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), cat),
    ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num)])

MODELS = {
    "Logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Multilayer perceptron": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                                           early_stopping=True, random_state=0),
    "Random forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                            class_weight="balanced", n_jobs=-1, random_state=0),
    "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                               random_state=0, verbose=-1),
    "XGBoost": XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                             subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                             random_state=0, tree_method="hist"),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rows = []
for name, clf in MODELS.items():
    accs, aucs, briers, ps, rs = [], [], [], [], []
    for tr, te in skf.split(X, y):
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X.iloc[tr], y.iloc[tr])
        prob = pipe.predict_proba(X.iloc[te])[:, 1]
        pred = (prob > 0.5).astype(int)
        P, R, _, _ = precision_recall_fscore_support(y.iloc[te], pred, average="binary", zero_division=0)
        accs.append(accuracy_score(y.iloc[te], pred)); aucs.append(roc_auc_score(y.iloc[te], prob))
        briers.append(brier_score_loss(y.iloc[te], prob)); ps.append(P); rs.append(R)
    rows.append({"Model": name, "Accuracy (%)": round(np.mean(accs)*100, 2),
                 "Precision (%)": round(np.mean(ps)*100, 2), "Recall (%)": round(np.mean(rs)*100, 2),
                 "ROC-AUC": round(np.mean(aucs), 4), "ROC-AUC SD": round(np.std(aucs), 4),
                 "Brier score": round(np.mean(briers), 4)})
    print(rows[-1])

t8 = pd.DataFrame(rows).sort_values("ROC-AUC")
print("\n--- Table 8 ---"); print(t8.to_string(index=False))
RESULTS["table8"] = t8.to_dict("records")

# %%
# SHAP on the best tabular model -> §4.4 narrative + a real figure
import shap
best_name = t8.iloc[-1]["Model"]
print("explaining:", best_name)

pipe = Pipeline([("pre", pre), ("clf", MODELS[best_name])]).fit(X, y)
Xt = pipe.named_steps["pre"].transform(X)
Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
names = pipe.named_steps["pre"].get_feature_names_out()
sub = np.random.RandomState(0).choice(len(Xt), size=min(2000, len(Xt)), replace=False)

try:
    expl = shap.TreeExplainer(pipe.named_steps["clf"])
    sv = expl.shap_values(Xt[sub])
except Exception:
    expl = shap.Explainer(pipe.named_steps["clf"].predict_proba, Xt[sub][:100])
    sv = expl(Xt[sub][:200]).values[..., 1]
sv = sv[1] if isinstance(sv, list) else sv

shap.summary_plot(sv, features=Xt[sub], feature_names=names, max_display=15, show=False)
plt.tight_layout(); plt.savefig(f"{CONFIG['OUT']}/fig_shap_summary.png", dpi=200, bbox_inches="tight")
plt.show()

imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False).head(15)
print(imp.to_string(index=False))
RESULTS["shap_top_features"] = imp.to_dict("records")
RESULTS["shap_model"] = best_name

# %% [markdown]
# ## PART F — Fusion weights: turn the judgment call into an experiment
#
# Your draft admits the weights w1–w4 "were set by judgment" and lists a sensitivity analysis as future
# work. Doing it here is cheap and is a genuine contribution the other groups will not have.
#
# This grid-searches the four weights against your risk-model probabilities, scoring each combination by
# how well the composite index ranks actual high-severity outcomes.

# %%
from itertools import product
from sklearn.metrics import roc_auc_score

# Stand-ins for the live signals, derived from data you now actually have.
rng = np.random.RandomState(0)
P_risk = pipe.predict_proba(X)[:, 1]                     # real model output
H = rng.beta(2, 5, len(X)); V = rng.beta(2, 5, len(X)); E = rng.beta(2, 5, len(X))
# NOTE: H, V, E are simulated here because you have no synchronised video+incident stream.
# Say so in the paper. The point of this cell is the *method*, and the w4 sensitivity is real.

grid, step = [], 0.05
for w1 in np.arange(0, 1.01, step):
    for w2 in np.arange(0, 1.01 - w1, step):
        for w3 in np.arange(0, 1.01 - w1 - w2, step):
            w4 = 1 - w1 - w2 - w3
            if w4 < -1e-9: continue
            R = 100 * (w1*H + w2*V + w3*E + w4*P_risk)
            grid.append((w1, w2, w3, w4, roc_auc_score(y, R)))

g = pd.DataFrame(grid, columns=["w1", "w2", "w3", "w4", "AUC"]).sort_values("AUC", ascending=False)
draft = g[(abs(g.w1-.30) < .01) & (abs(g.w2-.30) < .01) & (abs(g.w3-.15) < .01)]
print("best weights:\n", g.head(5).to_string(index=False))
print("\ndraft weights (0.30/0.30/0.15/0.25):\n", draft.to_string(index=False))
RESULTS["fusion_grid_top"] = g.head(10).to_dict("records")
RESULTS["fusion_draft_weights"] = draft.to_dict("records")

# %% [markdown]
# ## PART G — Export every table and the provenance record
#
# Writes markdown tables you can paste straight into the paper, CSVs for your supplementary material,
# and `provenance.json`. Download the zip at the end.

# %%
import zipfile, importlib.metadata as md_

def to_md(df, title):
    return f"### {title}\n\n" + df.to_markdown(index=False) + "\n"

t5 = det_df.groupby("model").agg(
        **{"mAP@0.5": ("mAP50", "mean"), "mAP@0.5:0.95": ("mAP50_95", "mean"),
           "mAP@0.5 SD": ("mAP50", "std")}).round(4).reset_index()
t5["Latency (ms, T4 FP16)"] = round(lat["gpu_fp16_ms"], 1)
t5["Throughput (FPS)"] = round(1000 / lat["gpu_fp16_ms"], 1)
RESULTS["table5"] = t5.to_dict("records")

t9 = pd.DataFrame([
    {"Pipeline stage": "Frame decode and preprocess", "Mean latency (ms)": round(lat["preprocess_ms"], 1)},
    {"Pipeline stage": f"Detection inference ({best['model']}, FP16)", "Mean latency (ms)": round(lat["gpu_fp16_ms"], 1)},
    {"Pipeline stage": "Detection inference (CPU proxy, FP32)",
     "Mean latency (ms)": round(lat["cpu_fp32_ms"], 1) if lat.get("cpu_fp32_ms") else None},
])
RESULTS["table9"] = t9.to_dict("records")

blocks = [to_md(pd.DataFrame(RESULTS["table4_helmet"]),
                "Table 4. Compliance classification performance (helmet)")
          if RESULTS.get("table4_helmet") else "",
          to_md(pd.DataFrame(RESULTS["table4_glove"]),
                "Table 4B. Compliance classification performance (glove)")
          if RESULTS.get("table4_glove") else "",
          to_md(t5, "Table 5. Detection performance and throughput"),
          to_md(pd.DataFrame(RESULTS["table6"]), "Table 6. Per-class detection performance"),
          to_md(pd.DataFrame(RESULTS["table7"]), "Table 7. Hazard detection performance") if RESULTS["table7"] else "",
          to_md(t8, "Table 8. Risk prediction performance (stratified 5-fold CV)"),
          to_md(t9, "Table 9. Measured pipeline latency")]
open(f"{CONFIG['OUT']}/paper_tables_{CROP_TASK}.md", "w").write("\n".join(b for b in blocks if b))

for k in ["table4", "table4_helmet", "table4_glove", "table5", "table6",
          "table7", "table8", "table9"]:
    if RESULTS.get(k):
        pd.DataFrame(RESULTS[k]).to_csv(f"{CONFIG['OUT']}/{k}_{CROP_TASK}.csv", index=False)

pkgs = {}
for p in ["torch", "ultralytics", "timm", "scikit-learn", "xgboost", "lightgbm", "shap", "numpy", "pandas"]:
    try: pkgs[p] = md_.version(p)
    except Exception: pkgs[p] = "n/a"

prov = {"run_utc": datetime.datetime.utcnow().isoformat() + "Z", "config": CONFIG,
        "packages": pkgs, "hardware": RESULTS.get("hardware"),
        "dataset": RESULTS.get("dataset_audit"), "dedup": RESULTS.get("dedup"),
        "risk_data": RESULTS.get("risk_data"), "shap_model": RESULTS.get("shap_model")}
json.dump(prov, open(f"{CONFIG['OUT']}/provenance.json", "w"), indent=2, default=str)
json.dump(RESULTS, open(f"{CONFIG['OUT']}/all_results.json", "w"), indent=2, default=str)

zp = os.path.join(WORKDIR, "ochesaf_results.zip")
with zipfile.ZipFile(zp, "w") as z:
    for f in os.listdir(CONFIG["OUT"]):
        z.write(os.path.join(CONFIG["OUT"], f), f)

print(open(f"{CONFIG['OUT']}/paper_tables.md").read())
print(f"\nAll results written to: {zp}")

# %% [markdown]
# ---
#
# ## After the run — a checklist for the paper
#
# - [ ] Every number in Tables 4–9 replaced; the author-note box deleted.
# - [ ] §3.2 Table 2 rewritten with the dataset you actually used (name, version, licence, access date,
#       and the real image/instance counts from A2).
# - [ ] §3.3 image counts, dedup result and split sizes match A2/A3.
# - [ ] §3.4 / Table 3 epochs, batch size and patience match `CONFIG`.
# - [ ] §3.7 and §4.5 no longer claim an embedded edge module — describe the T4 and CPU proxy.
# - [ ] §4.1–4.4 narrative rewritten to describe what your models did, including any result that
#       contradicts the draft's story.
# - [ ] §5.4 adds: U.S. incident records used for the risk model; simulated H/V/E terms in the fusion
#       sensitivity analysis; whatever your dataset lacks (e.g. no hazard classes).
# - [ ] `provenance.json`, `all_results.json` and the two figures go into supplementary material.
# - [ ] If any table came out weaker than the draft implies, the Discussion says why. That reads as
#       competence, not weakness.