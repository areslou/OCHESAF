"""
OCHESAF experiment pipeline.

Part A  Dataset download and audit
Part B  Detector training and evaluation
Part C  Inference latency benchmark
Part D  Compliance classifiers (helmet / glove)
Part E  Risk prediction and SHAP
Part F  Fusion weight grid search
Part G  Export tables and provenance

Run:  python ochesaf_experiments.py

Before running, set ROBOFLOW_API_KEY in Part A and place the OSHA incident
CSV at ./ochesaf_work/incident_data.csv
"""

import os
WORKDIR = os.path.abspath("./ochesaf_work")
os.makedirs(WORKDIR, exist_ok=True)


# %% ENVIRONMENT
import subprocess, sys
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv"], capture_output=True, text=True).stdout)
except FileNotFoundError:
    print("nvidia-smi not found")

# %%
import torch, ultralytics
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
print("ultralytics", ultralytics.__version__)


# %% CONFIGURATION
import os, json, random, time, datetime, platform
import numpy as np, torch

CONFIG = {
    "IMGSZ": 640,
    "EPOCHS_DET": 40,
    "BATCH_DET": 8,
    "DETECTORS": ["yolov8n.pt", "yolov8s.pt"],
    "PATIENCE": 10,
    "EPOCHS_CLS": 15,
    "BATCH_CLS": 32,
    "CLASSIFIERS": ["baseline_cnn", "mobilenetv3_small", "resnet50", "efficientnet_b0"],
    "SEEDS": [0],
    "SPLIT": (0.70, 0.15, 0.15),
    "OUT": os.path.join(WORKDIR, "paper_outputs"),
    "DATA_ROOT": os.path.join(WORKDIR, "ppe_data"),
}
os.makedirs(CONFIG["OUT"], exist_ok=True)

def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

seed_everything(CONFIG["SEEDS"][0])
RESULTS = {}
print(json.dumps(CONFIG, indent=2))


# %% PART A1  DATASET DOWNLOAD
from roboflow import Roboflow

ROBOFLOW_API_KEY = ""
WORKSPACE        = "safety-jmser"
PROJECT          = "safety_ppe"
VERSION          = 20

rf = Roboflow(api_key=ROBOFLOW_API_KEY)
ds = rf.workspace(WORKSPACE).project(PROJECT).version(VERSION).download(
        "yolov8", location=CONFIG["DATA_ROOT"])
DATA_YAML = os.path.join(ds.location, "data.yaml")
DATASET_DESCRIPTION = f"Roboflow Universe: {WORKSPACE}/{PROJECT} v{VERSION} (CC BY 4.0)"

print(DATA_YAML)
print(open(DATA_YAML).read())


# %% PART A2  DATASET AUDIT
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


# %% PART A3  NEAR-DUPLICATE CHECK
from PIL import Image
import imagehash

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
print(f"duplicate pairs within a split : {within}")
print(f"duplicate pairs across splits  : {cross}")
RESULTS["dedup"] = {"hashed": len(items), "dupe_within_split": within,
                    "dupe_across_split": cross}


# %% PART B1  DETECTOR TRAINING AND EVALUATION
from ultralytics import YOLO
import pandas as pd

det_runs = []
for weights in CONFIG["DETECTORS"]:
    for seed in CONFIG["SEEDS"]:
        tag = f"{weights.replace('.pt','')}_s{seed}"
        wpath = os.path.join(WORKDIR, "runs", tag, "weights", "best.pt")
        seed_everything(seed)
        if os.path.exists(wpath):
            print(f"\nreusing completed run {tag}")
            model = YOLO(wpath)
        else:
            print(f"\ntraining {tag}")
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


# %% PART B2  PER-CLASS DETECTION TABLE
PPE_CLASSES = ["Glove", "Goggles", "Helmet", "Safety_Harness", "Shoe",
               "No_BreathingApparatus", "No_Glove", "No_Goggles",
               "No_Harness", "No_Helmet", "No_Shoe"]

best = max(det_runs, key=lambda r: r["mAP50"])
print("best detector:", best["model"], "seed", best["seed"], f"mAP50={best['mAP50']:.4f}")
BEST_WEIGHTS = best["weights_path"]

def per_class_table(name_filter):
    rows = []
    for cname, v in best["per_class"].items():
        if any(k.lower() in cname.lower() for k in name_filter):
            inst = audit["test"]["per_class"].get(cname, 0)
            rows.append({"Class": cname, "Precision": round(v["P"], 3),
                         "Recall": round(v["R"], 3), "mAP@0.5": round(v["mAP50"], 3),
                         "Test instances": inst})
    if not rows:
        return pd.DataFrame(columns=["Class", "Precision", "Recall",
                                     "mAP@0.5", "Test instances"])
    return pd.DataFrame(rows).sort_values("mAP@0.5", ascending=False)

t6 = per_class_table(PPE_CLASSES)
print("\nPer-class detection")
print(t6.to_string(index=False))
RESULTS["table6"] = t6.to_dict("records")


# %% PART C  LATENCY BENCHMARK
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


# %% PART D1  CROP CONSTRUCTION
from PIL import Image
import shutil

CROP_TASK = "helmet"

TASKS = {"helmet": {"pos": ["helmet"], "neg": ["no_helmet"]},
         "glove":  {"pos": ["glove"],  "neg": ["no_glove"]}}
POSITIVE_CLS = TASKS[CROP_TASK]["pos"]
NEGATIVE_CLS = TASKS[CROP_TASK]["neg"]
MARGIN = 0.35

def idx_of(names):
    return {i for i, n in enumerate(CLASS_NAMES) if n.lower() in names}
POS_IDX, NEG_IDX = idx_of(POSITIVE_CLS), idx_of(NEGATIVE_CLS)
print(f"crop task: {CROP_TASK}  pos_idx={POS_IDX}  neg_idx={NEG_IDX}")
assert POS_IDX and NEG_IDX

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
assert sum(made.values()) > 200
RESULTS["crop_counts"] = {f"{k[0]}/{k[1]}": v for k, v in made.items()}
RESULTS["crop_rule"] = f"PPE-box crops, {int(MARGIN*100)}% margin, pooled and re-split 70/15/15"


# %% PART D2  CLASSIFIER TRAINING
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
print(f"\nCompliance classification, {CROP_TASK} task")
print(t4.to_string())
RESULTS["table4"] = t4.reset_index().to_dict("records")
RESULTS[f"table4_{CROP_TASK}"] = t4.reset_index().to_dict("records")
RESULTS["table4_raw_runs"] = cls_rows


# %% PART E1  INCIDENT DATA
CSV_PATH = os.path.join(WORKDIR, "incident_data.csv")
assert os.path.exists(CSV_PATH), f"Put the incident CSV at {CSV_PATH}"

raw = pd.read_csv(CSV_PATH, low_memory=True)
print(raw.shape)
print(raw.columns.tolist()[:40])


# %% PART E2  TARGET AND FEATURES
TARGET_RULE = "amputation"
y = (raw["Amputation"].fillna(0).astype(float) > 0).astype(int)

CANDIDATE_FEATURES = ["Part of Body Title", "EventTitle", "SourceTitle",
                      "Secondary Source Title", "Primary NAICS", "State"]
FEATS = [c for c in CANDIDATE_FEATURES if c in raw.columns]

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
assert 0.02 < y.mean() < 0.98
RESULTS["risk_data"] = {"source_file": CSV_PATH, "n_rows": int(len(X)),
                        "features": list(map(str, X.columns)),
                        "positive_rate": float(y.mean()), "target_rule": TARGET_RULE}


# %% PART E3  RISK MODEL COMPARISON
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
print("\nRisk prediction")
print(t8.to_string(index=False))
RESULTS["table8"] = t8.to_dict("records")


# %% PART E4  SHAP ATTRIBUTION
import shap, re
best_name = t8.iloc[-1]["Model"]
print("explaining:", best_name)

pipe = Pipeline([("pre", pre), ("clf", MODELS[best_name])]).fit(X, y)
Xt = pipe.named_steps["pre"].transform(X)
Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
names = pipe.named_steps["pre"].get_feature_names_out()
sub = np.random.RandomState(0).choice(len(Xt), size=min(2000, len(Xt)), replace=False)
sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Xt[sub])
sv = sv[1] if isinstance(sv, list) else sv

def shorten(s):
    s = re.sub(r"^[cn]__", "", s)
    s = s.replace("Part of Body Title_", "Body: ").replace("EventTitle_", "Event: ")
    s = s.replace("SourceTitle_", "Source: ").replace("Secondary Source Title_", "Src2: ")
    s = s.replace("Primary NAICS_", "NAICS ").replace("State_", "State: ")
    s = re.sub(r"\s+", " ", s).strip()
    return (s[:45] + "\u2026") if len(s) > 46 else s

short_names = [shorten(nm) for nm in names]
plt.figure(figsize=(9, 6))
shap.summary_plot(sv, features=Xt[sub], feature_names=short_names,
                  max_display=12, show=False, plot_size=None)
plt.xlabel("SHAP value (impact on model output)")
plt.subplots_adjust(left=0.42, right=0.90, top=0.97, bottom=0.10)
plt.savefig(f"{CONFIG['OUT']}/fig_shap_summary.png", dpi=200)
plt.show()

imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False).head(15)
print(imp.to_string(index=False))
RESULTS["shap_top_features"] = imp.to_dict("records")
RESULTS["shap_model"] = best_name


# %% PART F  FUSION WEIGHT GRID SEARCH
rng = np.random.RandomState(0)
P_risk = pipe.predict_proba(X)[:, 1]
H = rng.beta(2, 5, len(X)); V = rng.beta(2, 5, len(X)); E = rng.beta(2, 5, len(X))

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
print("\njudgment weights (0.30/0.30/0.15/0.25):\n", draft.to_string(index=False))
RESULTS["fusion_grid_top"] = g.head(10).to_dict("records")
RESULTS["fusion_draft_weights"] = draft.to_dict("records")


# %% PART G  EXPORT
import zipfile, importlib.metadata as md_

def to_md(df, title):
    return f"### {title}\n\n" + df.to_markdown(index=False) + "\n"

t5 = det_df.groupby("model").agg(
        **{"mAP@0.5": ("mAP50", "mean"), "mAP@0.5:0.95": ("mAP50_95", "mean"),
           "precision": ("precision", "mean"), "recall": ("recall", "mean")}).round(4).reset_index()
t5["Latency (ms, FP16)"] = round(lat["gpu_fp16_ms"], 2)
t5["Throughput (FPS)"] = round(1000 / lat["gpu_fp16_ms"], 1)
RESULTS["table5"] = t5.to_dict("records")

t9 = pd.DataFrame([
    {"Stage": "Preprocessing", "Latency (ms)": round(lat["preprocess_ms"], 2)},
    {"Stage": f"Detection, GPU FP16 ({best['model']})", "Latency (ms)": round(lat["gpu_fp16_ms"], 2)},
    {"Stage": "Detection, GPU FP32", "Latency (ms)": round(lat["gpu_fp32_ms"], 2)},
    {"Stage": "Detection, CPU FP32",
     "Latency (ms)": round(lat["cpu_fp32_ms"], 2) if lat.get("cpu_fp32_ms") else None},
])
RESULTS["table9"] = t9.to_dict("records")

blocks = [to_md(pd.DataFrame(RESULTS[f"table4_{CROP_TASK}"]),
                f"Compliance classification ({CROP_TASK})"),
          to_md(t5, "Detection performance"),
          to_md(pd.DataFrame(RESULTS["table6"]), "Per-class detection performance"),
          to_md(t8, "Risk prediction, stratified 5-fold CV"),
          to_md(imp, "SHAP top features"),
          to_md(t9, "Measured inference latency")]
open(f"{CONFIG['OUT']}/paper_tables_{CROP_TASK}.md", "w").write("\n".join(blocks))

for k in ["table4", f"table4_{CROP_TASK}", "table5", "table6", "table8", "table9"]:
    if RESULTS.get(k):
        pd.DataFrame(RESULTS[k]).to_csv(f"{CONFIG['OUT']}/{k}_{CROP_TASK}.csv", index=False)

pkgs = {}
for p in ["torch", "ultralytics", "timm", "scikit-learn", "xgboost", "lightgbm", "shap", "numpy", "pandas"]:
    try: pkgs[p] = md_.version(p)
    except Exception: pkgs[p] = "n/a"

prov = {"run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "config": CONFIG, "packages": pkgs, "hardware": RESULTS.get("hardware"),
        "dataset": RESULTS.get("dataset_audit"), "dedup": RESULTS.get("dedup"),
        "risk_data": RESULTS.get("risk_data"), "shap_model": RESULTS.get("shap_model"),
        "crop_task": CROP_TASK, "crop_counts": RESULTS.get("crop_counts")}
json.dump(prov, open(f"{CONFIG['OUT']}/provenance_{CROP_TASK}.json", "w"), indent=2, default=str)
json.dump(RESULTS, open(f"{CONFIG['OUT']}/all_results_{CROP_TASK}.json", "w"), indent=2, default=str)

zp = os.path.join(WORKDIR, f"ochesaf_results_{CROP_TASK}.zip")
with zipfile.ZipFile(zp, "w") as z:
    for f in os.listdir(CONFIG["OUT"]):
        z.write(os.path.join(CONFIG["OUT"], f), f)

print(open(f"{CONFIG['OUT']}/paper_tables_{CROP_TASK}.md").read())
print(f"\nResults written to: {zp}")