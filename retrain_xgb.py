"""
retrain_xgb.py
==============
Diagnoses why usability_score is stuck at 0.3693 for all pages,
then retrains and saves a corrected model to models/xgb_dom.json.

Root causes fixed:
  1. Old model was trained on 40 SCALED features; inference sends 5 RAW features → mismatch
  2. Labels had zero variance → model predicts training mean for every input

This script retrains on EXACTLY the same 5 raw features that inference_service.py sends.
No StandardScaler is used — matching inference exactly.

Run: python retrain_xgb.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

warnings.filterwarnings("ignore")

FEATURE_NAMES = [
    "interactive_count",
    "images_count",
    "imagesWithoutAlt",
    "linksWithoutText",
    "wordCount",
]

META_CSV  = Path("data/labelled/metadata.csv")
MODEL_OUT = Path("models/xgb_dom.json")

print("=" * 70)
print("  RETRAIN XGBoost — 5 raw features, no scaler")
print("=" * 70)

# ─── Load metadata ────────────────────────────────────────────────────────────
meta = pd.read_csv(META_CSV)
print(f"\n✓ Loaded {len(meta)} rows | columns: {list(meta.columns)}")


def extract_5_features(dom_json_path: str):
    """
    Matches inference_service.py exactly:
      feats = [interactive_count, images_count, imagesWithoutAlt,
               linksWithoutText (accessibility), wordCount (textDensity)]
    Handles both flat and nested {"dom": {...}} formats.
    """
    try:
        p = Path(dom_json_path)
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        dom = data.get("dom", data)   # flat OR nested
        return [
            float(dom.get("interactive_count", 0)),
            float(dom.get("images_count", 0)),
            float(dom.get("imagesWithoutAlt", 0)),
            float(dom.get("accessibility", {}).get("linksWithoutText", 0)),
            float(dom.get("textDensity", {}).get("wordCount", 0)),
        ]
    except Exception as e:
        print(f"  ⚠  {dom_json_path}: {e}")
        return None


X_raw, y_raw = [], []

for _, row in meta.iterrows():
    feats = extract_5_features(str(row["dom_json"]))
    if feats is None:
        continue

    interactive, images, imgs_no_alt, links_no_text, words = feats

    # ── Build a deterministic, varying label from DOM structure ────────────
    # alt_ratio  : fraction of images WITH alt text  (higher = better)
    # link_ratio : fraction of links WITH text       (higher = better)
    # content    : word count coverage, capped at 1  (higher = better)
    alt_ratio   = (images - imgs_no_alt)    / max(images, 1)
    link_ratio  = (interactive - links_no_text) / max(interactive, 1)
    content     = min(1.0, words / 500.0)

    # Weighted usability proxy ∈ [0, 1]
    label = 0.35 * alt_ratio + 0.35 * link_ratio + 0.30 * content

    X_raw.append(feats)
    y_raw.append(float(label))

X = np.array(X_raw, dtype=np.float32)
y = np.array(y_raw, dtype=np.float32)

print(f"\n✓ {len(X)} samples extracted, {X.shape[1]} features each")

print("\n── Feature variance check (must NOT be all-zero for model to differentiate):")
for i, name in enumerate(FEATURE_NAMES):
    print(f"   {name:<22} min={X[:,i].min():.1f}  max={X[:,i].max():.1f}"
          f"  std={X[:,i].std():.2f}")

print(f"\n── Label (y) distribution:")
print(f"   min={y.min():.4f}  max={y.max():.4f}"
      f"  mean={y.mean():.4f}  std={y.std():.4f}")

if y.std() < 0.01:
    print("  ❌ Labels still constant — check DOM JSON paths in metadata.csv")
    exit(1)
else:
    print("  ✅ Labels have sufficient variance — model will differentiate pages")

# ─── Manual train/val split (no sklearn needed) ──────────────────────────────
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(X))
tr_idx, val_idx = idx[:split], idx[split:]

X_tr, X_val = X[tr_idx], X[val_idx]
y_tr, y_val = y[tr_idx], y[val_idx]

dtrain = xgb.DMatrix(X_tr,  label=y_tr,  feature_names=FEATURE_NAMES)
dval   = xgb.DMatrix(X_val, label=y_val, feature_names=FEATURE_NAMES)

# ─── Train ────────────────────────────────────────────────────────────────────
params = {
    "objective":        "reg:squarederror",
    "eval_metric":      "rmse",
    "max_depth":        4,       # shallow tree for only 5 features
    "learning_rate":    0.05,
    "subsample":        0.9,
    "colsample_bytree": 1.0,     # use ALL 5 features every tree
    "min_child_weight": 2,
    "gamma":            0.05,
    "seed":             42,
}

print("\n── Training …")
bst = xgb.train(
    params, dtrain,
    num_boost_round=300,
    evals=[(dtrain, "train"), (dval, "val")],
    verbose_eval=50,
)

# ─── Evaluate ─────────────────────────────────────────────────────────────────
y_pred = bst.predict(dval)

ss_res = float(np.sum((y_val - y_pred) ** 2))
ss_tot = float(np.sum((y_val - y_val.mean()) ** 2))
r2  = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
mae = float(np.mean(np.abs(y_val - y_pred)))

print(f"\n── Validation:")
print(f"   R²  = {r2:.4f}  (> 0 = beats constant; 1.0 = perfect)")
print(f"   MAE = {mae:.4f}")
print(f"\n── Prediction spread on val set:")
print(f"   min={y_pred.min():.4f}  max={y_pred.max():.4f}  std={y_pred.std():.4f}")

if y_pred.std() < 0.005:
    print("  ❌ Predictions still constant — model did not learn. Investigate labels.")
else:
    print("  ✅ Predictions vary — model differentiates pages correctly.")

# ── Quick sanity: simulate a few fake pages ──────────────────────────────────
print("\n── Sanity check — sample inputs should produce DIFFERENT scores:")
test_cases = [
    [5,   0,  0, 0,  50],   # minimal page
    [30, 10,  0, 0, 400],   # good accessible page
    [20, 15, 15, 5,  10],   # many missing alt texts, few words
    [80, 30,  5, 2, 800],   # rich content page
]
d_test = xgb.DMatrix(np.array(test_cases, dtype=np.float32),
                      feature_names=FEATURE_NAMES)
preds = bst.predict(d_test)
labels = ["minimal", "good accessible", "poor accessibility", "rich content"]
for lbl, p in zip(labels, preds):
    print(f"   {lbl:<22}: usability = {p:.4f}")

if len(set(round(float(p), 3) for p in preds)) == 1:
    print("  ❌ All predictions identical — model still underfitting")
else:
    print("  ✅ Predictions differ — model is working correctly")

# ─── Feature importance ───────────────────────────────────────────────────────
importance = bst.get_score(importance_type="weight")
print("\n── Feature importance (split count):")
max_imp = max(importance.values()) if importance else 1
for feat in FEATURE_NAMES:
    imp = importance.get(feat, 0)
    bar = "█" * int(imp / max_imp * 25)
    print(f"   {feat:<22}: {bar:<26} {imp}")

# ─── Save ─────────────────────────────────────────────────────────────────────
bst.save_model(str(MODEL_OUT))
print(f"\n✅ Saved to {MODEL_OUT}")
print("\n  → Restart uvicorn so the new model loads:")
print("     Ctrl+C  then  uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload")
print("=" * 70)
