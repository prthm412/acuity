"""
export_web_assets.py

What it does
------------
1. Loads your trained ONNX model and the saved feature scaler.
2. Runs the model on every row of train.csv / val.csv / test.csv. Each row is one
   pose (mesh x LOD x azimuth x distance) with its 38 features already computed.
3. SELF-CHECK: recomputes the SRCC on the test split. It must be close to the
   reported 0.9224, otherwise nothing is written (use --force to override).
4. Writes web-assets/ with everything the web page needs:
     scores.json   per showcase mesh: LOD info, predicted score grid, true (LPIPS) score grid
     results.json  test-split metrics and the 400 test points for a scatter plot
     meshes/*.glb  3 showcase meshes x 5 LODs, centred and scaled to unit bounding radius

"""
import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import trimesh
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore", category=UserWarning)

SHOWCASE = ["stanford-bunny", "cow", "homer"]   # bunny = train, cow/homer = held-out test
REPORTED_TEST_SRCC = 0.9224
SRCC_TOLERANCE = 0.01
N_LODS = 5
META_COLS = 7        # image_path ... quality_score; the 38 features follow
N_FEATURES = 38


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None, help="project root (default: auto-detected)")
    p.add_argument("--out", default=None, help="output folder (default: <root>/web-assets)")
    p.add_argument("--force", action="store_true", help="write files even if the self-check fails")
    return p.parse_args()


def load_data(proc):
    frames = []
    for split in ("train", "val", "test"):
        df = pd.read_csv(proc / f"{split}.csv")
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    feat_cols = list(df.columns[META_COLS:META_COLS + N_FEATURES])
    if len(feat_cols) != N_FEATURES or feat_cols[0] != "tri_count_log" or feat_cols[-1] != "screen_log":
        sys.exit(f"Unexpected CSV columns: {feat_cols[:2]} ... {feat_cols[-2:]}")
    df["azimuth"] = pd.to_numeric(df["azimuth"])
    return df, feat_cols


def run_model(df, feat_cols, onnx_path, scaler):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    X = df[feat_cols].to_numpy(dtype=np.float64)
    # The CSVs should hold raw features. If they already look standardised, do not scale twice.
    train_means = df.loc[df["split"] == "train", feat_cols].mean().abs().max()
    already_scaled = bool(train_means < 0.1)
    if not already_scaled:
        X = scaler.transform(X)
    X = X.astype(np.float32)
    out = []
    for i in range(0, len(X), 512):
        out.append(sess.run(None, {input_name: X[i:i + 512]})[0].reshape(-1))
    return np.concatenate(out), already_scaled


def metrics(y, p):
    return {
        "srcc": float(spearmanr(y, p)[0]),
        "plcc": float(pearsonr(y, p)[0]),
        "mse": float(np.mean((y - p) ** 2)),
        "mae": float(np.mean(np.abs(y - p))),
    }


def export_mesh(name, lod_dir, out_dir):
    """Convert the 5 LOD OBJs of one mesh to GLB, sharing one centre/scale so they stay aligned."""
    meshes = []
    for lod in range(N_LODS):
        path = lod_dir / f"{name}_lod{lod}.obj"
        if not path.exists():
            sys.exit(f"Missing LOD file: {path}")
        meshes.append(trimesh.load(str(path), process=False, force="mesh"))
    base = np.asarray(meshes[0].vertices, dtype=np.float64)
    center = (base.min(axis=0) + base.max(axis=0)) / 2.0
    radius = float(np.linalg.norm(base - center, axis=1).max())
    lods = []
    for lod, m in enumerate(meshes):
        m.vertices = (np.asarray(m.vertices, dtype=np.float64) - center) / radius
        glb = out_dir / f"{name}_lod{lod}.glb"
        m.export(str(glb))
        lods.append({
            "lod": lod,
            "triangles": int(len(m.faces)),
            "file": f"meshes/{glb.name}",
            "kb": round(glb.stat().st_size / 1024, 1),
        })
    return {"radius_original_units": radius, "lods": lods}


def build_grid(sub):
    """Return azimuths, distance multipliers/labels and [lod][azimuth][distance] grids."""
    azs = sorted(sub["azimuth"].unique().tolist())
    dists = sorted(sub["distance_multiplier"].unique().tolist())
    label_of = dict(zip(sub["distance_multiplier"], sub["distance_label"]))
    pred = np.full((N_LODS, len(azs), len(dists)), np.nan)
    true = np.full_like(pred, np.nan)
    for r in sub.itertuples():
        i, a, d = int(r.lod_level), azs.index(r.azimuth), dists.index(r.distance_multiplier)
        pred[i, a, d] = r.pred
        true[i, a, d] = r.quality_score
    if np.isnan(pred).any():
        sys.exit(f"Incomplete grid for {sub['mesh_name'].iloc[0]} (expected "
                 f"{N_LODS * len(azs) * len(dists)} poses, found {len(sub)})")
    return azs, dists, [label_of[d] for d in dists], pred, true


def print_table(title, grid, labels):
    mean = grid.mean(axis=1)  # average over azimuths -> [lod][distance]
    print(f"\n  {title}")
    print("          " + "".join(f"{l:>11}" for l in labels))
    for lod in range(N_LODS):
        print(f"  LOD{lod}    " + "".join(f"{v:11.3f}" for v in mean[lod]))


def main():
    args = parse_args()
    root = Path(args.root) if args.root else Path(__file__).resolve().parents[2]
    out = Path(args.out) if args.out else root / "web-assets"
    proc = root / "data" / "processed"

    print(f"Project root: {root}")
    df, feat_cols = load_data(proc)
    with open(proc / "feature_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    print("Running the ONNX model on all rows ...")
    df["pred"], already_scaled = run_model(df, feat_cols, root / "data" / "models" / "lod_perception.onnx", scaler)
    print(f"  rows: {len(df)}   CSV features already scaled: {already_scaled}")

    test = df[df["split"] == "test"]
    m = metrics(test["quality_score"].to_numpy(), test["pred"].to_numpy())
    print(f"\nSELF-CHECK on the test split ({sorted(test['mesh_name'].unique())}, {len(test)} rows)")
    print(f"  SRCC {m['srcc']:.4f}  (reported {REPORTED_TEST_SRCC})   PLCC {m['plcc']:.4f}   "
          f"MSE {m['mse']:.6f}   MAE {m['mae']:.4f}")
    if abs(m["srcc"] - REPORTED_TEST_SRCC) > SRCC_TOLERANCE:
        print("  CHECK FAILED: SRCC is not close to the reported value.")
        if not args.force:
            print("  Nothing was written. Send me this output; do not use --force yet.")
            sys.exit(1)
        print("  --force given, continuing anyway.")
    else:
        print("  CHECK PASSED")

    (out / "meshes").mkdir(parents=True, exist_ok=True)
    scores = {
        "note": "pred = trained model output; label = 1 - LPIPS(VGG) vs the LOD0 render at the same pose",
        "meshes": {},
    }
    for name in SHOWCASE:
        sub = df[df["mesh_name"] == name]
        if sub.empty:
            sys.exit(f"Mesh '{name}' not found in the CSVs")
        split = sub["split"].iloc[0]
        print(f"\n=== {name}  (split: {split}, {len(sub)} poses) ===")
        info = export_mesh(name, proc / "lod_cache", out / "meshes")
        azs, dists, labels, pred, true = build_grid(sub)
        print("  triangles per LOD:", [l["triangles"] for l in info["lods"]],
              "  GLB total KB:", round(sum(l["kb"] for l in info["lods"]), 1))
        print_table("model prediction (mean over azimuths)", pred, labels)
        print_table("true label (mean over azimuths)", true, labels)
        scores["meshes"][name] = {
            "split": split,
            "radius_original_units": info["radius_original_units"],
            "lods": info["lods"],
            "azimuths_deg": azs,
            "distance_multipliers": dists,
            "distance_labels": labels,
            "pred": np.round(pred, 5).tolist(),    # [lod][azimuth][distance]
            "label": np.round(true, 5).tolist(),
        }

    results = {
        "test_split": {"meshes": sorted(test["mesh_name"].unique().tolist()), "n": int(len(test)), **m},
        "reported_baseline": {
            "geometric_srcc": 0.7145,
            "geometric_mse": 0.2086,
            "note": "quoted from the earlier evaluation run; not recomputed by this script",
        },
        "test_points": [
            {"mesh": r.mesh_name, "lod": int(r.lod_level),
             "label": round(float(r.quality_score), 4), "pred": round(float(r.pred), 4)}
            for r in test.itertuples()
        ],
    }
    with open(out / "scores.json", "w") as f:
        json.dump(scores, f, separators=(",", ":"))
    with open(out / "results.json", "w") as f:
        json.dump(results, f, separators=(",", ":"))

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\nDone. Wrote {out}  ({total / 1e6:.1f} MB total)")


if __name__ == "__main__":
    main()