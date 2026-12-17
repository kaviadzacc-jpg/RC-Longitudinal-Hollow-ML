#!/usr/bin/env python3
"""
Pure-Python ML baseline for RC longitudinal hollow beams.
- No external libraries required.
- Reads a CSV, auto-detects common column names, builds features,
  trains multivariate linear regression (normal equation),
  evaluates and saves model parameters.

Usage:
    python train_beam_pure_python.py

Make sure your CSV file (e.g., RC Longitudinal Hollow Beam (1).csv) is in the same folder,
or edit CSV_PATH below.
"""
import csv, math, random, json, sys, os
from collections import defaultdict

CSV_PATH = "RC Longitudinal Hollow Beam (1).csv"  # change if needed
RANDOM_SEED = 42
TRAIN_RATIO = 0.8

# ------------------ Utilities ------------------
def to_float(x):
    try:
        return float(x)
    except:
        return 0.0

def mean(xs):
    return sum(xs)/len(xs) if xs else 0.0

# ------------------ CSV loading & header analysis ------------------
def load_csv_and_detect_columns(path):
    if not os.path.exists(path):
        print("ERROR: CSV not found at", path)
        sys.exit(1)
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        headers = reader.fieldnames
    if not headers:
        print("ERROR: CSV header not found or file empty.")
        sys.exit(1)
    # normalize header names
    hdr_map = {h: h.strip() for h in headers}

    # detection heuristics (lowercase)
    lower = {h: h.lower() for h in headers}

    # primary geometric columns
    col_L = next((h for h in headers if any(k in lower[h] for k in ["length", "len", "l " , "l\t", "span"])), None)
    col_B = next((h for h in headers if any(k in lower[h] for k in ["breadth", "width", "b ", "width"])), None)
    col_H = next((h for h in headers if any(k in lower[h] for k in ["height", "h " , "depth"])), None)

    # target columns
    col_ultimate = next((h for h in headers if any(k in lower[h] for k in ["ultimate", "ultimate_load", "ultimate load", "peak load", "capacity", "u_load"])), None)
    col_deflection = next((h for h in headers if any(k in lower[h] for k in ["deflect", "max_deflection", "deflection", "mid_deflection", "max deflection"])), None)

    # hole-related columns: diameter or dia or d1,d2...
    hole_cols = [h for h in headers if ("dia" in lower[h] or "diam" in lower[h] or lower[h].startswith('d') and any(ch.isdigit() for ch in lower[h]))]
    # also include columns that contain 'hole' and a number
    hole_cols += [h for h in headers if ("hole" in lower[h] and any(ch.isdigit() for ch in lower[h]))]
    # unique
    hole_cols = list(dict.fromkeys(hole_cols))

    # number-of-holes column
    col_nholes = next((h for h in headers if any(k in lower[h] for k in ["num_hole", "n_holes", "holes", "no_holes", "number_of_holes", "count_holes"])), None)

    # top distance columns (distance from top to holes)
    top_cols = [h for h in headers if any(k in lower[h] for k in ["top", "dist", "depth", "y", "from_top"])]
    # choose those that likely relate to hole positions (contain 'hole' or 'y')
    top_cols = [h for h in top_cols if 'hole' in lower[h] or 'y' in lower[h] or 'top' in lower[h]]

    # fallback: if no target found, try common names
    if not col_ultimate:
        for candidate in ["ultimate_load", "Ultimate Load", "UltimateLoad", "Ultimate_Load"]:
            if candidate in headers:
                col_ultimate = candidate
                break
    if not col_deflection:
        for candidate in ["deflection", "Deflection", "max_deflection", "Max Deflection"]:
            if candidate in headers:
                col_deflection = candidate
                break

    info = {
        "headers": headers,
        "col_L": col_L,
        "col_B": col_B,
        "col_H": col_H,
        "col_ultimate": col_ultimate,
        "col_deflection": col_deflection,
        "hole_cols": hole_cols,
        "col_nholes": col_nholes,
        "top_cols": top_cols
    }
    return rows, info

# ------------------ Feature building ------------------
def build_features_targets(rows, info, max_hole_cols=10):
    X = []   # feature vectors (list)
    Y = []   # targets [ultimate, deflection]
    # iterate rows
    for r in rows:
        # read primary geometry
        L = to_float(r.get(info['col_L'], 0)) if info['col_L'] else 0.0
        B = to_float(r.get(info['col_B'], 0)) if info['col_B'] else 0.0
        H = to_float(r.get(info['col_H'], 0)) if info['col_H'] else 0.0

        # hole diameters
        hole_diams = []
        for hc in info['hole_cols']:
            d = to_float(r.get(hc, 0))
            if d > 0:
                hole_diams.append(d)
        # if there's a count column but no diam columns, assume holes exist but diam missing -> 0
        n_holes = int(to_float(r.get(info['col_nholes'], len(hole_diams) if hole_diams else 0)))

        # pad/truncate hole_diams to fixed length
        if len(hole_diams) < max_hole_cols:
            hole_diams += [0.0] * (max_hole_cols - len(hole_diams))
        else:
            hole_diams = hole_diams[:max_hole_cols]

        # distances from top (if present) - try to average relevant top columns
        top_vals = []
        for tc in info['top_cols']:
            top_vals.append(to_float(r.get(tc, 0)))
        avg_top = mean([v for v in top_vals if v != 0]) if top_vals else 0.0

        # derived physics features
        A = B * H if (B and H) else 0.0
        area_removed = sum((math.pi * d * d / 4.0) for d in hole_diams)
        hole_area_ratio = (area_removed / A) if A else 0.0
        # approx inertia for rectangle: I = B*H^3 / 12
        I = (B * (H**3) / 12.0) if (B and H) else 0.0
        # crude net inertia estimate: subtract small round hole inertias approx (very rough)
        I_net = max(I - sum((math.pi * (d**4) / 64.0) for d in hole_diams), 1e-9)

        # assemble features: include raw and derived, plus a fixed intercept term
        feats = [
            1.0,      # intercept
            L, B, H,
            A, I, I_net,
            area_removed, hole_area_ratio,
            n_holes, avg_top
        ]
        # also append the fixed-length hole diameters (so model can learn effect per-hole)
        feats += hole_diams  # length = max_hole_cols

        # target values: try to find target columns
        ult = to_float(r.get(info['col_ultimate'], 0)) if info['col_ultimate'] else 0.0
        defl = to_float(r.get(info['col_deflection'], 0)) if info['col_deflection'] else 0.0

        # skip rows that have zero for both targets (likely invalid)
        if ult == 0.0 and defl == 0.0:
            # still include? we'll skip to be safer
            continue

        X.append(feats)
        Y.append([ult, defl])
    return X, Y

# ------------------ Linear algebra (pure python) ------------------
def transpose(A):
    return list(map(list, zip(*A))) if A else []

def matmul(A, B):
    # A (m x n) * B (n x p)
    m = len(A); n = len(A[0]); p = len(B[0])
    C = [[0.0]*p for _ in range(m)]
    for i in range(m):
        for k in range(n):
            aik = A[i][k]
            for j in range(p):
                C[i][j] += aik * B[k][j]
    return C

def gaussian_solve(A, b):
    # A: n x n, b: n
    n = len(A)
    # create augmented matrix
    M = [A[i][:] + [b[i]] for i in range(n)]
    # forward elimination with partial pivoting
    for k in range(n):
        # find pivot
        maxrow = max(range(k, n), key=lambda r: abs(M[r][k]))
        if abs(M[maxrow][k]) < 1e-12:
            raise Exception("Singular matrix / ill-conditioned (try more data or regularize)")
        M[k], M[maxrow] = M[maxrow], M[k]
        # eliminate
        for i in range(k+1, n):
            factor = M[i][k] / M[k][k]
            for j in range(k, n+1):
                M[i][j] -= factor * M[k][j]
    # back substitution
    x = [0.0]*n
    for i in range(n-1, -1, -1):
        s = M[i][n]
        for j in range(i+1, n):
            s -= M[i][j] * x[j]
        x[i] = s / M[i][i]
    return x

def solve_normal_eq(X, y_vec):
    # X: m x n, y_vec: m
    Xt = transpose(X)    # n x m
    XtX = matmul(Xt, X)  # n x n
    Xty = matmul(Xt, [[v] for v in y_vec])  # n x 1
    Xty = [r[0] for r in Xty]
    theta = gaussian_solve(XtX, Xty)
    return theta

def predict_theta(theta, x):
    return sum(t * xi for t, xi in zip(theta, x))

# ------------------ Evaluation ------------------
def evaluate(X, Y, thetas):
    m = len(X)
    preds = []
    for xi in X:
        preds.append([predict_theta(theta, xi) for theta in thetas])
    n_targets = len(thetas)
    maes = [0.0]*n_targets
    rmses = [0.0]*n_targets
    for i in range(m):
        for t in range(n_targets):
            err = preds[i][t] - Y[i][t]
            maes[t] += abs(err)
            rmses[t] += err*err
    for t in range(n_targets):
        maes[t] /= m
        rmses[t] = math.sqrt(rmses[t] / m) if m>0 else 0.0
    return maes, rmses, preds

# ------------------ Main flow ------------------
def main():
    random.seed(RANDOM_SEED)

    rows, info = load_csv_and_detect_columns(CSV_PATH)
    print("Loaded CSV with headers:", info['headers'])
    print("Detected columns:")
    print("  Length:", info['col_L'])
    print("  Breadth/Width:", info['col_B'])
    print("  Height:", info['col_H'])
    print("  Hole diameter columns:", info['hole_cols'])
    print("  Number-of-holes column:", info['col_nholes'])
    print("  Top-distance columns:", info['top_cols'])
    print("  Ultimate target:", info['col_ultimate'])
    print("  Deflection target:", info['col_deflection'])

    X_all, Y_all = build_features_targets(rows, info, max_hole_cols=6)  # 6 hole columns kept by default
    n_samples = len(X_all)
    if n_samples < 5:
        print("WARNING: only", n_samples, "usable samples parsed. Linear regression may be unreliable.")
    print("Prepared", n_samples, "samples with", len(X_all[0]) if X_all else 0, "features each.")

    # shuffle and split
    idxs = list(range(n_samples))
    random.shuffle(idxs)
    split = int(TRAIN_RATIO * n_samples)
    train_idx = idxs[:split]
    test_idx = idxs[split:]

    X_train = [X_all[i] for i in train_idx]
    Y_train = [Y_all[i] for i in train_idx]
    X_test = [X_all[i] for i in test_idx]
    Y_test = [Y_all[i] for i in test_idx]

    # train separate theta per target
    num_targets = len(Y_all[0]) if Y_all else 0
    thetas = []
    for t in range(num_targets):
        y_vec = [Y_train[i][t] for i in range(len(Y_train))]
        try:
            theta = solve_normal_eq(X_train, y_vec)
        except Exception as e:
            print("ERROR training target", t, ":", e)
            print("Try increasing samples or using Colab with sklearn.")
            return
        thetas.append(theta)

    # evaluate on train & test
    train_mae, train_rmse, _ = evaluate(X_train, Y_train, thetas)
    test_mae, test_rmse, preds = evaluate(X_test, Y_test, thetas)

    target_names = ['ultimate_load', 'max_deflection'][:num_targets]
    print("\nTraining results:")
    for i in range(num_targets):
        print(f"  {target_names[i]} - train MAE: {train_mae[i]:.4f}, train RMSE: {train_rmse[i]:.4f}")

    print("\nTest results:")
    for i in range(num_targets):
        print(f"  {target_names[i]} - test MAE: {test_mae[i]:.4f}, test RMSE: {test_rmse[i]:.4f}")

    # show a few predictions vs ground truth
    print("\nSome test predictions (GT vs Pred):")
    for i in range(min(6, len(X_test))):
        print("GT:", Y_test[i], "Pred:", [round(p,4) for p in preds[i]])

    # save thetas
    model_out = {"feature_count": len(X_all[0]) if X_all else 0, "thetas": thetas, "feature_description": "Intercept, L,B,H,A,I,I_net,area_removed,hole_area_ratio,n_holes,avg_top, d1..d6"}
    with open("linear_model_theta.json", "w", encoding='utf-8') as f:
        json.dump(model_out, f, indent=2)
    print("\nModel saved to linear_model_theta.json")

    # Example: predict a new sample using mean feature values as base
    if X_all:
        mean_feat = [mean([x[j] for x in X_all]) for j in range(len(X_all[0]))]
        sample_pred = [predict_theta(theta, mean_feat) for theta in thetas]
        print("\nExample prediction for mean-feature sample:", [round(v,4) for v in sample_pred])

if __name__ == "__main__":
    main()
