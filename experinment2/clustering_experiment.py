import os
import csv
import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import fowlkes_mallows_score, adjusted_rand_score, davies_bouldin_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
_fig_counter = [0]

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def save_fig(name):
    _fig_counter[0] += 1
    path = os.path.join(OUT_DIR, f"{_fig_counter[0]:02d}_{name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

def scatter3d(ax, X, labels=None, color=None, title=""):
    if color is not None:
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=color, s=20, alpha=0.8)
    else:
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=labels, cmap="tab10", s=20, alpha=0.8)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
    ax.tick_params(labelsize=7)

# ── 1. Dataset ───────────────────────────────────────────────────────────────
X, y_true = make_blobs(n_samples=300, n_features=5, centers=4, random_state=42)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 2. PCA ───────────────────────────────────────────────────────────────────
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)
explained = pca.explained_variance_ratio_
print(f"PCA explained variance: {explained}, total={explained.sum():.4f}")

fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(111, projection="3d")
scatter3d(ax, X_pca, color="orchid", title="PCA Dimensionality Reduction (3D)")
plt.tight_layout()
save_fig("pca_3d")

# ── 3. KMeans: k=2,3,4 side-by-side ─────────────────────────────────────────
k_list = [2, 3, 4]
km_results = {}
km_rows = []
print("\nKMeans metrics:")
print(f"{'k':>4} {'FMI':>8} {'RI':>8} {'DBI':>8}")
for k in k_list:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_pca)
    km_results[k] = labels
    fmi = fowlkes_mallows_score(y_true, labels)
    ri  = adjusted_rand_score(y_true, labels)
    dbi = davies_bouldin_score(X_pca, labels)
    print(f"{k:>4} {fmi:>8.4f} {ri:>8.4f} {dbi:>8.4f}")
    km_rows.append([k, fmi, ri, dbi])

with open(os.path.join(OUT_DIR, 'kmeans_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['k', 'FMI', 'RI', 'DBI'])
    w.writerows(km_rows)

fig = plt.figure(figsize=(13, 4))
for i, k in enumerate(k_list):
    ax = fig.add_subplot(1, 3, i+1, projection="3d")
    scatter3d(ax, X_pca, labels=km_results[k], title=f"$k = {k}$")
plt.suptitle("KMeans 聚类结果", fontsize=13, y=1.01)
plt.tight_layout()
save_fig("kmeans_comparison")

# ── 4. DBSCAN: fix MinPts=10, vary eps ───────────────────────────────────────
fixed_ms = 10
eps_list = [0.3, 0.5, 0.8]
print(f"\nDBSCAN (MinPts={fixed_ms}) metrics:")
print(f"{'eps':>6} {'clusters':>9} {'FMI':>8} {'RI':>8} {'DBI':>8}")

eps_rows = []
fig = plt.figure(figsize=(13, 4))
for i, eps in enumerate(eps_list):
    db = DBSCAN(eps=eps, min_samples=fixed_ms)
    labels = db.fit_predict(X_pca)
    n_cl = len(set(labels)) - (1 if -1 in labels else 0)
    mask = labels != -1
    fmi = fowlkes_mallows_score(y_true[mask], labels[mask]) if mask.sum() > 0 else float("nan")
    ri  = adjusted_rand_score(y_true[mask], labels[mask]) if mask.sum() > 0 else float("nan")
    dbi = davies_bouldin_score(X_pca[mask], labels[mask]) if mask.sum() > 1 and len(set(labels[mask])) >= 2 else float("nan")
    print(f"{eps:>6} {n_cl:>9} {fmi:>8.4f} {ri:>8.4f} {dbi:>8.4f}")
    eps_rows.append([eps, n_cl, fmi, ri, dbi])
    ax = fig.add_subplot(1, 3, i+1, projection="3d")
    scatter3d(ax, X_pca, labels=labels, title=f"$\\varepsilon = {eps}$")
plt.suptitle(f"DBSCAN 聚类结果 (MinPts={fixed_ms})", fontsize=13, y=1.01)
plt.tight_layout()
save_fig("dbscan_vary_eps")

with open(os.path.join(OUT_DIR, 'dbscan_vary_eps_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['eps', 'clusters', 'FMI', 'RI', 'DBI'])
    w.writerows(eps_rows)

# ── 5. DBSCAN: fix eps=4, vary MinPts ────────────────────────────────────────
fixed_eps = 0.5
ms_list = [3, 5, 10]
print(f"\nDBSCAN (eps={fixed_eps}) metrics:")
print(f"{'MinPts':>8} {'clusters':>9} {'FMI':>8} {'RI':>8} {'DBI':>8}")

ms_rows = []
fig = plt.figure(figsize=(13, 4))
for i, ms in enumerate(ms_list):
    db = DBSCAN(eps=fixed_eps, min_samples=ms)
    labels = db.fit_predict(X_pca)
    n_cl = len(set(labels)) - (1 if -1 in labels else 0)
    mask = labels != -1
    fmi = fowlkes_mallows_score(y_true[mask], labels[mask]) if mask.sum() > 0 else float("nan")
    ri  = adjusted_rand_score(y_true[mask], labels[mask]) if mask.sum() > 0 else float("nan")
    dbi = davies_bouldin_score(X_pca[mask], labels[mask]) if mask.sum() > 1 and len(set(labels[mask])) >= 2 else float("nan")
    print(f"{ms:>8} {n_cl:>9} {fmi:>8.4f} {ri:>8.4f} {dbi:>8.4f}")
    ms_rows.append([ms, n_cl, fmi, ri, dbi])
    ax = fig.add_subplot(1, 3, i+1, projection="3d")
    scatter3d(ax, X_pca, labels=labels, title=f"MinPts $= {ms}$")
plt.suptitle(f"DBSCAN 聚类结果 ($\\varepsilon={fixed_eps}$)", fontsize=13, y=1.01)
plt.tight_layout()
save_fig("dbscan_vary_minpts")

with open(os.path.join(OUT_DIR, 'dbscan_vary_minpts_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['MinPts', 'clusters', 'FMI', 'RI', 'DBI'])
    w.writerows(ms_rows)
