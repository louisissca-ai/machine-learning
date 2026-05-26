import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    fowlkes_mallows_score,
    adjusted_rand_score,
    davies_bouldin_score,
)

# ── 1. Load dataset ──────────────────────────────────────────────────────────
DATA_PATH = "/bohr/clustering-data-fdyl/v1/clustering_dataset.csv"
df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")
print(df.head())

# Separate features and true labels (last column assumed to be label)
if df.iloc[:, -1].dtype in [object, "category"] or df.iloc[:, -1].nunique() < 20:
    y_true = df.iloc[:, -1].values
    X = df.iloc[:, :-1].values
else:
    y_true = None
    X = df.values

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 2. PCA dimensionality reduction to 3D ───────────────────────────────────
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

explained = pca.explained_variance_ratio_
print(f"\nPCA explained variance ratio: {explained}")
print(f"Total explained variance: {explained.sum():.4f}")

# Visualize PCA result (3D scatter)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
scatter = ax.scatter(
    X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],
    c=(y_true if y_true is not None else "steelblue"),
    cmap="tab10", s=15, alpha=0.7
)
ax.set_title("PCA Dimensionality Reduction (3D)", fontsize=13)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
if y_true is not None:
    plt.colorbar(scatter, ax=ax, label="True Label", pad=0.1)
plt.tight_layout()
plt.show()

# ── 3. KMeans clustering ─────────────────────────────────────────────────────
# Try different k values and pick the best by DB index
k_values = [2, 3, 4, 5, 6, 7, 8]
db_scores_km = []
for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_pca)
    db_scores_km.append(davies_bouldin_score(X_pca, labels))

best_k = k_values[np.argmin(db_scores_km)]
print(f"\nBest KMeans k = {best_k}  (DB index = {min(db_scores_km):.4f})")

# Elbow / DB-index plot for k selection
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(k_values, db_scores_km, marker="o", color="royalblue")
ax.axvline(best_k, color="red", linestyle="--", label=f"Best k={best_k}")
ax.set_xlabel("Number of clusters (k)")
ax.set_ylabel("Davies-Bouldin Index (lower=better)")
ax.set_title("KMeans: DB Index vs. k")
ax.legend()
plt.tight_layout()
plt.show()

# Final KMeans with best k
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
km_labels = kmeans.fit_predict(X_pca)

# 3D visualisation of KMeans result
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
scatter = ax.scatter(
    X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],
    c=km_labels, cmap="tab10", s=15, alpha=0.7
)
centers = kmeans.cluster_centers_
ax.scatter(
    centers[:, 0], centers[:, 1], centers[:, 2],
    c="red", marker="X", s=120, zorder=5, label="Centroids"
)
ax.set_title(f"KMeans Clustering (k={best_k})", fontsize=13)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
ax.legend()
plt.colorbar(scatter, ax=ax, label="Cluster", pad=0.1)
plt.tight_layout()
plt.show()

# ── 4. DBSCAN clustering ─────────────────────────────────────────────────────
# Grid-search eps and min_samples by DB index (only over valid clusterings)
eps_values = [0.3, 0.5, 0.7, 1.0, 1.5]
min_samples_values = [3, 5, 8, 10]

best_db_score = np.inf
best_eps, best_ms = eps_values[2], min_samples_values[1]
best_db_labels = None

print("\nDBSCAN grid search:")
for eps in eps_values:
    for ms in min_samples_values:
        db = DBSCAN(eps=eps, min_samples=ms)
        labels = db.fit_predict(X_pca)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        if n_clusters < 2:
            continue
        score = davies_bouldin_score(X_pca[labels != -1], labels[labels != -1])
        print(f"  eps={eps}, min_samples={ms}: clusters={n_clusters}, DB={score:.4f}")
        if score < best_db_score:
            best_db_score = score
            best_eps, best_ms = eps, ms
            best_db_labels = labels.copy()

print(f"\nBest DBSCAN: eps={best_eps}, min_samples={best_ms}  (DB={best_db_score:.4f})")

if best_db_labels is None:
    best_db_labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X_pca)

# 3D visualisation of DBSCAN result
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
noise_mask = best_db_labels == -1
scatter = ax.scatter(
    X_pca[~noise_mask, 0], X_pca[~noise_mask, 1], X_pca[~noise_mask, 2],
    c=best_db_labels[~noise_mask], cmap="tab10", s=15, alpha=0.7, label="Core points"
)
if noise_mask.any():
    ax.scatter(
        X_pca[noise_mask, 0], X_pca[noise_mask, 1], X_pca[noise_mask, 2],
        c="grey", s=10, alpha=0.4, marker="x", label=f"Noise ({noise_mask.sum()})"
    )
ax.set_title(f"DBSCAN Clustering (eps={best_eps}, min_samples={best_ms})", fontsize=13)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
ax.legend()
plt.colorbar(scatter, ax=ax, label="Cluster", pad=0.1)
plt.tight_layout()
plt.show()

# ── 5. Performance evaluation ────────────────────────────────────────────────
def evaluate(name, y_pred, y_true, X_eval):
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    n_clusters = len(set(y_pred)) - (1 if -1 in y_pred else 0)
    print(f"  Number of clusters: {n_clusters}")

    # DB index (unsupervised — excludes noise points for DBSCAN)
    mask = y_pred != -1
    if mask.sum() > 0 and len(set(y_pred[mask])) >= 2:
        db = davies_bouldin_score(X_eval[mask], y_pred[mask])
        print(f"  Davies-Bouldin Index (lower=better): {db:.4f}")
    else:
        print("  Davies-Bouldin Index: N/A")

    # Supervised metrics — only when true labels are available
    if y_true is not None:
        yt = y_true[mask]
        yp = y_pred[mask]
        fm = fowlkes_mallows_score(yt, yp)
        ri = adjusted_rand_score(yt, yp)
        print(f"  Fowlkes-Mallows Index (higher=better): {fm:.4f}")
        print(f"  Adjusted Rand Index  (higher=better):  {ri:.4f}")
    else:
        print("  FM / Rand indices: not computed (no ground-truth labels found)")

evaluate("KMeans", km_labels, y_true, X_pca)
evaluate("DBSCAN", best_db_labels, y_true, X_pca)

# ── 6. Side-by-side comparison plot ─────────────────────────────────────────
fig = plt.figure(figsize=(14, 5))

ax1 = fig.add_subplot(121, projection="3d")
ax1.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],
            c=km_labels, cmap="tab10", s=10, alpha=0.6)
ax1.set_title(f"KMeans (k={best_k})", fontsize=12)
ax1.set_xlabel("PC1"); ax1.set_ylabel("PC2"); ax1.set_zlabel("PC3")

ax2 = fig.add_subplot(122, projection="3d")
colors = np.where(best_db_labels == -1, "grey", best_db_labels.astype(str))
ax2.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],
            c=best_db_labels, cmap="tab10", s=10, alpha=0.6)
ax2.set_title(f"DBSCAN (eps={best_eps}, ms={best_ms})", fontsize=12)
ax2.set_xlabel("PC1"); ax2.set_ylabel("PC2"); ax2.set_zlabel("PC3")

plt.suptitle("KMeans vs DBSCAN Clustering Comparison", fontsize=14, y=1.02)
plt.tight_layout()
plt.show()
