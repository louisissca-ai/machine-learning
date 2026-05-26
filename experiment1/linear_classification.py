import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，适合脚本运行

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                              roc_curve, auc, classification_report)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
import os

# ============================================================
# 1. 数据加载
# ============================================================
DATA_PATH = '/bohr/linear-data-1qcn/v1/linear_classification_dataset.csv'

try:
    import pandas as pd
    df = pd.read_csv(DATA_PATH)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    # 若标签是字符串，转为整数
    if y.dtype == object:
        from sklearn.preprocessing import LabelEncoder
        y = LabelEncoder().fit_transform(y)
    print(f"成功加载数据集: {DATA_PATH}，样本数={X.shape[0]}，特征数={X.shape[1]}")
    # 若特征超过2维，只取前两维用于可视化
    X_vis = X[:, :2]
except Exception:
    print("未找到指定数据集，使用 make_classification 生成模拟数据")
    X, y = make_classification(
        n_samples=500, n_features=2, n_redundant=0,
        n_informative=2, n_clusters_per_class=1,
        random_state=42
    )
    X_vis = X

# 确保可视化用的特征恰好是2维
if X.shape[1] < 2:
    raise ValueError("特征维度不足，至少需要2个特征")
if X.shape[1] > 2:
    print(f"特征维度为 {X.shape[1]}，取前两维进行决策边界可视化")

# ============================================================
# 2. 数据可视化
# ============================================================
output_dir = os.path.dirname(os.path.abspath(__file__))

plt.figure(figsize=(7, 5))
classes = np.unique(y)
cmap = plt.get_cmap('Set1', len(classes))
for i, cls in enumerate(classes):
    mask = y == cls
    plt.scatter(X_vis[mask, 0], X_vis[mask, 1],
                color=cmap(i), edgecolors='k', alpha=0.7, label=f'Class {cls}')
plt.title('Dataset Visualization')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'dataset_visualization.png'), dpi=120)
plt.close()
print("已保存: dataset_visualization.png")

# ============================================================
# 3. 训练集 / 测试集划分
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_vis_train, X_vis_test = X_train[:, :2], X_test[:, :2]

print(f"\n训练集: {X_train.shape[0]} 条，测试集: {X_test.shape[0]} 条")

# 标准化（SVM 对尺度敏感）
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)
X_vis_train_s = X_train_s[:, :2]
X_vis_test_s  = X_test_s[:, :2]

# ============================================================
# 4. 模型定义与训练
# ============================================================
lr  = LogisticRegression(max_iter=1000, random_state=42)
lda = LinearDiscriminantAnalysis()
svm_raw = LinearSVC(max_iter=5000, random_state=42)
svm = CalibratedClassifierCV(svm_raw)   # 包装使其支持 predict_proba / ROC

lr.fit(X_train_s, y_train)
lda.fit(X_train_s, y_train)
svm.fit(X_train_s, y_train)

models = {
    'Logistic Regression (LR)': lr,
    'Linear Discriminant Analysis (LDA)': lda,
    'Support Vector Machine (SVM)': svm,
}
short_names = ['LR', 'LDA', 'SVM']

# ============================================================
# 5. 评估指标
# ============================================================
print("\n" + "=" * 60)
results = {}
for (name, model) in models.items():
    y_pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1  = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    results[name] = dict(model=model, y_pred=y_pred,
                         accuracy=acc, recall=rec, f1=f1)
    print(f"\n[{name}]")
    print(f"  准确率 Accuracy : {acc:.4f}")
    print(f"  查全率 Recall   : {rec:.4f}")
    print(f"  F1 Score        : {f1:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

# ============================================================
# 6. 决策边界可视化（使用前两个特征 + 标准化空间）
# ============================================================
def plot_decision_boundary(model, X_2d_train, X_2d_test, y_test_vals,
                            scaler_2d, ax, title):
    h = 0.05
    x_min, x_max = X_2d_test[:, 0].min() - .5, X_2d_test[:, 0].max() + .5
    y_min, y_max = X_2d_test[:, 1].min() - .5, X_2d_test[:, 1].max() + .5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                          np.arange(y_min, y_max, h))
    grid = np.c_[xx.ravel(), yy.ravel()]

    # 若原始模型训练时用了更多特征，需要补零列
    n_extra = model.n_features_in_ - 2 if hasattr(model, 'n_features_in_') else 0
    if n_extra > 0:
        grid = np.hstack([grid, np.zeros((grid.shape[0], n_extra))])

    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    n_cls = len(np.unique(y_test_vals))
    cmap_bg = plt.get_cmap('Pastel1', n_cls)
    cmap_pt = plt.get_cmap('Set1', n_cls)

    ax.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_bg)
    for i, cls in enumerate(np.unique(y_test_vals)):
        mask = y_test_vals == cls
        ax.scatter(X_2d_test[mask, 0], X_2d_test[mask, 1],
                   color=cmap_pt(i), edgecolors='k', s=30, alpha=0.8,
                   label=f'Class {cls}')
    ax.set_title(title)
    ax.set_xlabel('Feature 1 (scaled)')
    ax.set_ylabel('Feature 2 (scaled)')
    ax.legend(fontsize=8)

scaler_2d = StandardScaler()
X_vis_train_s2 = scaler_2d.fit_transform(X_vis_train)
X_vis_test_s2  = scaler_2d.transform(X_vis_test)

# 只用前两个特征重新训练简化版（仅用于绘图）
lr_2d  = LogisticRegression(max_iter=1000, random_state=42).fit(X_vis_train_s2, y_train)
lda_2d = LinearDiscriminantAnalysis().fit(X_vis_train_s2, y_train)
svm_2d = CalibratedClassifierCV(LinearSVC(max_iter=5000, random_state=42))
svm_2d.fit(X_vis_train_s2, y_train)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, mdl_2d), sname in zip(
        axes,
        [('LR', lr_2d), ('LDA', lda_2d), ('SVM', svm_2d)],
        short_names):
    plot_decision_boundary(mdl_2d, X_vis_train_s2, X_vis_test_s2,
                            y_test, scaler_2d, ax, f'{sname} Decision Boundary')

plt.suptitle('Decision Boundaries Comparison (LR vs LDA vs SVM)', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'decision_boundaries.png'), dpi=120)
plt.close()
print("\n已保存: decision_boundaries.png")

# ============================================================
# 7. 分类器性能对比柱状图
# ============================================================
metrics_keys   = ['accuracy', 'recall', 'f1']
metrics_labels = ['Accuracy', 'Recall', 'F1 Score']
model_keys = list(models.keys())

x = np.arange(len(short_names))
width = 0.25
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['steelblue', 'coral', 'mediumseagreen']

for i, (mk, ml) in enumerate(zip(metrics_keys, metrics_labels)):
    vals = [results[k][mk] for k in model_keys]
    bars = ax.bar(x + i * width, vals, width, label=ml,
                  color=colors[i], alpha=0.85, edgecolor='k')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.005,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

ax.set_xticks(x + width)
ax.set_xticklabels(short_names)
ax.set_ylim(0, 1.15)
ax.set_xlabel('Model')
ax.set_ylabel('Score')
ax.set_title('Classifier Performance Comparison')
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'performance_comparison.png'), dpi=120)
plt.close()
print("已保存: performance_comparison.png")

# ============================================================
# 8. ROC 曲线
# ============================================================
n_classes = len(np.unique(y))
fig, ax = plt.subplots(figsize=(8, 6))
plot_colors = ['royalblue', 'tomato', 'forestgreen']

for (name, model), color, sname in zip(models.items(), plot_colors, short_names):
    if n_classes == 2:
        # 二分类：直接用正类概率
        y_score = model.predict_proba(X_test_s)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f'{sname} (AUC = {roc_auc:.3f})')
    else:
        # 多分类：macro OvR
        from sklearn.preprocessing import label_binarize
        y_bin = label_binarize(y_test, classes=np.unique(y))
        y_score = model.predict_proba(X_test_s)
        aucs = []
        for ci in range(n_classes):
            fpr_i, tpr_i, _ = roc_curve(y_bin[:, ci], y_score[:, ci])
            aucs.append(auc(fpr_i, tpr_i))
        mean_auc = np.mean(aucs)
        ax.plot([], [], color=color, lw=2,
                label=f'{sname} (macro AUC = {mean_auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.05])
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves Comparison (LR vs LDA vs SVM)')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=120)
plt.close()
print("已保存: roc_curves.png")

# ============================================================
# 9. 汇总输出
# ============================================================
print("\n" + "=" * 60)
print("实验完成！生成文件：")
for f in ['dataset_visualization.png', 'decision_boundaries.png',
          'performance_comparison.png', 'roc_curves.png']:
    print(f"  experiment1/{f}")

print("\n性能汇总 (测试集):")
header = f"{'Model':<35} {'Accuracy':>10} {'Recall':>10} {'F1':>10}"
print(header)
print("-" * len(header))
for (name, res), sname in zip(results.items(), short_names):
    print(f"{sname+' ('+name+')':<35} "
          f"{res['accuracy']:>10.4f} {res['recall']:>10.4f} {res['f1']:>10.4f}")
