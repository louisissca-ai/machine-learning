import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                              confusion_matrix, roc_curve, auc,
                              classification_report)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
import os
import csv

output_dir = os.path.dirname(os.path.abspath(__file__))

# ── 1. 数据生成（有重叠，非完美分离）────────────────────────────────────────
X, y = make_blobs(
    n_samples=300, n_features=2, centers=2,
    cluster_std=2.8, random_state=42
)
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")

# ── 2. 5折交叉验证 ───────────────────────────────────────────────────────────
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 存储每折结果
fold_results = []   # list of dict per fold
all_coefs = {m: [] for m in ['LR', 'LDA', 'SVM']}

for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    lr  = LogisticRegression(max_iter=1000, random_state=42)
    lda = LinearDiscriminantAnalysis()
    svm_raw = LinearSVC(max_iter=5000, random_state=42)
    svm = CalibratedClassifierCV(svm_raw)

    lr.fit(X_tr, y_train)
    lda.fit(X_tr, y_train)
    svm.fit(X_tr, y_train)

    models = {'LR': lr, 'LDA': lda, 'SVM': svm}

    # 系数提取（w1, w2, w0）
    for name, mdl in [('LR', lr), ('LDA', lda)]:
        coef = mdl.coef_[0]
        intercept = mdl.intercept_[0]
        all_coefs[name].append([coef[0], coef[1], intercept])
    # SVM 内部 base estimator
    base_svm = svm.calibrated_classifiers_[0].estimator
    all_coefs['SVM'].append([base_svm.coef_[0][0], base_svm.coef_[0][1], base_svm.intercept_[0]])

    fold_data = {
        'fold': fold_idx,
        'X_train': X_tr, 'X_test': X_te,
        'y_train': y_train, 'y_test': y_test,
        'scaler': scaler,
        'models': models,
        'X_orig_train': X_train, 'X_orig_test': X_test,
    }

    # 性能指标
    for mname, mdl in models.items():
        y_pred = mdl.predict(X_te)
        fold_data[f'{mname}_pred'] = y_pred
        fold_data[f'{mname}_acc']  = accuracy_score(y_test, y_pred)
        fold_data[f'{mname}_rec']  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        fold_data[f'{mname}_f1']   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        fold_data[f'{mname}_cm']   = confusion_matrix(y_test, y_pred)
        fold_data[f'{mname}_proba'] = mdl.predict_proba(X_te)[:, 1]

    fold_results.append(fold_data)

# ── 3. 绘图函数 ──────────────────────────────────────────────────────────────
def plot_scatter(ax, X, y, title):
    colors = {0: 'red', 1: 'green'}
    markers = {0: 'o', 1: '^'}
    for cls in np.unique(y):
        mask = y == cls
        ax.scatter(X[mask, 0], X[mask, 1],
                   c=colors[cls], marker=markers[cls],
                   s=20, alpha=0.7, edgecolors='none', label=f'Class {cls}')
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, markerscale=0.8)
    ax.tick_params(labelsize=7)


def plot_decision_boundary_with_lines(ax, models_dict, X_tr, X_te, y_te, title):
    """在散点图上叠加三条决策边界线"""
    colors_pt = {0: 'red', 1: 'green'}
    markers_pt = {0: 'o', 1: '^'}
    for cls in np.unique(y_te):
        mask = y_te == cls
        ax.scatter(X_te[mask, 0], X_te[mask, 1],
                   c=colors_pt[cls], marker=markers_pt[cls],
                   s=20, alpha=0.7, edgecolors='none')

    x_min, x_max = X_te[:, 0].min() - .5, X_te[:, 0].max() + .5
    line_colors = {'LR': 'blue', 'LDA': 'orange', 'SVM': 'green'}
    line_styles = {'LR': '-', 'LDA': '--', 'SVM': ':'}

    for mname, mdl in models_dict.items():
        if isinstance(mdl, CalibratedClassifierCV):
            base = mdl.calibrated_classifiers_[0].estimator
            coef = base.coef_[0]
            intercept = base.intercept_[0]
        else:
            coef = mdl.coef_[0]
            intercept = mdl.intercept_[0]
        if abs(coef[1]) > 1e-10:
            xs = np.array([x_min, x_max])
            ys = -(coef[0] * xs + intercept) / coef[1]
            ax.plot(xs, ys, color=line_colors[mname],
                    linestyle=line_styles[mname], lw=1.5, label=mname)

    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)


def plot_confusion_matrix(ax, cm, title):
    im = ax.imshow(cm, interpolation='nearest', cmap='viridis')
    plt.colorbar(im, ax=ax)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('Predicted', fontsize=8)
    ax.set_ylabel('True', fontsize=8)
    tick_marks = np.arange(2)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.tick_params(labelsize=7)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] < cm.max() / 2 else 'black', fontsize=9)


def plot_roc(ax, fold_data, title):
    colors = {'LR': 'blue', 'LDA': 'orange', 'SVM': 'green'}
    for mname in ['LR', 'LDA', 'SVM']:
        fpr, tpr, _ = roc_curve(fold_data['y_test'], fold_data[f'{mname}_proba'])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[mname], lw=1.5,
                label=f'{mname} (AUC={roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_xlabel('FPR', fontsize=8); ax.set_ylabel('TPR', fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)


# ── 4. 每折生成一张 3×2 图 ───────────────────────────────────────────────────
for fd in fold_results:
    fold_idx = fd['fold']
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))
    fig.suptitle(f'第 {fold_idx} 折实验结果', fontsize=13, y=0.98)

    # Row 0: 散点图 + LR混淆矩阵
    plot_scatter(axes[0, 0], fd['X_test'], fd['y_test'], '测试集散点图')
    plot_confusion_matrix(axes[0, 1], fd['LR_cm'], '逻辑回归混淆矩阵')

    # Row 1: 决策边界 + LDA混淆矩阵
    plot_decision_boundary_with_lines(
        axes[1, 0], fd['models'],
        fd['X_train'], fd['X_test'], fd['y_test'], '决策边界')
    plot_confusion_matrix(axes[1, 1], fd['LDA_cm'], '线性判别分析混淆矩阵')

    # Row 2: ROC曲线 + SVM混淆矩阵
    plot_roc(axes[2, 0], fd, 'ROC 曲线')
    plot_confusion_matrix(axes[2, 1], fd['SVM_cm'], '支持向量机混淆矩阵')

    plt.tight_layout()
    path = os.path.join(output_dir, f'fold{fold_idx}_results.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

# ── 5. 打印参数表（Table A.x 参数表）────────────────────────────────────────
print("\n" + "=" * 65)
for fold_idx, fd in enumerate(fold_results, 1):
    print(f"\nTable A.{2*fold_idx-1}  第{fold_idx}折实验系数表")
    print(f"{'模型':<12} {'w1':>14} {'w2':>14} {'w0':>14}")
    print("-" * 56)
    for mname in ['LR', 'LDA', 'SVM']:
        coefs = all_coefs[mname][fold_idx - 1]
        mfull = {'LR': '逻辑回归', 'LDA': '线性判别分析', 'SVM': '支持向量机'}[mname]
        print(f"{mfull:<12} {coefs[0]:>14.8f} {coefs[1]:>14.8f} {coefs[2]:>14.8f}")

# ── 6. 打印性能表（Table A.x 性能对比表）────────────────────────────────────
    print(f"\nTable A.{2*fold_idx}  第{fold_idx}折性能对比表")
    header = f"{'':8} {'类别':>4} {'准确率':>8} {'召回率':>8} {'F1-score':>10} {'总计':>6}"
    print(header)
    print("-" * 50)
    for mname in ['LR', 'LDA', 'SVM']:
        mfull = {'LR': '逻辑回归', 'LDA': '线性判别分析', 'SVM': '支持向量机'}[mname]
        y_pred = fd[f'{mname}_pred']
        y_test = fd['y_test']
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        print(f"{mfull}")
        for cls in ['0', '1']:
            r = report[cls]
            n = int(r['support'])
            print(f"{'':8} {cls:>4} {r['precision']:>8.3f} {r['recall']:>8.3f} {r['f1-score']:>10.3f} {n:>6}")
        wa = report['weighted avg']
        n_total = int(report['macro avg']['support'])
        print(f"{'':8} {'三折末':>4} {wa['precision']:>8.3f} {wa['recall']:>8.3f} {wa['f1-score']:>10.3f} {n_total:>6}")
        print()

    # Save coefs CSV
    coef_path = os.path.join(output_dir, f'coefs_fold{fold_idx}.csv')
    with open(coef_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['模型', 'w1', 'w2', 'w0'])
        for mname in ['LR', 'LDA', 'SVM']:
            mfull = {'LR': '逻辑回归', 'LDA': '线性判别分析', 'SVM': '支持向量机'}[mname]
            coefs = all_coefs[mname][fold_idx - 1]
            w.writerow([mfull, coefs[0], coefs[1], coefs[2]])

    # Save performance CSV
    perf_path = os.path.join(output_dir, f'performance_fold{fold_idx}.csv')
    with open(perf_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['模型', '类别', 'precision', 'recall', 'f1-score', 'support'])
        for mname in ['LR', 'LDA', 'SVM']:
            mfull = {'LR': '逻辑回归', 'LDA': '线性判别分析', 'SVM': '支持向量机'}[mname]
            y_pred = fd[f'{mname}_pred']
            y_test = fd['y_test']
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            for cls in ['0', '1']:
                r = report[cls]
                w.writerow([mfull, cls, r['precision'], r['recall'], r['f1-score'], int(r['support'])])
            wa = report['weighted avg']
            w.writerow([mfull, 'weighted avg', wa['precision'], wa['recall'], wa['f1-score'], int(report['macro avg']['support'])])

print("\n实验完成！")
