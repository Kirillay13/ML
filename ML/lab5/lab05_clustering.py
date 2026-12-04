# -*- coding: utf-8 -*-
"""
Лабораторная работа №5. Алгоритмы кластеризации данных.
Вариант 6: Libras Movement (UCI Machine Learning Repository).

Что делает программа:
  1. Загружает данные (360 объектов x 90 признаков + метка класса 1..15).
  2. Масштабирует признаки (StandardScaler).
  3. Запускает три алгоритма кластеризации:
        - K-Means            (разбиение по центроидам)
        - Agglomerative      (иерархическая кластеризация, снизу вверх)
        - DBSCAN             (кластеризация по плотности)
  4. Подбирает параметры каждого алгоритма экспериментами.
  5. Сравнивает алгоритмы по внутренним и внешним метрикам.
  6. Сохраняет графики (PNG) и таблицы (CSV) в папку output/.

Запуск:
    python lab05_clustering.py [путь_к_movement_libras.data]
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # рисуем в файлы, окно не нужно
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
N_CLASSES = 15  # по описанию набора данных: 15 типов движений рук

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "movement_libras.data")
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

CLASS_NAMES = {
    1: "curved swing", 2: "horizontal swing", 3: "vertical swing",
    4: "anti-clockwise arc", 5: "clockwise arc", 6: "circle",
    7: "horizontal straight-line", 8: "vertical straight-line",
    9: "horizontal zigzag", 10: "vertical zigzag", 11: "horizontal wavy",
    12: "vertical wavy", 13: "face-up curve", 14: "face-down curve", 15: "tremble",
}

_log_file = open(os.path.join(OUT, "log.txt"), "w", encoding="utf-8")


def log(*args):
    """print + запись в log.txt (чтобы ход эксперимента попал в отчёт)."""
    text = " ".join(str(a) for a in args)
    print(text)
    _log_file.write(text + "\n")
    _log_file.flush()


def savefig(name):
    path = os.path.join(OUT, name)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    log(f"   [график сохранён: output/{name}]")


# ---------------------------------------------------------------------------
# Метрики качества
# ---------------------------------------------------------------------------
def cluster_accuracy(y_true, labels):
    """Доля объектов, попавших в «свой» кластер при оптимальном сопоставлении
    кластеров и классов (венгерский алгоритм). Шум DBSCAN считается отдельным кластером."""
    table = pd.crosstab(y_true, labels).values  # строки - классы, столбцы - кластеры
    rows, cols = linear_sum_assignment(-table)  # максимизируем число совпадений
    return table[rows, cols].sum() / len(y_true)


def evaluate(X, y, labels):
    """Возвращает словарь метрик для одного результата кластеризации."""
    labels = np.asarray(labels)
    noise = labels == -1
    n_clusters = len(set(labels[~noise]))
    res = {"n_clusters": n_clusters, "noise_share": noise.mean()}

    # Внутренние метрики (метки классов не нужны). Считаем без шума.
    Xc, lc = X[~noise], labels[~noise]
    if 2 <= n_clusters < len(Xc):
        res["silhouette"] = silhouette_score(Xc, lc)
        res["davies_bouldin"] = davies_bouldin_score(Xc, lc)
        res["calinski_harabasz"] = calinski_harabasz_score(Xc, lc)
    else:
        res["silhouette"] = res["davies_bouldin"] = res["calinski_harabasz"] = np.nan

    # Внешние метрики (сравнение с известными классами). Шум = отдельный «кластер».
    res["ARI"] = adjusted_rand_score(y, labels)
    res["NMI"] = normalized_mutual_info_score(y, labels)
    h, c, v = homogeneity_completeness_v_measure(y, labels)
    res["homogeneity"], res["completeness"], res["V_measure"] = h, c, v
    res["accuracy"] = cluster_accuracy(y, labels)
    return res


# ---------------------------------------------------------------------------
# 0. Загрузка данных
# ---------------------------------------------------------------------------
log("=" * 70)
log("0. ЗАГРУЗКА ДАННЫХ")
log("=" * 70)
data = pd.read_csv(DATA_PATH, header=None)
X_raw = data.iloc[:, :90].values   # признаки: x1,y1,x2,y2,...,x45,y45
y = data.iloc[:, 90].values        # метки классов - ТОЛЬКО для оценки качества
log(f"Размер таблицы: {data.shape}  (объектов: {X_raw.shape[0]}, признаков: {X_raw.shape[1]})")
log(f"Классов: {len(np.unique(y))}, объектов в каждом: {np.bincount(y)[1:].tolist()[:3]}...")
log(f"Пропусков: {int(data.isna().sum().sum())}")
log(f"Диапазон признаков до масштабирования: [{X_raw.min():.3f}; {X_raw.max():.3f}]")

# График: примеры траекторий каждого класса
fig, axes = plt.subplots(3, 5, figsize=(14, 8))
for cls, ax in zip(range(1, N_CLASSES + 1), axes.ravel()):
    for row in X_raw[y == cls][:4]:
        xs, ys = row[0::2], row[1::2]
        ax.plot(xs, ys, alpha=0.7, lw=1.2)
        ax.scatter(xs[0], ys[0], s=14, c="k", zorder=3)  # точка старта
    ax.set_title(f"{cls}: {CLASS_NAMES[cls]}", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
plt.suptitle("Примеры траекторий руки по классам (чёрная точка — начало движения)")
savefig("fig01_class_examples.png")

# ---------------------------------------------------------------------------
# 1. Масштабирование признаков
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("1. МАСШТАБИРОВАНИЕ ПРИЗНАКОВ (StandardScaler: z = (x - mean) / std)")
log("=" * 70)
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)
log(f"После масштабирования: среднее по признакам = {X.mean():.2e}, std = {X.std():.2f}")
log("Метки классов в обучении не участвуют: алгоритмы видят только матрицу X.")

# ---------------------------------------------------------------------------
# 2. K-Means
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("2. АЛГОРИТМ 1: K-MEANS")
log("=" * 70)

# 2.1 Перебор числа кластеров k
rows = []
for k in range(2, 31):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    m = evaluate(X, y, km.labels_)
    m.update(k=k, inertia=km.inertia_)
    rows.append(m)
km_sweep = pd.DataFrame(rows).set_index("k")
km_sweep.to_csv(os.path.join(OUT, "kmeans_k_sweep.csv"), float_format="%.4f")

best_k_sil = int(km_sweep["silhouette"].idxmax())
log(f"2.1 Перебор k = 2..30. Лучший k по силуэту: {best_k_sil} "
    f"(silhouette = {km_sweep.loc[best_k_sil, 'silhouette']:.3f})")
log(f"    При k = {N_CLASSES}: silhouette = {km_sweep.loc[N_CLASSES, 'silhouette']:.3f}, "
    f"ARI = {km_sweep.loc[N_CLASSES, 'ARI']:.3f}, NMI = {km_sweep.loc[N_CLASSES, 'NMI']:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(km_sweep.index, km_sweep["inertia"], "o-")
axes[0].set_title("Метод «локтя»: инерция (WCSS)")
axes[0].set_xlabel("k"); axes[0].set_ylabel("inertia")
axes[1].plot(km_sweep.index, km_sweep["silhouette"], "o-", c="tab:green")
axes[1].set_title("Коэффициент силуэта"); axes[1].set_xlabel("k")
axes[2].plot(km_sweep.index, km_sweep["ARI"], "o-", label="ARI")
axes[2].plot(km_sweep.index, km_sweep["NMI"], "s-", label="NMI")
axes[2].set_title("Согласие с истинными классами"); axes[2].set_xlabel("k"); axes[2].legend()
for ax in axes:
    ax.axvline(N_CLASSES, color="gray", ls="--", lw=1)
    ax.grid(alpha=0.3)
savefig("fig02_kmeans_k_selection.png")

# 2.2 Влияние инициализации (20 запусков с разным random_state, n_init=1)
log("\n2.2 Влияние инициализации центроидов (k = 15, 20 запусков, n_init = 1):")
init_rows = []
for init in ("k-means++", "random"):
    aris = [
        adjusted_rand_score(
            y, KMeans(N_CLASSES, init=init, n_init=1, random_state=s).fit_predict(X)
        )
        for s in range(20)
    ]
    init_rows.append({"init": init, "ARI_mean": np.mean(aris), "ARI_std": np.std(aris),
                      "ARI_min": np.min(aris), "ARI_max": np.max(aris)})
    log(f"    init = {init:9s}: ARI = {np.mean(aris):.3f} ± {np.std(aris):.3f} "
        f"(min {np.min(aris):.3f}, max {np.max(aris):.3f})")
pd.DataFrame(init_rows).to_csv(os.path.join(OUT, "kmeans_init_compare.csv"), index=False, float_format="%.4f")

# Итоговая модель K-Means
kmeans = KMeans(n_clusters=N_CLASSES, init="k-means++", n_init=20, random_state=SEED).fit(X)
labels_km = kmeans.labels_
log(f"\n    Итоговая модель: KMeans(n_clusters={N_CLASSES}, init='k-means++', n_init=20)")

# ---------------------------------------------------------------------------
# 3. Иерархическая (агломеративная) кластеризация
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("3. АЛГОРИТМ 2: AGGLOMERATIVE CLUSTERING (иерархическая)")
log("=" * 70)

# 3.1 Сравнение способов объединения кластеров (linkage)
rows = []
for link in ("ward", "complete", "average", "single"):
    lab = AgglomerativeClustering(n_clusters=N_CLASSES, linkage=link).fit_predict(X)
    m = evaluate(X, y, lab)
    m["linkage"] = link
    rows.append(m)
agg_link = pd.DataFrame(rows).set_index("linkage")
agg_link.to_csv(os.path.join(OUT, "agglo_linkage_compare.csv"), float_format="%.4f")
log("3.1 Сравнение linkage (n_clusters = 15):")
log(agg_link[["silhouette", "ARI", "NMI", "accuracy"]].round(3).to_string())
best_link = agg_link["ARI"].idxmax()
log(f"    Лучший linkage по ARI: {best_link}")

fig, ax = plt.subplots(figsize=(7, 4))
idx = np.arange(len(agg_link)); w = 0.2
for i, metric in enumerate(["silhouette", "ARI", "NMI", "accuracy"]):
    ax.bar(idx + (i - 1.5) * w, agg_link[metric].clip(lower=0), w, label=metric)
ax.set_xticks(idx); ax.set_xticklabels(agg_link.index)
ax.set_title("Agglomerative: влияние способа объединения кластеров")
ax.legend(); ax.grid(alpha=0.3, axis="y")
savefig("fig03_agglo_linkage.png")

# 3.2 Перебор числа кластеров для Ward
rows = []
for k in range(2, 31):
    lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    m = evaluate(X, y, lab); m["k"] = k
    rows.append(m)
ward_sweep = pd.DataFrame(rows).set_index("k")
ward_sweep.to_csv(os.path.join(OUT, "agglo_ward_k_sweep.csv"), float_format="%.4f")
log(f"\n3.2 Ward, перебор k = 2..30. Лучший k по силуэту: {int(ward_sweep['silhouette'].idxmax())}; "
    f"при k = 15: ARI = {ward_sweep.loc[15, 'ARI']:.3f}, NMI = {ward_sweep.loc[15, 'NMI']:.3f}")

# 3.3 Дендрограмма
Z = linkage(X, method="ward")
cut = (Z[-N_CLASSES, 2] + Z[-(N_CLASSES - 1), 2]) / 2  # высота среза для 15 кластеров
fig, ax = plt.subplots(figsize=(12, 5))
dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=8,
           show_contracted=True, ax=ax, color_threshold=cut)
ax.axhline(cut, color="r", ls="--", label="срез на 15 кластеров")
ax.set_title("Дендрограмма (Ward), показаны последние 30 объединений")
ax.set_xlabel("в скобках — число объектов в ветви"); ax.set_ylabel("расстояние объединения")
ax.legend()
savefig("fig04_dendrogram.png")

agglo = AgglomerativeClustering(n_clusters=N_CLASSES, linkage="ward").fit(X)
labels_ag = agglo.labels_
log(f"\n    Итоговая модель: AgglomerativeClustering(n_clusters={N_CLASSES}, linkage='ward')")

# ---------------------------------------------------------------------------
# 4. DBSCAN
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("4. АЛГОРИТМ 3: DBSCAN (по плотности)")
log("=" * 70)

# 4.1 График k-расстояний - помогает выбрать eps
fig, ax = plt.subplots(figsize=(7, 4))
for ms in (3, 5, 10):
    d, _ = NearestNeighbors(n_neighbors=ms).fit(X).kneighbors(X)
    ax.plot(np.sort(d[:, -1]), label=f"расстояние до {ms}-го соседа")
ax.set_xlabel("объекты, отсортированные по расстоянию"); ax.set_ylabel("расстояние")
ax.set_title("График k-расстояний для выбора eps")
ax.legend(); ax.grid(alpha=0.3)
savefig("fig05_dbscan_kdist.png")

# 4.2 Сетка параметров
eps_values = np.round(np.arange(3.0, 8.01, 0.5), 2)
ms_values = [3, 4, 5, 7, 10]
rows = []
for eps in eps_values:
    for ms in ms_values:
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
        m = evaluate(X, y, lab); m.update(eps=eps, min_samples=ms)
        rows.append(m)
db_grid = pd.DataFrame(rows)
db_grid.to_csv(os.path.join(OUT, "dbscan_grid.csv"), index=False, float_format="%.4f")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, col, title in zip(axes, ["ARI", "n_clusters", "noise_share"],
                          ["ARI", "Число найденных кластеров", "Доля шума"]):
    piv = db_grid.pivot(index="min_samples", columns="eps", values=col)
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns, fontsize=8)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
    ax.set_xlabel("eps"); ax.set_ylabel("min_samples"); ax.set_title(title)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}" if col != "n_clusters" else f"{int(v)}",
                    ha="center", va="center", color="w", fontsize=7)
    plt.colorbar(im, ax=ax)
savefig("fig06_dbscan_grid.png")

best_db = db_grid.sort_values("ARI", ascending=False).iloc[0]
log("4.2 Лучшие 5 сочетаний параметров DBSCAN по ARI:")
log(db_grid.sort_values("ARI", ascending=False)
    .head(5)[["eps", "min_samples", "n_clusters", "noise_share", "ARI", "NMI"]].round(3).to_string(index=False))
db_eps, db_ms = float(best_db["eps"]), int(best_db["min_samples"])
labels_db = DBSCAN(eps=db_eps, min_samples=db_ms).fit_predict(X)
log(f"\n    Итоговая модель: DBSCAN(eps={db_eps}, min_samples={db_ms})")

# ---------------------------------------------------------------------------
# 5. Влияние масштабирования
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("5. ВЛИЯНИЕ МАСШТАБИРОВАНИЯ (k = 15)")
log("=" * 70)
rows = []
for sc_name, sc in [("без масштабирования", None), ("MinMaxScaler", MinMaxScaler()),
                    ("StandardScaler", StandardScaler())]:
    Xs = X_raw if sc is None else sc.fit_transform(X_raw)
    for alg_name, model in [
        ("K-Means", KMeans(N_CLASSES, n_init=20, random_state=SEED)),
        ("Agglomerative (ward)", AgglomerativeClustering(N_CLASSES, linkage="ward")),
    ]:
        lab = model.fit_predict(Xs)
        rows.append({"scaler": sc_name, "algorithm": alg_name,
                     "ARI": adjusted_rand_score(y, lab),
                     "NMI": normalized_mutual_info_score(y, lab),
                     "accuracy": cluster_accuracy(y, lab)})
scal_df = pd.DataFrame(rows)
scal_df.to_csv(os.path.join(OUT, "scaling_compare.csv"), index=False, float_format="%.4f")
log(scal_df.round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 6. Итоговое сравнение
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("6. ИТОГОВОЕ СРАВНЕНИЕ АЛГОРИТМОВ")
log("=" * 70)
results = {
    f"K-Means (k={N_CLASSES})": labels_km,
    f"Agglomerative (ward, k={N_CLASSES})": labels_ag,
    f"DBSCAN (eps={db_eps}, ms={db_ms})": labels_db,
}
final = pd.DataFrame({name: evaluate(X, y, lab) for name, lab in results.items()}).T
final.to_csv(os.path.join(OUT, "final_comparison.csv"), float_format="%.4f")
log(final[["n_clusters", "noise_share", "silhouette", "davies_bouldin", "calinski_harabasz",
           "ARI", "NMI", "V_measure", "accuracy"]].round(3).to_string())

best_name = final["ARI"].astype(float).idxmax()
best_labels = results[best_name]
log(f"\nЛучший алгоритм по ARI: {best_name}")

# Столбчатая диаграмма метрик
fig, ax = plt.subplots(figsize=(9, 4.5))
metrics = ["silhouette", "ARI", "NMI", "accuracy"]
idx = np.arange(len(final)); w = 0.2
for i, metric in enumerate(metrics):
    ax.bar(idx + (i - 1.5) * w, final[metric].astype(float).clip(lower=0), w, label=metric)
ax.set_xticks(idx); ax.set_xticklabels(final.index, fontsize=8)
ax.set_title("Сравнение алгоритмов кластеризации"); ax.legend(); ax.grid(alpha=0.3, axis="y")
savefig("fig07_final_comparison.png")

# PCA-проекция: истинные классы и результаты алгоритмов
pca = PCA(n_components=2, random_state=SEED)
P = pca.fit_transform(X)
log(f"\nPCA: две главные компоненты объясняют {pca.explained_variance_ratio_.sum() * 100:.1f}% дисперсии "
    f"({pca.explained_variance_ratio_[0] * 100:.1f}% + {pca.explained_variance_ratio_[1] * 100:.1f}%)")

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
panels = [("Истинные классы", y)] + list(results.items())
for ax, (title, lab) in zip(axes.ravel(), panels):
    lab = np.asarray(lab)
    noise = lab == -1
    ax.scatter(P[~noise, 0], P[~noise, 1], c=lab[~noise], cmap="tab20", s=22)
    if noise.any():
        ax.scatter(P[noise, 0], P[noise, 1], c="lightgray", s=14, label="шум (-1)")
        ax.legend(loc="upper right")
    ax.set_title(title, fontsize=10); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
savefig("fig08_pca_clusters.png")

# Матрица сопряжённости для лучшего алгоритма
ct = pd.crosstab(pd.Series(y, name="класс"), pd.Series(best_labels, name="кластер"))
fig, ax = plt.subplots(figsize=(9, 6))
im = ax.imshow(ct.values, cmap="Blues", aspect="auto")
ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns)
ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels([f"{c}: {CLASS_NAMES[c]}" for c in ct.index], fontsize=8)
ax.set_xlabel("номер кластера"); ax.set_title(f"Матрица сопряжённости: {best_name}")
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        if ct.values[i, j]:
            ax.text(j, i, ct.values[i, j], ha="center", va="center",
                    color="w" if ct.values[i, j] > 12 else "k", fontsize=8)
plt.colorbar(im, ax=ax)
savefig("fig09_confusion_best.png")

# Средние траектории кластеров лучшего алгоритма (в исходных, немасштабированных координатах)
uniq = [c for c in np.unique(best_labels) if c != -1]
cols = 5; rws = int(np.ceil(len(uniq) / cols))
fig, axes = plt.subplots(rws, cols, figsize=(14, 2.9 * rws), squeeze=False)
for ax in axes.ravel():
    ax.axis("off")
for ax, c in zip(axes.ravel(), uniq):
    ax.axis("on")
    members = X_raw[best_labels == c]
    mean_curve = members.mean(axis=0)
    ax.plot(mean_curve[0::2], mean_curve[1::2], "r-", lw=2)
    ax.scatter(mean_curve[0], mean_curve[1], c="k", s=16, zorder=3)
    dominant = pd.Series(y[best_labels == c]).value_counts()
    ax.set_title(f"кластер {c} (n={len(members)})\nчаще всего класс {dominant.index[0]} "
                 f"({dominant.iloc[0] / len(members) * 100:.0f}%)", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
plt.suptitle(f"Усреднённая траектория каждого кластера — {best_name}")
savefig("fig10_cluster_mean_trajectories.png")

# ---------------------------------------------------------------------------
# 7. Сохранение результата (выход программы)
# ---------------------------------------------------------------------------
out_df = pd.DataFrame({
    "object_id": np.arange(len(y)),
    "true_class": y,
    "kmeans_cluster": labels_km,
    "agglomerative_cluster": labels_ag,
    "dbscan_cluster": labels_db,
})
out_df.to_csv(os.path.join(OUT, "cluster_labels.csv"), index=False)
log("\nГотово. Таблица с метками кластеров: output/cluster_labels.csv")
log("Первые 8 строк результата:")
log(out_df.head(8).to_string(index=False))
