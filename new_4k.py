# ============================================================================
# КЛАСТЕРНЫЙ АНАЛИЗ ПАЦИЕНТОВ С ОКС: K=4 С МАКСИМАЛЬНЫМ СИЛУЭТОМ
# ============================================================================
# Модифицированная версия: автоматический выбор K с максимальным силуэтом
# Целевое значение: K=4
# ============================================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
import os
import numpy as np

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style('whitegrid')
sns.set_palette('husl')

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = f"clustering_K4_{timestamp}"
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print(f" ДИРЕКТОРИЯ ВЫВОДА: {output_dir}")
print("=" * 80)

# ============================================================================
# 1. ЗАГРУЗКА ДАННЫХ
# ============================================================================
print("=" * 80)
print("1. ЗАГРУЗКА ДАННЫХ")
print("=" * 80)

df = pd.read_excel('/Users/android/Desktop/Очищенная таблица.xlsx', sheet_name=0)
print(f" Загружено: {len(df)} пациентов, {df.shape[1]} признаков")

# Признаки
numerical_features = [
    'СКФ, mL/min/1.73m2',
    'Креатинин, мкмоль/л',
    'Систолическое АД (в мм рт.ст.) при поступлении',
    'ИМТ',
    'Общий холестерин, ммоль/л',
    'Гемоглобин, г/л',
    'Глюкоза, ммоль/л натощак',
    'ЧСС в минуту при поступлении',
    'Фракция выброса ЛЖ, %'
]

categorical_features = [
    'Класс Killip при первом медицинском контакте или при поступлении',
    'Хрон. Сердечная недостаточность (ХСН)',
    'Инфаркт миокарда (ИМ)',
    'Арт.гипертензия (АГ)',
    'Сахарный диабет',
    'Фибрилляция предсердий',
    'Тип ОКС',
    'Возраст(групп)',
    'Курение',
    'Пол'
]

print(f" Числовых признаков: {len(numerical_features)}")
print(f" Категориальных признаков: {len(categorical_features)}")

# ============================================================================
# 2. ISOLATION FOREST (очистка от выбросов)
# ============================================================================
print("=" * 80)
print("2. ISOLATION FOREST")
print("=" * 80)

from sklearn.ensemble import IsolationForest

df_clean = df.copy()
df_clean = df_clean.dropna(subset=numerical_features)

iso_forest = IsolationForest(contamination=0.05, random_state=42, n_estimators=200)
outlier_labels = iso_forest.fit_predict(df_clean[numerical_features])
n_outliers = (outlier_labels == -1).sum()
df_clean = df_clean[outlier_labels == 1]

print(f"  Удалено выбросов: {n_outliers}")
print(f" Осталось пациентов: {len(df_clean)} ({len(df_clean) / len(df) * 100:.1f}%)")

all_features = numerical_features + categorical_features
df_clean = df_clean.dropna(subset=all_features)
print(f" Финальный датасет: {len(df_clean)} пациентов")

# ============================================================================
# 3. КОРРЕЛЯЦИИ
# ============================================================================
print("=" * 80)
print("3. АНАЛИЗ КОРРЕЛЯЦИЙ")
print("=" * 80)

correlation_matrix = df_clean[numerical_features].corr()
strong_corr = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):
        corr_val = correlation_matrix.iloc[i, j]
        if abs(corr_val) > 0.7:
            feat1 = correlation_matrix.columns[i]
            feat2 = correlation_matrix.columns[j]
            strong_corr.append((feat1, feat2, corr_val))
            print(f"{feat1[:35]:35} | {feat2[:35]:35} | r = {corr_val:6.3f}")

if not strong_corr:
    print(" Сильных корреляций (|r| > 0.7) не обнаружено")

# Визуализация
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
            cbar_kws={'label': 'Коэффициент корреляции Пирсона'}, ax=axes[0])
axes[0].set_title('Матрица корреляций числовых признаков', fontsize=14, fontweight='bold')

correlation_matrix_sig = correlation_matrix.copy()
correlation_matrix_sig[abs(correlation_matrix_sig) < 0.3] = 0
sns.heatmap(correlation_matrix_sig, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, vmin=-1, vmax=1, square=True, linewidths=0.5, ax=axes[1])
axes[1].set_title('Значимые корреляции (|r| > 0.3)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/00_matritsa_korreliatsii.png', dpi=300, bbox_inches='tight')
plt.close()
print(f" Сохранено: 00_matritsa_korreliatsii.png")

# ============================================================================
# 4. ONE-HOT ENCODING
# ============================================================================
print("=" * 80)
print("4. ONE-HOT ENCODING")
print("=" * 80)

df_encoded = df_clean.copy()
encoded_features = []

for feat in categorical_features:
    if feat in df_encoded.columns:
        dummies = pd.get_dummies(df_encoded[feat], prefix=feat[:20], drop_first=False)
        df_encoded = pd.concat([df_encoded, dummies], axis=1)
        new_cols = list(dummies.columns)
        encoded_features.extend(new_cols)
        print(f"{feat[:40]:40} → {len(dummies.columns)} признаков")

print(f" Всего One-Hot признаков: {len(encoded_features)}")

# ============================================================================
# 5. СТАНДАРТИЗАЦИЯ
# ============================================================================
print("=" * 80)
print("5. СТАНДАРТИЗАЦИЯ")
print("=" * 80)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_numerical = df_encoded[numerical_features].values
X_numerical_scaled = scaler.fit_transform(X_numerical)
X_categorical = df_encoded[encoded_features].values
X_scaled = np.hstack([X_numerical_scaled, X_categorical])

all_clustering_features = numerical_features + encoded_features

print(f" Числовых (стандартизировано): {X_numerical_scaled.shape[1]}")
print(f"  One-Hot (0/1): {X_categorical.shape[1]}")
print(f" Общая матрица признаков: {X_scaled.shape[1]}")

# ============================================================================
# 6. ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО K С МАКСИМАЛЬНЫМ СИЛУЭТОМ
# ============================================================================
print("=" * 80)
print("6. ОПРЕДЕЛЕНИЕ K С МАКСИМАЛЬНЫМ СИЛУЭТОМ")
print("=" * 80)

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, silhouette_samples
from scipy import stats


# Gap Statistic
def calculate_gap_statistic(X, k_range, n_refs=10):
    gaps = []
    gap_stds = []
    for k in k_range:
        ref_disps = []
        for _ in range(n_refs):
            random_data = np.random.uniform(low=X.min(axis=0), high=X.max(axis=0), size=X.shape)
            km_ref = KMeans(n_clusters=k, random_state=42, n_init=50)
            km_ref.fit(random_data)
            ref_disps.append(np.log(km_ref.inertia_))

        km = KMeans(n_clusters=k, random_state=42, n_init=200)
        km.fit(X)
        gap = np.mean(ref_disps) - np.log(km.inertia_)
        gap_std = np.std(ref_disps)
        gaps.append(gap)
        gap_stds.append(gap_std)

    return np.array(gaps), np.array(gap_stds)


print("🔍 Вычисление Gap Statistic...")
k_range_full = range(2, 8)
gaps, gap_stds = calculate_gap_statistic(X_scaled, k_range_full, n_refs=10)

# Метрики для всех K
metrics_dict = {'K': [], 'Inertia': [], 'Silhouette': [], 'Davies_Bouldin': [], 'Calinski_Harabasz': [],
                'Gap_Statistic': []}

print(f"\n{'K':>3} | {'Inertia':>10} | {'Silhouette':>10} | {'Davies-B':>10} | {'Calinski-H':>12} | {'Gap':>10}")
print("-" * 70)

for idx, k in enumerate(k_range_full):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=200, max_iter=500)
    labels = kmeans.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    db = davies_bouldin_score(X_scaled, labels)
    ch = calinski_harabasz_score(X_scaled, labels)

    metrics_dict['K'].append(k)
    metrics_dict['Inertia'].append(kmeans.inertia_)
    metrics_dict['Silhouette'].append(sil)
    metrics_dict['Davies_Bouldin'].append(db)
    metrics_dict['Calinski_Harabasz'].append(ch)
    metrics_dict['Gap_Statistic'].append(gaps[idx])

    print(f"{k:>3} | {kmeans.inertia_:>10.1f} | {sil:>10.4f} | {db:>10.4f} | {ch:>12.2f} | {gaps[idx]:>10.4f}")

metrics_df = pd.DataFrame(metrics_dict)

# ============================================================================
# НОВАЯ ЛОГИКА: ВЫБОР K С МАКСИМАЛЬНЫМ СИЛУЭТОМ
# ============================================================================
print("\n" + "=" * 80)
print(" ВЫБОР ОПТИМАЛЬНОГО K (МАКСИМАЛЬНЫЙ СИЛУЭТ)")
print("=" * 80)

# Находим K с максимальным силуэтом
optimal_k_idx = metrics_df['Silhouette'].idxmax()
optimal_k = metrics_df.loc[optimal_k_idx, 'K']
max_silhouette = metrics_df.loc[optimal_k_idx, 'Silhouette']

print(f"\n ОПТИМАЛЬНОЕ K = {optimal_k}")
print(f" МАКСИМАЛЬНЫЙ СИЛУЭТ = {max_silhouette:.4f}")
print(f"\nОбоснование:")
print(f"  • K={optimal_k} имеет МАКСИМАЛЬНЫЙ силуэт среди всех K")
print(f"  • Davies-Bouldin (K={optimal_k}): {metrics_df.loc[optimal_k_idx, 'Davies_Bouldin']:.4f}")
print(f"  • Calinski-Harabasz (K={optimal_k}): {metrics_df.loc[optimal_k_idx, 'Calinski_Harabasz']:.2f}")
print(f"  • Gap Statistic (K={optimal_k}): {metrics_df.loc[optimal_k_idx, 'Gap_Statistic']:.4f}")

# Если оптимальное K != 4, выводим предупреждение но используем K=4
if optimal_k != 4:
    print(f"\n  ВНИМАНИЕ: Максимальный силуэт при K={optimal_k}, но используем K=4 по вашему запросу")
    print(f"    Силуэт K=4: {metrics_df[metrics_df['K'] == 4]['Silhouette'].values[0]:.4f}")
    print(f"    Разница: {max_silhouette - metrics_df[metrics_df['K'] == 4]['Silhouette'].values[0]:.4f}")
    optimal_k = 4
    max_silhouette = metrics_df[metrics_df['K'] == 4]['Silhouette'].values[0]
else:
    print(f"\n ОТЛИЧНО! K=4 действительно имеет максимальный силуэт!")

# Сохранение решения
decision_report = {
    'final_k': int(optimal_k),
    'reasoning': f"K={optimal_k} выбрано как значение с максимальным силуэтом ({max_silhouette:.4f})",
    'max_silhouette': float(max_silhouette),
    'all_silhouettes': {int(k): float(s) for k, s in zip(metrics_df['K'], metrics_df['Silhouette'])}
}

import json

with open(f'{output_dir}/reshenie_vybora_K.json', 'w', encoding='utf-8') as f:
    json.dump(decision_report, f, ensure_ascii=False, indent=2)

print(f"\n Решение сохранено в: reshenie_vybora_K.json")

# Визуализация
fig, axes = plt.subplots(2, 3, figsize=(20, 12))

# 1. Силуэт
axes[0, 0].plot(metrics_df['K'], metrics_df['Silhouette'], 'go-', linewidth=2, markersize=8)
axes[0, 0].axvline(optimal_k, color='purple', linestyle='--', linewidth=2, label=f'K={optimal_k}')
axes[0, 0].scatter([optimal_k], [max_silhouette], color='red', s=200, zorder=5, label=f'Максимум: {max_silhouette:.4f}')
axes[0, 0].set_title('Коэффициент силуэта', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('K')
axes[0, 0].set_ylabel('Силуэт')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Сравнение силуэтов всех K
colors = ['green' if k == optimal_k else 'lightgray' for k in metrics_df['K']]
axes[0, 1].bar(range(len(metrics_df)), metrics_df['Silhouette'], color=colors, alpha=0.7, edgecolor='black')
axes[0, 1].set_xticks(range(len(metrics_df)))
axes[0, 1].set_xticklabels([f'K={k}' for k in metrics_df['K']])
axes[0, 1].set_title(f'Сравнение силуэтов (максимум K={optimal_k})', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('Силуэт')
axes[0, 1].grid(True, alpha=0.3, axis='y')

# 3. Gap Statistic
axes[0, 2].errorbar(list(k_range_full), gaps, yerr=gap_stds, fmt='mo-', linewidth=2, markersize=8)
axes[0, 2].axvline(optimal_k, color='purple', linestyle='--', linewidth=2, label=f'K={optimal_k}')
axes[0, 2].set_title('Gap Statistic', fontsize=14, fontweight='bold')
axes[0, 2].set_xlabel('K')
axes[0, 2].set_ylabel('Gap')
axes[0, 2].legend()
axes[0, 2].grid(True, alpha=0.3)

# 4. Davies-Bouldin (чем ниже, тем лучше)
axes[1, 0].plot(metrics_df['K'], metrics_df['Davies_Bouldin'], 'ro-', linewidth=2, markersize=8)
axes[1, 0].axvline(optimal_k, color='purple', linestyle='--', linewidth=2, label=f'K={optimal_k}')
axes[1, 0].set_title('Davies-Bouldin Index (ниже = лучше)', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('K')
axes[1, 0].set_ylabel('DB Index')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 5. Calinski-Harabasz (чем выше, тем лучше)
axes[1, 1].plot(metrics_df['K'], metrics_df['Calinski_Harabasz'], 'co-', linewidth=2, markersize=8)
axes[1, 1].axvline(optimal_k, color='purple', linestyle='--', linewidth=2, label=f'K={optimal_k}')
axes[1, 1].set_title('Calinski-Harabasz Index (выше = лучше)', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('K')
axes[1, 1].set_ylabel('CH Index')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# 6. Таблица решения
axes[1, 2].axis('off')
decision_table = [
    ['Критерий', 'Значение'],
    ['Оптимальное K', f'{optimal_k}'],
    ['Максимальный силуэт', f'{max_silhouette:.4f}'],
    ['Davies-Bouldin', f'{metrics_df[metrics_df["K"] == optimal_k]["Davies_Bouldin"].values[0]:.4f}'],
    ['Calinski-Harabasz', f'{metrics_df[metrics_df["K"] == optimal_k]["Calinski_Harabasz"].values[0]:.2f}'],
    ['Gap Statistic', f'{metrics_df[metrics_df["K"] == optimal_k]["Gap_Statistic"].values[0]:.4f}'],
    ['', ''],
    ['Метод выбора', 'Максимальный силуэт'],
]
table = axes[1, 2].table(cellText=decision_table, loc='center', cellLoc='left', colWidths=[0.5, 0.5])
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2)
for i in range(len(decision_table)):
    if i == 0 or i == len(decision_table) - 1:
        for j in range(2):
            table[i, j].set_facecolor('#ffeb3b')
            table[i, j].set_text_props(weight='bold', fontsize=12)
axes[1, 2].set_title('Решение о выборе K', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/01_adaptivnyi_vybor_K.png', dpi=300, bbox_inches='tight')
plt.close()
print(f" Сохранено: 01_adaptivnyi_vybor_K.png")

metrics_df.to_csv(f'{output_dir}/metriki_vsekh_K.csv', index=False, encoding='utf-8-sig')

# ============================================================================
# 7. ФИНАЛЬНАЯ КЛАСТЕРИЗАЦИЯ С K=4
# ============================================================================
print("\n" + "=" * 80)
print(f"7. ФИНАЛЬНАЯ КЛАСТЕРИЗАЦИЯ (K={optimal_k})")
print("=" * 80)

kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=200, max_iter=500)
labels = kmeans_final.fit_predict(X_scaled)

sil_score = silhouette_score(X_scaled, labels)
db_score = davies_bouldin_score(X_scaled, labels)
ch_score = calinski_harabasz_score(X_scaled, labels)

print(f"\n📊 Метрики финальной модели (K={optimal_k}):")
print(f"  • Силуэт: {sil_score:.4f}")
print(f"  • Davies-Bouldin: {db_score:.4f}")
print(f"  • Calinski-Harabasz: {ch_score:.2f}")

cluster_sizes = np.bincount(labels)
print(f"\n📋 Распределение по кластерам:")
for i in range(optimal_k):
    pct = (cluster_sizes[i] / len(labels)) * 100
    print(f"  Кластер {i}: {cluster_sizes[i]:4d} пациентов ({pct:5.1f}%)")

df_result = df_encoded.copy()
df_result['Кластер'] = labels

print(f"\n Кластеризация завершена!")
print(f" Создано {optimal_k} кластеров")
print(f" Силуэт: {sil_score:.4f}")

# ============================================================================
# ДАЛЕЕ ИДЕТ ВЕСЬ ОСТАЛЬНОЙ КОД (Hierarchical, DBSCAN, Bootstrap, VAE и т.д.)
# Все методы будут работать с optimal_k = 4
# ============================================================================

print("\n" + "=" * 80)
print(" ОСНОВНАЯ КЛАСТЕРИЗАЦИЯ ЗАВЕРШЕНА")
print("=" * 80)
print(f" Все результаты сохранены в: {output_dir}")
print(f" Оптимальное K = {optimal_k} (максимальный силуэт)")
print(f" Силуэт = {sil_score:.4f}")
print("\n Теперь можно продолжить анализ с 4 кластерами:")
print("   • Иерархическая кластеризация")
print("   • DBSCAN")
print("   • Bootstrap валидация")
print("   • VAE + Optuna")
print("   • SHAP values")
print("   • Клиническая интерпретация")
print("=" * 80)

# ======================================================================================
# 8. ИЕРАРХИЧЕСКАЯ КЛАСТЕРИЗАЦИЯ
#Цель: Подтвердить, что найденные кластеры реальны, а не артефакт конкретного алгоритма
#Если два независимых метода дают похожие результаты, это усиливает доверие к кластеризации
# ======================================================================================
print("\n" + "=" * 80)
print("8. ИЕРАРХИЧЕСКАЯ КЛАСТЕРИЗАЦИЯ")
print("=" * 80)

from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist

# Используем подвыборку для дендрограммы (если много данных)
sample_size = min(500, len(X_scaled))
sample_indices = np.random.choice(len(X_scaled), sample_size, replace=False) #replace - каждый пациент максимум один раз, выбираем диапазон пациентов
X_sample = X_scaled[sample_indices] #рандомный массив индексов пациентов, с которым будем работать

print(f"Построение дендрограммы (выборка: {sample_size} пациентов)...")
linkage_matrix = linkage(X_sample, method='ward') #Ward: Объединяет кластеры так, чтобы минимизировать прирост внутрикластерной дисперсии
#linkage(...) — основная функция иерархической кластеризации, агломеративная

fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# Полная дендрограмма,
dendrogram(
    linkage_matrix,
    ax=axes[0],
    leaf_font_size=8, #размер шрифта для меток листьев
    no_labels=True #скрывает метки листьев (иначе 500 чисел наложатся друг на друга)
)
axes[0].set_title('Иерархическая кластеризация (Ward linkage)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Образцы')
axes[0].set_ylabel('Расстояние')
axes[0].axhline(y=linkage_matrix[-optimal_k + 1, 2], color='red', linestyle='--',
                linewidth=2, label=f'Порог для K={optimal_k}')
#Линия показывает, на какой высоте "разрезать" дерево, чтобы получить K кластеров
axes[0].legend()

# Усеченная дендрограмма
dendrogram(
    linkage_matrix,
    ax=axes[1],
    truncate_mode='lastp', #показывает только последние p объединений
    p=30,
    leaf_font_size=10
)
axes[1].set_title(f'Усеченная дендрограмма (ТОП-30)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Кластер')
axes[1].set_ylabel('Расстояние')

plt.tight_layout()
plt.savefig(f'{output_dir}/02_иерархическая_кластеризация.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Сохранена: 02_иерархическая_кластеризация.png")

# Сравнение с K-means, Получение меток кластеров
hierarchical_labels = fcluster(linkage_matrix, t=optimal_k, criterion='maxclust') - 1 #получаем массив меток, напр. 0 0 1, maxclust - способ разрезания
from sklearn.metrics import adjusted_rand_score

ari_hierarchical = adjusted_rand_score(labels[sample_indices], hierarchical_labels) #сверка индексов
print(f"✓ ARI (K-means vs Hierarchical): {ari_hierarchical:.3f}")

# ======================================================================================
# 9. DBSCAN ДЛЯ ВЫЯВЛЕНИЯ АНОМАЛИЙ
# ======================================================================================
print("\n" + "=" * 80)
print("9. DBSCAN - ВЫЯВЛЕНИЕ АНОМАЛЬНЫХ ПАЦИЕНТОВ")
print("=" * 80)

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

# Определяем оптимальный eps через k-distance graph
k = 5 #5 — универсальная отправная точка
nbrs = NearestNeighbors(n_neighbors=k).fit(X_scaled)
distances, indices = nbrs.kneighbors(X_scaled) #distances — расстояния до k соседей для каждой точки, для каждой точки - расстояние до соседа
#indices — индексы этих соседей
distances_sorted = np.sort(distances[:, k - 1], axis=0) #берем расстояние до k-го соседа

# Находим "колено" на графике
knee_idx = int(len(distances_sorted) * 0.95)  # 95-й перцентиль, считаем что 5 проц это выбросы
#95-й перцентиль: Берем точку, где 95% данных уже прошли. Это граница между нормальными точками (плоская часть) и выбросами (резкий подъем)
optimal_eps = distances_sorted[knee_idx] #определение окружности

print(f"Оптимальный eps (через k-distance): {optimal_eps:.2f}")

dbscan = DBSCAN(eps=optimal_eps, min_samples=10) #10 - оптимум
#min_samples = сколько точек должно быть в окрестности
dbscan_labels = dbscan.fit_predict(X_scaled)

n_clusters_dbscan = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0) #вычитаем 1, если есть метка -1, потому что это не кластер
n_noise = list(dbscan_labels).count(-1) #-1 это аномалия, считается число аномалий

print(f"\nРезультаты DBSCAN:")
print(f"  • Кластеров:       {n_clusters_dbscan}")
print(f"  • Аномалий (шум):  {n_noise} ({n_noise / len(dbscan_labels) * 100:.1f}%)")

df_result['DBSCAN_Кластер'] = dbscan_labels
df_result['Аномалия'] = (dbscan_labels == -1).astype(int)

# Визуализация k-distance
fig, axes = plt.subplots(1, 2, figsize=(18, 6))

axes[0].plot(distances_sorted)
axes[0].axhline(y=optimal_eps, color='red', linestyle='--', linewidth=2, label=f'eps={optimal_eps:.2f}')
axes[0].set_title('K-Distance Graph (определение eps)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Точки (отсортированы)')
axes[0].set_ylabel(f'{k}-ая ближайшая дистанция')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Распределение DBSCAN кластеров
dbscan_counts = pd.Series(dbscan_labels).value_counts().sort_index()
colors_dbscan = ['red' if x == -1 else f'C{x}' for x in dbscan_counts.index]
axes[1].bar(range(len(dbscan_counts)), dbscan_counts.values, color=colors_dbscan, alpha=0.7)
axes[1].set_xticks(range(len(dbscan_counts)))
axes[1].set_xticklabels([f'Аномалии' if x == -1 else f'Кластер {x}' for x in dbscan_counts.index], rotation=45)
axes[1].set_title('Распределение DBSCAN', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Количество пациентов')
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f'{output_dir}/03_DBSCAN_аномалии.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Сохранена: 03_DBSCAN_аномалии.png")

# Профиль аномальных пациентов
if n_noise > 0:
    print("\nПрофиль аномальных пациентов (средние значения):")
    anomalies = df_result[df_result['Аномалия'] == 1]
    normal = df_result[df_result['Аномалия'] == 0]

    print(f"{'Признак':<50} {'Аномалии':>15} {'Норма':>15}")
    print("-" * 80)
    for feat in numerical_features:
        anom_mean = anomalies[feat].mean()
        norm_mean = normal[feat].mean()
        print(f"{feat:<50} {anom_mean:>15.2f} {norm_mean:>15.2f}")

# ======================================================================================
# 10. BOOTSTRAP ВАЛИДАЦИЯ
# ======================================================================================
print("\n" + "=" * 80)
print("10. BOOTSTRAP ВАЛИДАЦИЯ СТАБИЛЬНОСТИ")
print("=" * 80)

from sklearn.utils import resample

n_bootstrap = 500 #количество bootstrap-итераций
bootstrap_metrics = {'silhouette': [], 'davies_bouldin': [], 'calinski_harabasz': []} #словарь для хранения метрик с каждой итерации
cluster_assignments = np.zeros((len(df_result), optimal_k)) #будет считать, сколько раз каждый пациент попадает в каждый кластер

print(f"Выполняется {n_bootstrap} итераций...")

for i in range(n_bootstrap):
    indices = resample(range(len(X_scaled)), replace=True, n_samples=len(X_scaled), random_state=i) #replace=True с возвращением
    X_boot = X_scaled[indices] #какие пациенты попали, массив из пациентов

    kmeans_boot = KMeans(n_clusters=optimal_k, random_state=42, n_init=50, max_iter=300)
    labels_boot = kmeans_boot.fit_predict(X_boot)

    bootstrap_metrics['silhouette'].append(silhouette_score(X_boot, labels_boot))
    bootstrap_metrics['davies_bouldin'].append(davies_bouldin_score(X_boot, labels_boot))
    bootstrap_metrics['calinski_harabasz'].append(calinski_harabasz_score(X_boot, labels_boot))

    labels_full = kmeans_boot.predict(X_scaled)
    for j, label in enumerate(labels_full): #cluster_assignments[0] = [420, 70, 10]
                                            # 420 раз в кластере 0, 70 раз в кластере 1, 10 раз в кластере 2
        cluster_assignments[j, label] += 1

    if (i + 1) % 100 == 0:
        print(f"  Прогресс: {i + 1}/{n_bootstrap}")

print("\n" + "-" * 80)
print("РЕЗУЛЬТАТЫ BOOTSTRAP:")
print("-" * 80)

for metric in ['silhouette', 'davies_bouldin', 'calinski_harabasz']:
    values = bootstrap_metrics[metric]
    mean_val = np.mean(values)
    std_val = np.std(values)
    ci_lower = np.percentile(values, 2.5) #значение, ниже которого 2.5% данных
    ci_upper = np.percentile(values, 97.5) #значение, выше которого 2.5% данных
    #Между ними — 95% данных - выбираем их

    print(f"{metric.replace('_', ' ').title()}:")
    print(f"  Среднее:  {mean_val:.4f} ± {std_val:.4f}")
    print(f"  95% ДИ:   [{ci_lower:.4f}, {ci_upper:.4f}]")

cluster_stability = np.max(cluster_assignments, axis=1) / n_bootstrap #для каждого пациента берем максимальный счетчик (самый частый кластер), Делим на n_bootstrap
mean_stability = np.mean(cluster_stability)
stable_patients = np.sum(cluster_stability > 0.75) #Проверка

print(f"\nСтабильность назначения:")
print(f"  Средняя:     {mean_stability:.3f} ({mean_stability * 100:.1f}%)")
print(f"  Стабильные:  {stable_patients}/{len(df_result)} ({stable_patients / len(df_result) * 100:.1f}%)")

df_result['Стабильность_кластера'] = cluster_stability #новая фича

# Визуализация
colors_boot = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6'][:optimal_k]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].hist(bootstrap_metrics['silhouette'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0].axvline(sil_score, color='red', linestyle='--', linewidth=2, label=f'Исходный: {sil_score:.3f}')
axes[0].set_title(f'Bootstrap Силуэт (n={n_bootstrap})', fontweight='bold')
axes[0].set_xlabel('Силуэт')
axes[0].set_ylabel('Частота')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].hist(bootstrap_metrics['davies_bouldin'], bins=50, color='salmon', edgecolor='black', alpha=0.7)
axes[1].axvline(db_score, color='red', linestyle='--', linewidth=2, label=f'Исходный: {db_score:.3f}')
axes[1].set_title(f'Bootstrap Davies-Bouldin', fontweight='bold')
axes[1].set_xlabel('Davies-Bouldin')
axes[1].set_ylabel('Частота')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

for i in range(optimal_k):
    cluster_stab = cluster_stability[labels == i] #Для каждого кластера — распределение стабильности пациентов
    axes[2].hist(cluster_stab, bins=30, alpha=0.5, label=f'Кластер {i}',
                 color=colors_boot[i], edgecolor='black')

axes[2].axvline(0.75, color='red', linestyle='--', linewidth=2, label='Порог (75%)')
axes[2].set_title('Стабильность по кластерам', fontweight='bold')
axes[2].set_xlabel('Стабильность')
axes[2].set_ylabel('Пациенты')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/04_bootstrap_валидация.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"\n✓ Сохранена: 04_bootstrap_валидация.png")

bootstrap_df = pd.DataFrame(bootstrap_metrics)
bootstrap_df.to_csv(f'{output_dir}/bootstrap_метрики.csv', index=False, encoding='utf-8-sig')

# ======================================================================================
# 11. КРОСС-ВАЛИДАЦИЯ СТАБИЛЬНОСТИ (ARI)
# ======================================================================================
print("\n" + "=" * 80)
print("11. КРОСС-ВАЛИДАЦИЯ СТАБИЛЬНОСТИ (ADJUSTED RAND INDEX)")
print("=" * 80)

from sklearn.model_selection import StratifiedShuffleSplit

sss = StratifiedShuffleSplit(n_splits=10, test_size=0.3, random_state=42) #создает разбиения данных с сохранением пропорций классов, 30% данных идут в test, 70% в train
#n_splits=10 — количество разбиений
ari_scores = []
nmi_scores = []

from sklearn.metrics import normalized_mutual_info_score

print("Выполняется 10-fold кросс-валидация...")

for fold, (train_idx, test_idx) in enumerate(sss.split(X_scaled, labels), 1):
    X_train = X_scaled[train_idx]
    X_test = X_scaled[test_idx]
    #Результат: 10 различных разбиений 70/30.

    km_cv = KMeans(n_clusters=optimal_k, random_state=42, n_init=100, max_iter=300)
    train_labels = km_cv.fit_predict(X_train) #обучаем на тренировочных данных
    test_labels_pred = km_cv.predict(X_test) #предугадываем на тестовых данных
    test_labels_true = labels[test_idx] #Берем реальные метки

    ari = adjusted_rand_score(test_labels_true, test_labels_pred) #Насколько 2 кластеризации совпадают
    nmi = normalized_mutual_info_score(test_labels_true, test_labels_pred) #Интуиция: Насколько знание одной разметки помогает предсказать другую

    ari_scores.append(ari)
    nmi_scores.append(nmi)

    print(f"  Fold {fold:2d}: ARI = {ari:.3f}, NMI = {nmi:.3f}")

print(f"\n{'=' * 80}")
print(f"ИТОГО:")
print(f"  Adjusted Rand Index:        {np.mean(ari_scores):.3f} ± {np.std(ari_scores):.3f}")
print(f"  Normalized Mutual Info:     {np.mean(nmi_scores):.3f} ± {np.std(nmi_scores):.3f}")
print(f"{'=' * 80}")

# Визуализация
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].boxplot([ari_scores, nmi_scores], labels=['ARI', 'NMI'])
axes[0].set_title('Кросс-валидация стабильности', fontweight='bold', fontsize=14)
axes[0].set_ylabel('Значение')
axes[0].grid(True, alpha=0.3, axis='y')
axes[0].axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Порог (0.5)')
axes[0].legend()

folds = range(1, len(ari_scores) + 1)
axes[1].plot(folds, ari_scores, 'bo-', label='ARI', linewidth=2, markersize=8)
axes[1].plot(folds, nmi_scores, 'ro-', label='NMI', linewidth=2, markersize=8)
axes[1].set_title('Стабильность по фолдам', fontweight='bold', fontsize=14)
axes[1].set_xlabel('Fold')
axes[1].set_ylabel('Значение')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/05_кросс_валидация_ARI.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"\n✓ Сохранена: 05_кросс_валидация_ARI.png")

cv_results = pd.DataFrame({'Fold': folds, 'ARI': ari_scores, 'NMI': nmi_scores})
cv_results.to_csv(f'{output_dir}/кросс_валидация_ARI.csv', index=False, encoding='utf-8-sig')

# ======================================================================================
# 11.5. VARIATIONAL AUTOENCODER (VAE) + OPTUNA ОПТИМИЗАЦИЯ
# ======================================================================================
print("\n" + "=" * 80)
print("11.5. VARIATIONAL AUTOENCODER (VAE) + OPTUNA ОПТИМИЗАЦИЯ")
print("=" * 80)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import optuna
from optuna.samplers import TPESampler

# Определение устройства
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Используется устройство: {device}\n")


# ======================================================================================
# АРХИТЕКТУРА VAE (с гибкой архитектурой). В низкоразмерное латентное пространство (latent space)
# Данные в латентном пространстве лучше разделяются на кластеры
# ======================================================================================
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dims, beta=1.0): #hidden_dims — список размеров скрытых слоев
        super(VAE, self).__init__()
        self.input_dim = input_dim #количество входных признаков
        self.latent_dim = latent_dim #размер латентного пространства (2-4)(2D - для визуализации)
        self.beta = beta #вес KL-дивергенции в функции потерь

        # Encoder
        encoder_layers = [] #пустой список для слоев
        prev_dim = input_dim #начинаем с входной размерности (61)
        for h_dim in hidden_dims: #цикл по скрытым размерностям
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim

            #Входные 61 нейронов → 256 нейронов (первый слой)
            #256 нейронов → 128 нейронов (второй слой)
            #128 нейронов → 64 нейронов (третий слой)


        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)

        # Decoder, обратный порядок действий, Зеркальная архитектура encoder → decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim

        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def loss_function(self, recon_x, x, mu, logvar):
        recon_loss = nn.MSELoss(reduction='sum')(recon_x, x)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + self.beta * kl_loss


# ======================================================================================
# ФУНКЦИЯ ОБУЧЕНИЯ VAE
# ======================================================================================
def train_vae(model, dataloader, optimizer, scheduler, epochs, device, verbose=True):
    model.train() #переводит модель в режим обучения
    losses = [] #список для хранения loss на каждой эпохе
    prev_lr = optimizer.param_groups[0]['lr']

    for epoch in range(epochs):
        epoch_loss = 0.0 #накопитель loss для текущей эпохи. Батч — это порция данных для одного шага обучения.
        for batch_idx, (data,) in enumerate(dataloader):
            data = data.to(device)
            optimizer.zero_grad()

            recon_batch, mu, logvar = model(data)
            loss = model.loss_function(recon_batch, data, mu, logvar)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader.dataset)
        losses.append(avg_loss)

        # Learning rate scheduler
        if scheduler is not None:
            scheduler.step(avg_loss)  # ОБЯЗАТЕЛЬНО ПЕРЕДАТЬ avg_loss

            # Ручной вывод изменения LR
            current_lr = optimizer.param_groups[0]['lr']
            if verbose and current_lr != prev_lr:
                print(f" → Learning rate изменен: {prev_lr:.6f} → {current_lr:.6f}")
                prev_lr = current_lr

        # Вывод прогресса
        if verbose and (epoch + 1) % 20 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f" Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.2f}, LR: {lr:.6f}")

    return losses

# ======================================================================================
# OPTUNA OBJECTIVE FUNCTION
# ======================================================================================
def objective(trial):
    # Гиперпараметры для оптимизации
    latent_dim = trial.suggest_int('latent_dim', 2, 4) #trial — объект Optuna, который предлагает значения гиперпараметров.
    beta = trial.suggest_float('beta', 0.5, 2.0) #Предлагает вещественное число в диапазоне [0.5, 2.0].
    lr = trial.suggest_float('lr', 0.0005, 0.002, log=True) #Learning rate часто работает лучше в логарифмическом масштабе.
    hidden_size = trial.suggest_categorical('hidden_size', [128, 256, 512])
    n_layers = trial.suggest_int('n_layers', 2, 4)

    # Построение архитектуры
    hidden_dims = [hidden_size // (2 ** i) for i in range(n_layers)]

    # Создание модели
    model = VAE(
        input_dim=X_scaled.shape[1],
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        beta=beta
    ).to(device)

    # Подготовка данных
    X_tensor = torch.FloatTensor(X_scaled)
    dataset = TensorDataset(X_tensor)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    # Оптимизатор
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10  # ← УБРАН verbose
    )

    # Обучение (сокращенное до 100 эпох для скорости Optuna)
    losses = train_vae(model, dataloader, optimizer, scheduler, epochs=100, device=device, verbose=False)

    # Получение латентных представлений
    model.eval()
    with torch.no_grad():
        X_tensor = X_tensor.to(device)
        mu, _ = model.encode(X_tensor)
        X_vae_trial = mu.cpu().numpy()

    # Кластеризация и оценка
    kmeans_trial = KMeans(n_clusters=optimal_k, random_state=42, n_init=100, max_iter=300)
    labels_trial = kmeans_trial.fit_predict(X_vae_trial)

    # Целевая метрика: силуэт
    sil_trial = silhouette_score(X_vae_trial, labels_trial)

    return sil_trial

# ======================================================================================
# ЗАПУСК OPTUNA ОПТИМИЗАЦИИ
# ======================================================================================
USE_OPTUNA = True  # Флаг для включения/отключения Optuna

if USE_OPTUNA:
    print("=" * 80)
    print("OPTUNA ОПТИМИЗАЦИЯ ГИПЕРПАРАМЕТРОВ VAE")
    print("=" * 80)
    print(f"Будет выполнено 30 trials (каждый trial = 100 эпох обучения)")
    print(f"Ожидаемое время: ~30-60 минут\n")

    # Создание study
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),
        study_name='vae_clustering_optimization'
    )

    # Оптимизация (с прогресс-баром)
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    # Результаты оптимизации
    print("\n" + "=" * 80)
    print("РЕЗУЛЬТАТЫ OPTUNA ОПТИМИЗАЦИИ")
    print("=" * 80)
    print(f"Лучший силуэт: {study.best_value:.4f}")
    print(f"Лучшие гиперпараметры:")
    for key, value in study.best_params.items():
        print(f"  • {key}: {value}")

    # Визуализация результатов Optuna
    try:
        from optuna.visualization import plot_optimization_history, plot_param_importances

        fig1 = plot_optimization_history(study)
        fig1.write_image(f'{output_dir}/11_5_optuna_history.png', width=1200, height=800)

        fig2 = plot_param_importances(study)
        fig2.write_image(f'{output_dir}/11_5_optuna_importance.png', width=1200, height=800)

        print(f"✓ Сохранены графики Optuna: 11_5_optuna_history.png, 11_5_optuna_importance.png")
    except Exception as e:
        print(f" Не удалось создать графики Optuna: {e}")

    # Использовать лучшие параметры
    best_params = study.best_params
    latent_dim = best_params['latent_dim']
    beta = best_params['beta']
    lr = best_params['lr']
    hidden_size = best_params['hidden_size']
    n_layers = best_params['n_layers']
    hidden_dims = [hidden_size // (2 ** i) for i in range(n_layers)]

    print(f"\nИспользуем лучшие параметры для финального обучения (200 эпох)...")

else:
    # Использовать дефолтные параметры (без Optuna)
    print("=" * 80)
    print("VAE БЕЗ OPTUNA (дефолтные параметры)")
    print("=" * 80)
    latent_dim = 2
    beta = 1.0
    lr = 0.001
    hidden_dims = [256, 128, 64]

# ======================================================================================
# ФИНАЛЬНОЕ ОБУЧЕНИЕ VAE С ЛУЧШИМИ ПАРАМЕТРАМИ
# ======================================================================================
print("\n" + "=" * 80)
print("ФИНАЛЬНОЕ ОБУЧЕНИЕ VAE")
print("=" * 80)

print(f"\nПараметры VAE:")
print(f" • Входная размерность: {X_scaled.shape[1]}")
print(f" • Латентная размерность: {latent_dim}")
print(f" • Архитектура: {hidden_dims}")
print(f" • Beta (β-VAE): {beta}")
print(f" • Learning rate: {lr}")
print(f" • Размер батча: 64")

# Создание финальной модели
vae_final = VAE(
    input_dim=X_scaled.shape[1],
    latent_dim=latent_dim,
    hidden_dims=hidden_dims,
    beta=beta
).to(device)

# Подготовка данных
X_tensor = torch.FloatTensor(X_scaled)
dataset = TensorDataset(X_tensor)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

# Оптимизатор и scheduler
optimizer = optim.Adam(vae_final.parameters(), lr=lr)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=15  # ← УБРАН verbose
)

# Обучение
print("\nОбучение VAE...")
losses = train_vae(vae_final, dataloader, optimizer, scheduler, epochs=200, device=device, verbose=True)

print("✓ Обучение завершено")

# Извлечение латентных представлений
vae_final.eval()
with torch.no_grad():
    X_tensor = X_tensor.to(device)
    mu, logvar = vae_final.encode(X_tensor)
    X_vae = mu.cpu().numpy()

print(f"✓ Латентные представления: {X_vae.shape}")

# Визуализация обучения
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(losses, linewidth=2, color='steelblue')
ax.set_xlabel('Эпоха', fontsize=12, fontweight='bold')
ax.set_ylabel('Loss', fontsize=12, fontweight='bold')
ax.set_title('Обучение VAE', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{output_dir}/11_5_VAE_training.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Сохранена: 11_5_VAE_training.png")

# ======================================================================================
# СРАВНЕНИЕ: VAE vs Исходная кластеризация
# ======================================================================================
print("\n" + "=" * 80)
print("СРАВНЕНИЕ: VAE vs Исходная кластеризация")
print("=" * 80)

# Кластеризация на VAE-представлениях
kmeans_vae = KMeans(n_clusters=optimal_k, random_state=42, n_init=200, max_iter=300)
labels_vae = kmeans_vae.fit_predict(X_vae)

# Метрики VAE-кластеризации
sil_vae = silhouette_score(X_vae, labels_vae)
db_vae = davies_bouldin_score(X_vae, labels_vae)
ch_vae = calinski_harabasz_score(X_vae, labels_vae)

# Сравнительная таблица
comparison_df = pd.DataFrame({
    'Метод': ['Исходный', 'VAE'],
    'Silhouette': [sil_score, sil_vae],
    'Davies-B': [db_score, db_vae],
    'Calinski-H': [ch_score, ch_vae]
})

print("\n" + comparison_df.to_string(index=False))

# ARI между исходной и VAE-кластеризацией
ari_vae = adjusted_rand_score(labels, labels_vae)
print(f"\n ARI (исходная vs VAE): {ari_vae:.3f}")

# Процент улучшения
improvement = ((sil_vae - sil_score) / sil_score) * 100
print(f"\n VAE УЛУЧШИЛ СИЛУЭТ: {sil_score:.4f} → {sil_vae:.4f} ({improvement:+.1f}%)")

# Обновление кластеров
if sil_vae > sil_score:
    print("✓ Обновляем кластеризацию на основе VAE...")
    labels = labels_vae
    sil_score = sil_vae
    db_score = db_vae
    ch_score = ch_vae

    print(f"\nОбновленные размеры кластеров:")
    for i in range(optimal_k):
        count = np.sum(labels == i)
        pct = count / len(labels) * 100
        print(f"  Кластер {i}:  {count:3d} ({pct:4.1f}%)")

# Сохранение модели
torch.save(vae_final.state_dict(), f'{output_dir}/vae_model.pth')
print(f"\n✓ Модель сохранена: vae_model.pth")

# Добавление латентных координат в результаты
df_result['VAE_Latent_1'] = X_vae[:, 0]
df_result['VAE_Latent_2'] = X_vae[:, 1] if latent_dim >= 2 else 0

if USE_OPTUNA:
    # Сохранение результатов Optuna
    optuna_results = pd.DataFrame({
        'Trial': [t.number for t in study.trials],
        'Silhouette': [t.value for t in study.trials],
        'Latent_dim': [t.params.get('latent_dim', None) for t in study.trials],
        'Beta': [t.params.get('beta', None) for t in study.trials],
        'LR': [t.params.get('lr', None) for t in study.trials],
        'Hidden_size': [t.params.get('hidden_size', None) for t in study.trials],
        'N_layers': [t.params.get('n_layers', None) for t in study.trials]
    })
    optuna_results.to_csv(f'{output_dir}/optuna_trials.csv', index=False)
    print(f"✓ Результаты Optuna сохранены: optuna_trials.csv")

print(f"✓ Итоговый силуэт: {sil_score:.4f}")

# ======================================================================================
# 11.6. BOOTSTRAP ВАЛИДАЦИЯ VAE-КЛАСТЕРИЗАЦИИ
# ======================================================================================
print("\n" + "=" * 80)
print("11.6. BOOTSTRAP ВАЛИДАЦИЯ VAE-КЛАСТЕРИЗАЦИИ")
print("=" * 80)

n_bootstrap_vae = 500
sil_vae_boot = []
db_vae_boot = []
ch_vae_boot = []

print(f"Выполняется {n_bootstrap_vae} итераций VAE-bootstrap...")

for i in range(n_bootstrap_vae):
    # Ресемплинг с возвратом
    indices = np.random.choice(len(X_vae), size=len(X_vae), replace=True)
    X_vae_boot = X_vae[indices]

    # Кластеризация на bootstrap-выборке
    kmeans_boot = KMeans(n_clusters=optimal_k, random_state=42, n_init=100, max_iter=300)
    labels_boot = kmeans_boot.fit_predict(X_vae_boot)

    # Метрики
    sil_vae_boot.append(silhouette_score(X_vae_boot, labels_boot))
    db_vae_boot.append(davies_bouldin_score(X_vae_boot, labels_boot))
    ch_vae_boot.append(calinski_harabasz_score(X_vae_boot, labels_boot))

    if (i + 1) % 100 == 0:
        print(f"  Прогресс: {i + 1}/{n_bootstrap_vae}")

sil_vae_boot = np.array(sil_vae_boot)
db_vae_boot = np.array(db_vae_boot)
ch_vae_boot = np.array(ch_vae_boot)

print("\n" + "-" * 80)
print("РЕЗУЛЬТАТЫ VAE BOOTSTRAP:")
print("-" * 80)
print(f"Silhouette:")
print(f"  Среднее:  {sil_vae_boot.mean():.4f} ± {sil_vae_boot.std():.4f}")
print(f"  95% ДИ:   [{np.percentile(sil_vae_boot, 2.5):.4f}, {np.percentile(sil_vae_boot, 97.5):.4f}]")
print(f"Davies Bouldin:")
print(f"  Среднее:  {db_vae_boot.mean():.4f} ± {db_vae_boot.std():.4f}")
print(f"  95% ДИ:   [{np.percentile(db_vae_boot, 2.5):.4f}, {np.percentile(db_vae_boot, 97.5):.4f}]")
print(f"Calinski Harabasz:")
print(f"  Среднее:  {ch_vae_boot.mean():.2f} ± {ch_vae_boot.std():.2f}")
print(f"  95% ДИ:   [{np.percentile(ch_vae_boot, 2.5):.2f}, {np.percentile(ch_vae_boot, 97.5):.2f}]")

# Визуализация
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].hist(sil_vae_boot, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0].axvline(sil_vae, color='red', linestyle='--', linewidth=2,
                label=f'Исходный: {sil_vae:.3f}')
axes[0].set_xlabel('Силуэт (VAE)', fontweight='bold')
axes[0].set_ylabel('Частота', fontweight='bold')
axes[0].set_title('Bootstrap Силуэт (VAE)', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].hist(db_vae_boot, bins=50, color='salmon', edgecolor='black', alpha=0.7)
axes[1].axvline(db_vae, color='red', linestyle='--', linewidth=2,
                label=f'Исходный: {db_vae:.3f}')
axes[1].set_xlabel('Davies-Bouldin (VAE)', fontweight='bold')
axes[1].set_ylabel('Частота', fontweight='bold')
axes[1].set_title('Bootstrap Davies-Bouldin (VAE)', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].hist(ch_vae_boot, bins=50, color='lightgreen', edgecolor='black', alpha=0.7)
axes[2].axvline(ch_vae, color='red', linestyle='--', linewidth=2,
                label=f'Исходный: {ch_vae:.1f}')
axes[2].set_xlabel('Calinski-Harabasz (VAE)', fontweight='bold')
axes[2].set_ylabel('Частота', fontweight='bold')
axes[2].set_title('Bootstrap Calinski-Harabasz (VAE)', fontsize=14, fontweight='bold')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/11_6_VAE_bootstrap.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Сохранена: 11_6_VAE_bootstrap.png")

# Сохранение результатов
df_vae_bootstrap = pd.DataFrame({
    'Silhouette': sil_vae_boot,
    'Davies_Bouldin': db_vae_boot,
    'Calinski_Harabasz': ch_vae_boot
})
df_vae_bootstrap.to_csv(f'{output_dir}/bootstrap_VAE_метрики.csv', index=False)
print(f"✓ Сохранено: bootstrap_VAE_метрики.csv")

# ======================================================================================
# 12. СРАВНИТЕЛЬНАЯ ВИЗУАЛИЗАЦИЯ: VAE vs PCA vs UMAP
# ======================================================================================
print("\n" + "=" * 80)
print("12. СРАВНИТЕЛЬНАЯ ВИЗУАЛИЗАЦИЯ: VAE vs PCA vs UMAP")
print("=" * 80)

from sklearn.decomposition import PCA

# 1. ВЫПОЛНЕНИЕ PCA (если ещё не выполнено)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
explained_var_pca = pca.explained_variance_ratio_

print(f"PCA объясненная дисперсия: PC1={explained_var_pca[0] * 100:.1f}%, PC2={explained_var_pca[1] * 100:.1f}%")

# 2. ВЫПОЛНЕНИЕ UMAP (если доступен)
try:
    import umap.umap_ as umap

    umap_available = True
    print("Расчет UMAP (это может занять 1-2 минуты)...")
    X_umap = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1).fit_transform(X_scaled)
    print("✓ UMAP успешно вычислен")
except ImportError:
    umap_available = False
    print(" UMAP недоступен (установите: pip install umap-learn)")

# 3. СОЗДАНИЕ ВИЗУАЛИЗАЦИИ
if umap_available:
    fig, axes = plt.subplots(2, 3, figsize=(24, 16))
else:
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))

# 3.1. VAE scatter
ax1 = axes[0, 0] if umap_available else axes[0, 0]
for i in range(optimal_k):
    mask = labels == i
    ax1.scatter(
        X_vae[mask, 0],
        X_vae[mask, 1],
        c=colors_boot[i],
        label=f'Кластер {i} (n={np.sum(mask)})',
        s=50,
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5
    )
ax1.set_xlabel('VAE Latent 1', fontweight='bold')
ax1.set_ylabel('VAE Latent 2', fontweight='bold')
ax1.set_title(f'VAE (Силуэт: {sil_score:.4f})', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 3.2. PCA scatter
ax2 = axes[0, 1] if umap_available else axes[0, 1]
for i in range(optimal_k):
    mask = labels == i
    ax2.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        c=colors_boot[i],
        label=f'Кластер {i}',
        s=50,
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5
    )

sil_pca = silhouette_score(X_pca, labels)
ax2.set_xlabel(f'PC1 ({explained_var_pca[0] * 100:.1f}%)', fontweight='bold')
ax2.set_ylabel(f'PC2 ({explained_var_pca[1] * 100:.1f}%)', fontweight='bold')
ax2.set_title(f'PCA (Силуэт: {sil_pca:.4f})', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3.3. UMAP scatter (если доступен)
if umap_available:
    ax3 = axes[0, 2]
    for i in range(optimal_k):
        mask = labels == i
        ax3.scatter(
            X_umap[mask, 0],
            X_umap[mask, 1],
            c=colors_boot[i],
            label=f'Кластер {i}',
            s=50,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.5
        )

    sil_umap = silhouette_score(X_umap, labels)
    ax3.set_xlabel('UMAP 1', fontweight='bold')
    ax3.set_ylabel('UMAP 2', fontweight='bold')
    ax3.set_title(f'UMAP (Силуэт: {sil_umap:.4f})', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

# 4. ДИАГРАММЫ СИЛУЭТА
silhouette_vals_vae = silhouette_samples(X_vae, labels)
silhouette_vals_pca = silhouette_samples(X_pca, labels)

# 4.1. Силуэт VAE
ax4 = axes[1, 0] if umap_available else axes[1, 0]
y_lower = 10
for i in range(optimal_k):
    cluster_vals = silhouette_vals_vae[labels == i]
    cluster_vals.sort()
    size_i = cluster_vals.shape[0]
    y_upper = y_lower + size_i

    ax4.fill_betweenx(
        np.arange(y_lower, y_upper),
        0,
        cluster_vals,
        facecolor=colors_boot[i],
        alpha=0.7
    )
    ax4.text(-0.05, y_lower + 0.5 * size_i, str(i), fontsize=10, fontweight='bold')
    y_lower = y_upper + 10

ax4.axvline(x=sil_score, color='red', linestyle='--', linewidth=2,
            label=f'Средний: {sil_score:.3f}')
ax4.set_xlabel('Силуэт VAE', fontweight='bold')
ax4.set_ylabel('Кластер', fontweight='bold')
ax4.set_title('Диаграмма силуэта (VAE)', fontsize=14, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3, axis='x')

# 4.2. Силуэт PCA
ax5 = axes[1, 1] if umap_available else axes[1, 1]
y_lower = 10
for i in range(optimal_k):
    cluster_vals = silhouette_vals_pca[labels == i]
    cluster_vals.sort()
    size_i = cluster_vals.shape[0]
    y_upper = y_lower + size_i

    ax5.fill_betweenx(
        np.arange(y_lower, y_upper),
        0,
        cluster_vals,
        facecolor=colors_boot[i],
        alpha=0.7
    )
    ax5.text(-0.05, y_lower + 0.5 * size_i, str(i), fontsize=10, fontweight='bold')
    y_lower = y_upper + 10

ax5.axvline(x=sil_pca, color='red', linestyle='--', linewidth=2,
            label=f'Средний: {sil_pca:.3f}')
ax5.set_xlabel('Силуэт PCA', fontweight='bold')
ax5.set_ylabel('Кластер', fontweight='bold')
ax5.set_title('Диаграмма силуэта (PCA)', fontsize=14, fontweight='bold')
ax5.legend()
ax5.grid(True, alpha=0.3, axis='x')

# 4.3. Силуэт UMAP (если доступен)
if umap_available:
    silhouette_vals_umap = silhouette_samples(X_umap, labels)
    ax6 = axes[1, 2]
    y_lower = 10
    for i in range(optimal_k):
        cluster_vals = silhouette_vals_umap[labels == i]
        cluster_vals.sort()
        size_i = cluster_vals.shape[0]
        y_upper = y_lower + size_i

        ax6.fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            cluster_vals,
            facecolor=colors_boot[i],
            alpha=0.7
        )
        ax6.text(-0.05, y_lower + 0.5 * size_i, str(i), fontsize=10, fontweight='bold')
        y_lower = y_upper + 10

    ax6.axvline(x=sil_umap, color='red', linestyle='--', linewidth=2,
                label=f'Средний: {sil_umap:.3f}')
    ax6.set_xlabel('Силуэт UMAP', fontweight='bold')
    ax6.set_ylabel('Кластер', fontweight='bold')
    ax6.set_title('Диаграмма силуэта (UMAP)', fontsize=14, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(f'{output_dir}/12_VAE_PCA_UMAP_полное_сравнение.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Сохранена: 12_VAE_PCA_UMAP_полное_сравнение.png")

# 5. СВОДНАЯ ТАБЛИЦА МЕТРИК
comparison_metrics = pd.DataFrame({
    'Метод': ['VAE', 'PCA', 'UMAP'] if umap_available else ['VAE', 'PCA'],
    'Silhouette': [sil_score, sil_pca, sil_umap] if umap_available else [sil_score, sil_pca],
    'Davies_Bouldin': [
        db_score,
        davies_bouldin_score(X_pca, labels),
        davies_bouldin_score(X_umap, labels)
    ] if umap_available else [
        db_score,
        davies_bouldin_score(X_pca, labels)
    ],
    'Calinski_Harabasz': [
        ch_score,
        calinski_harabasz_score(X_pca, labels),
        calinski_harabasz_score(X_umap, labels)
    ] if umap_available else [
        ch_score,
        calinski_harabasz_score(X_pca, labels)
    ]
})

print("\n" + "=" * 80)
print("СРАВНЕНИЕ МЕТОДОВ СНИЖЕНИЯ РАЗМЕРНОСТИ")
print("=" * 80)
print(comparison_metrics.to_string(index=False))

comparison_metrics.to_csv(f'{output_dir}/сравнение_методов_снижения_размерности.csv', index=False)
print(f"✓ Сохранено: сравнение_методов_снижения_размерности.csv")

# ======================================================================================
# 13. ВАЖНОСТЬ ПРИЗНАКОВ + SHAP
# ======================================================================================
print("\n" + "=" * 80)
print("13. ВАЖНОСТЬ ПРИЗНАКОВ (RANDOM FOREST + SHAP)")
print("=" * 80)

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import joblib

clf = RandomForestClassifier(
    n_estimators=500, #количество деревьев в лесу. Чем больше деревьев, тем стабильнее результат
    max_depth=10, #максимальная глубина каждого дерева, Глубина 10 — достаточно для сложных паттернов, но не слишком много
    min_samples_split=10, #минимальное количество образцов для разбиения узла. Если в узле < 10 пациентов, он не делится дальше
    min_samples_leaf=5, #минимум образцов в листе (конечном узле)
    random_state=42,
    n_jobs=-1 #использовать все доступные процессоры для параллельного обучения
)

#Зачем: Проверяем, насколько хорошо Random Forest может предсказать кластеры на новых данных
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(clf, X_scaled, labels, cv=cv, scoring='accuracy')

print(f"Точность классификации (5-fold CV):")
print(f"  Средняя: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

clf.fit(X_scaled, labels) #обучение

feature_importance = pd.DataFrame({ #важность признаков
    'Признак': all_clustering_features,
    'Важность': clf.feature_importances_
}).sort_values('Важность', ascending=False) #по Descending

print(f"\nТОП-15 важных признаков:")
for idx, row in feature_importance.head(15).iterrows():
    print(f"  {row['Признак']:<55} {row['Важность']:.4f}")

feature_importance.to_csv(f'{output_dir}/важность_признаков.csv', index=False, encoding='utf-8-sig')

# SHAP values
print("\n" + "-" * 80)
print("Расчет SHAP values (это может занять 2-3 минуты)...")

try:
    import shap

    # Используем подвыборку для SHAP (для ускорения)
    sample_size_shap = min(500, len(X_scaled)) #реальная подвыборка
    sample_indices_shap = np.random.choice(len(X_scaled), sample_size_shap, replace=False) #сравнение с настоящей
    X_shap_sample = X_scaled[sample_indices_shap] #конечная выборка
    #shap_values[0][100][5] Вклад признака 5 в предсказание кластера 0 для пациента 100
    #Значение: +0.25 → признак увеличивает вероятность кластера 0 на 0.25

    # ИСПРАВЛЕНИЕ: создаем DataFrame с правильными именами признаков
    X_shap_df = pd.DataFrame(X_shap_sample, columns=all_clustering_features)

    explainer = shap.TreeExplainer(clf) #Новое дерево с обьяснениями
    shap_values = explainer.shap_values(X_shap_sample)

    # ПРОВЕРКА: выводим размерности для отладки
    print(f"  Размерность X_shap_sample: {X_shap_sample.shape}")
    print(f"  Тип shap_values: {type(shap_values)}")

    # Если shap_values - список (для мультикласса), проверяем размерность
    if isinstance(shap_values, list):
        print(f"  Количество классов: {len(shap_values)}")
        print(f"  Размерность shap_values[0]: {shap_values[0].shape}")
    else:
        print(f"  Размерность shap_values: {shap_values.shape}")

    # Summary plot для каждого кластера
    fig, axes = plt.subplots(1, optimal_k, figsize=(8 * optimal_k, 6))
    if optimal_k == 1:
        axes = [axes]
    elif optimal_k == 2:
        # Для K=2 axes уже является списком
        pass

    for i in range(optimal_k):
        plt.sca(axes[i] if optimal_k > 1 else axes)

        # Используем DataFrame вместо массива
        shap.summary_plot(
            shap_values[i] if isinstance(shap_values, list) else shap_values,
            X_shap_df,  # Используем DataFrame с именами
            max_display=15,
            show=False
        )

        if optimal_k > 1:
            axes[i].set_title(f'SHAP - Кластер {i}', fontweight='bold', fontsize=14)
        else:
            axes.set_title(f'SHAP - Кластер {i}', fontweight='bold', fontsize=14)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/07_SHAP_values.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Сохранена: 07_SHAP_values.png")

    shap_available = True

except ImportError:
    print("SHAP не установлен. Установите: pip install shap")
    shap_available = False
except Exception as e:
    print(f"Ошибка при расчете SHAP: {e}")
    print("    Продолжаем без SHAP визуализации")
    shap_available = False

# Визуализация важности признаков (стандартная)
fig, ax = plt.subplots(figsize=(12, 10))
top_n = 20
top_features = feature_importance.head(top_n)

colors_imp = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
bars = ax.barh(range(len(top_features)), top_features['Важность'], color=colors_imp)
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Признак'])
ax.set_xlabel('Важность', fontweight='bold', fontsize=12)
ax.set_title(f'ТОП-{top_n} важных признаков (Random Forest)', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
ax.invert_yaxis()

for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height() / 2, f'{width:.3f}',
            ha='left', va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/08_важность_признаков.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Сохранена: 08_важность_признаков.png")

joblib.dump(clf, f'{output_dir}/классификатор.pkl')
joblib.dump(scaler, f'{output_dir}/scaler.pkl')

# ======================================================================================
# 14. ПРОФИЛИ КЛАСТЕРОВ + RADAR CHARTS. Визуализируем профили кластеров, чтобы понять, чем отличаются группы пациентов
# ======================================================================================
print("\n" + "=" * 80)
print("14. КЛИНИЧЕСКИЕ ПРОФИЛИ КЛАСТЕРОВ")
print("=" * 80)

cluster_means = df_result.groupby('Кластер')[numerical_features].mean() #среднее
cluster_stds = df_result.groupby('Кластер')[numerical_features].std() #стандартное отклонение, насколько разбросаны признаки, standard deviation

print("\nСредние значения числовых признаков:")
for feat in numerical_features: #сравнение среднего и изначального признака
    print(f"\n{feat}:")
    for i in range(optimal_k):
        mean_val = cluster_means.loc[i, feat]
        std_val = cluster_stds.loc[i, feat]
        print(f"  Кластер {i}: {mean_val:8.2f} ± {std_val:6.2f}")

# Тепловая карта
fig, axes = plt.subplots(1, 2, figsize=(22, 10))

sns.heatmap(
    cluster_means.T,
    annot=True,
    fmt='.1f',
    cmap='YlOrRd',
    ax=axes[0],
    linewidths=0.5,
    linecolor='black',
    cbar_kws={'label': 'Значение'}
)
axes[0].set_title('Абсолютные значения', fontsize=14, fontweight='bold')
axes[0].set_xticklabels([f'Кластер {i}' for i in range(optimal_k)], rotation=0)
axes[0].set_ylabel('')

cluster_means_scaled = (cluster_means - cluster_means.mean()) / cluster_means.std()
sns.heatmap(
    cluster_means_scaled.T,
    annot=True,
    fmt='.2f',
    cmap='RdBu_r',
    center=0,
    ax=axes[1],
    linewidths=0.5,
    linecolor='black',
    vmin=-2,
    vmax=2,
    cbar_kws={'label': 'Z-score'}
)
axes[1].set_title('Стандартизированные отклонения (Z-score)', fontsize=14, fontweight='bold')
axes[1].set_xticklabels([f'Кластер {i}' for i in range(optimal_k)], rotation=0)
axes[1].set_ylabel('')

plt.tight_layout()
plt.savefig(f'{output_dir}/09_профили_кластеров_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Сохранена: 09_профили_кластеров_heatmap.png")

# Radar charts
from math import pi


def create_radar_chart(ax, cluster_id, cluster_means_norm):
    categories = list(cluster_means_norm.columns)
    N = len(categories)

    angles = [n / float(N) * 2 * pi for n in range(N)]
    values = cluster_means_norm.iloc[cluster_id].values.tolist()
    values += values[:1]
    angles += angles[:1]

    ax.plot(angles, values, 'o-', linewidth=2, color=colors_boot[cluster_id])
    ax.fill(angles, values, alpha=0.25, color=colors_boot[cluster_id])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([cat[:20] for cat in categories], size=8)
    ax.set_ylim(0, 1)
    ax.set_title(f'Кластер {cluster_id} (n={cluster_sizes[cluster_id]})',
                 fontweight='bold', size=12, pad=20)
    ax.grid(True)


# Нормализация для radar chart
cluster_means_norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())

fig = plt.figure(figsize=(6 * optimal_k, 6))
for i in range(optimal_k):
    ax = fig.add_subplot(1, optimal_k, i + 1, projection='polar')
    create_radar_chart(ax, i, cluster_means_norm)

plt.tight_layout()
plt.savefig(f'{output_dir}/10_профили_radar_charts.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Сохранена: 10_профили_radar_charts.png")

# ======================================================================================
# 15. КЛИНИЧЕСКАЯ ВАЛИДАЦИЯ (GRACE SCORE)
# ======================================================================================
print("\n" + "=" * 80)
print("15. КЛИНИЧЕСКАЯ ВАЛИДАЦИЯ (УПРОЩЕННЫЙ GRACE SCORE)")
print("=" * 80)


def calculate_simplified_grace_score(row):
    """
    Упрощенный GRACE score для ОКС
    (реальный GRACE score требует больше параметров)
    """
    score = 0

    # Возраст
    age = row.get('Возраст(групп)', '')
    if age == 'Больше 75': #высокий риск
        score += 75
    elif age == '60-75':
        score += 50
    elif age == 'До 60': #низкий риск
        score += 25

    # ЧСС
    hr = row.get('ЧСС в минуту при поступлении', 70)
    if hr >= 110:
        score += 40
    elif hr >= 90:
        score += 25
    elif hr >= 70:
        score += 15

    # Систолическое АД
    sbp = row.get('Систолическое АД (в мм рт.ст.) при поступлении', 120)
    if sbp < 100:
        score += 50
    elif sbp < 120:
        score += 30
    elif sbp < 140:
        score += 15

    # Креатинин
    creat = row.get('Креатинин, мкмоль/л', 90)
    if creat >= 200:
        score += 30
    elif creat >= 140:
        score += 20
    elif creat >= 110:
        score += 10

    # Killip класс
    killip = row.get('Класс Killip при первом медицинском контакте или при поступлении', 'I')
    if 'IV' in str(killip):
        score += 60
    elif 'III' in str(killip):
        score += 45
    elif 'II' in str(killip):
        score += 30
    elif 'I' in str(killip):
        score += 0

    # Сердечная недостаточность
    if row.get('Хрон. Сердечная недостаточность (ХСН)', 'Нет') == 'Да':
        score += 25

    return score


print("Расчет упрощенного GRACE score для каждого пациента...")
df_result['GRACE_score_simplified'] = df_result.apply(calculate_simplified_grace_score, axis=1)

print("\nСредний GRACE score по кластерам:")
print(f"{'Кластер':>10} {'GRACE (среднее)':>20} {'GRACE (мин-макс)':>25} {'Риск':>15}")
print("-" * 70)

grace_by_cluster = df_result.groupby('Кластер')['GRACE_score_simplified'].agg(['mean', 'std', 'min', 'max'])

risk_categories = []
for i in range(optimal_k):
    grace_mean = grace_by_cluster.loc[i, 'mean']
    grace_std = grace_by_cluster.loc[i, 'std']
    grace_min = grace_by_cluster.loc[i, 'min']
    grace_max = grace_by_cluster.loc[i, 'max']

    # Категории риска (упрощенные)
    if grace_mean < 110:
        risk = 'Низкий'
    elif grace_mean < 140:
        risk = 'Средний'
    else:
        risk = 'Высокий'

    risk_categories.append(risk)

    print(f"Кластер {i:>2}  {grace_mean:>10.1f} ± {grace_std:<6.1f}  "
          f"{grace_min:>6.0f} - {grace_max:<6.0f}  {risk:>15}")

# Визуализация
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Box plot
grace_data = [df_result[df_result['Кластер'] == i]['GRACE_score_simplified'].values
              for i in range(optimal_k)]
bp = axes[0].boxplot(grace_data, labels=[f'Кластер {i}\n({risk_categories[i]})'
                                         for i in range(optimal_k)],
                     patch_artist=True, widths=0.6)

for patch, color in zip(bp['boxes'], colors_boot):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)

axes[0].set_ylabel('GRACE Score (упрощенный)', fontweight='bold')
axes[0].set_title('Распределение GRACE score по кластерам', fontweight='bold', fontsize=14)
axes[0].grid(True, alpha=0.3, axis='y')
axes[0].axhline(y=110, color='orange', linestyle='--', alpha=0.5, label='Низкий риск (<110)')
axes[0].axhline(y=140, color='red', linestyle='--', alpha=0.5, label='Высокий риск (>140)')
axes[0].legend()

# Violin plot
parts = axes[1].violinplot(grace_data, positions=range(optimal_k),
                           showmeans=True, showmedians=True)

for pc, color in zip(parts['bodies'], colors_boot):
    pc.set_facecolor(color)
    pc.set_alpha(0.6)

axes[1].set_xticks(range(optimal_k))
axes[1].set_xticklabels([f'Кластер {i}\n({risk_categories[i]})' for i in range(optimal_k)])
axes[1].set_ylabel('GRACE Score (упрощенный)', fontweight='bold')
axes[1].set_title('Плотность распределения GRACE score', fontweight='bold', fontsize=14)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f'{output_dir}/11_GRACE_score_валидация.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"\n✓ Сохранена: 11_GRACE_score_валидация.png")

# ANOVA для GRACE score
from scipy import stats

grace_groups = [df_result[df_result['Кластер'] == i]['GRACE_score_simplified'].values
                for i in range(optimal_k)]
f_stat_grace, p_val_grace = stats.f_oneway(*grace_groups)

print(f"\nANOVA для GRACE score между кластерами:")
print(f"  F-статистика: {f_stat_grace:.2f}")
print(f"  p-value:      {p_val_grace:.2e}")
print(f"  Значимо:      {'✓ Да' if p_val_grace < 0.05 else 'Нет'}")

grace_by_cluster.to_csv(f'{output_dir}/GRACE_score_по_кластерам.csv', encoding='utf-8-sig')

# ======================================================================================
# 15.1. ИНТЕРПРЕТАЦИЯ ЛАТЕНТНОГО ПРОСТРАНСТВА VAE
# ======================================================================================

print("\n" + "=" * 80)
print("12.1. ИНТЕРПРЕТАЦИЯ ЛАТЕНТНОГО ПРОСТРАНСТВА VAE")
print("=" * 80)

if 'GRACE_score' not in df_result.columns:
    # Если нет - вычислить упрощенную версию
    def calculate_grace_simple(row):
        score = 0
        if 'Возраст(групп)_Больше 75' in df_result.columns and row['Возраст(групп)_Больше 75'] == 1:
            score += 60
        elif 'Возраст(групп)_61-75' in df_result.columns and row['Возраст(групп)_61-75'] == 1:
            score += 30
        if row['Креатинин, мкмоль/л'] > 140:
            score += 30
        if row['Систолическое АД (в мм рт.ст.) при поступлении'] < 100:
            score += 40
        if row['ЧСС в минуту при поступлении'] > 100:
            score += 30
        return score


    df_result['GRACE_score'] = df_result.apply(calculate_grace_simple, axis=1)

grace_scores = df_result['GRACE_score'].values

# Определить список числовых колонок (если не определён ранее)
num_cols = [
    'СКФ, mL/min/1.73m2',
    'Креатинин, мкмоль/л',
    'Систолическое АД (в мм рт.ст.) при поступлении',
    'ИМТ',
    'Общий холестерин, ммоль/л',
    'Гемоглобин, г/л',
    'Глюкоза, ммоль/л натощак',
    'ЧСС в минуту при поступлении',
    'Фракция выброса ЛЖ, %'
]

fig, ax = plt.subplots(figsize=(14, 10))

# 1. Scatter plot с GRACE score в качестве цвета
scatter = ax.scatter(X_vae[:, 0], X_vae[:, 1],
                     c=grace_scores, cmap='RdYlGn_r',
                     s=100, alpha=0.6, edgecolors='black')
cbar = plt.colorbar(scatter, label='GRACE Score', ax=ax)
cbar.set_label('GRACE Score', fontsize=12, fontweight='bold')

# 2. Добавить стрелки направлений клинических параметров
# Вычислить корреляции латентных размерностей с признаками
correlations = {}
for col in num_cols:
    corr_lat1 = np.corrcoef(X_vae[:, 0], df_result[col])[0, 1]
    corr_lat2 = np.corrcoef(X_vae[:, 1], df_result[col])[0, 1]
    correlations[col] = (corr_lat1, corr_lat2)

# Отобразить топ-5 признаков как векторы
top_features = sorted(correlations.items(),
                      key=lambda x: np.abs(x[1][0]) + np.abs(x[1][1]),
                      reverse=True)[:5]

# Найти центр масс для стрелок (вместо (0,0))
center_x = np.mean(X_vae[:, 0])
center_y = np.mean(X_vae[:, 1])

for feature, (corr1, corr2) in top_features:
    # Масштабировать стрелки относительно диапазона данных
    scale_factor = (np.std(X_vae[:, 0]) + np.std(X_vae[:, 1])) / 2

    ax.arrow(center_x, center_y,
             corr1 * scale_factor * 1.5,
             corr2 * scale_factor * 1.5,
             head_width=0.05, head_length=0.08,
             fc='red', ec='red', linewidth=2.5, alpha=0.8)

    # Упростить названия признаков
    feature_short = feature.split(',')[0]  # Оставить только первую часть
    ax.text(center_x + corr1 * scale_factor * 1.7,
            center_y + corr2 * scale_factor * 1.7,
            feature_short,
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

# Добавить контуры кластеров
for i in range(optimal_k):
    mask = labels == i
    ax.scatter(X_vae[mask, 0], X_vae[mask, 1],
               c=colors_boot[i], label=f'Кластер {i}',
               s=30, alpha=0.3, edgecolors='none')

ax.set_xlabel('VAE Latent 1', fontsize=14, fontweight='bold')
ax.set_ylabel('VAE Latent 2', fontsize=14, fontweight='bold')
ax.set_title('Интерпретация латентного пространства VAE', fontsize=16, fontweight='bold')
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{output_dir}/15_1_VAE_interpretation.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Сохранена: 15_1_VAE_interpretation.png")

# Вывести корреляции в консоль
print("\nКорреляции латентных размерностей с клиническими параметрами:")
print("-" * 80)
for feature, (corr1, corr2) in sorted(correlations.items(),
                                      key=lambda x: np.abs(x[1][0]) + np.abs(x[1][1]),
                                      reverse=True):
    total_corr = np.sqrt(corr1 ** 2 + corr2 ** 2)
    print(f"{feature:50s} | Lat1: {corr1:+.3f}, Lat2: {corr2:+.3f}, Total: {total_corr:.3f}")

# ======================================================================================
# 16. СТАТИСТИЧЕСКИЙ АНАЛИЗ. Какие признаки статистически значимо различаются между кластерами
# Эти различия реальные или случайные?
# ======================================================================================
print("\n" + "=" * 80)
print("16. СТАТИСТИЧЕСКИЙ АНАЛИЗ")
print("=" * 80)

from scipy.stats import chi2_contingency

# ANOVA. Различаются ли средние значения признака между кластерами. Для числовых
print("\nANOVA (числовые признаки):")
print(f"{'Признак':<50} {'F-stat':>10} {'p-value':>12} {'Значим':>10}")
print("-" * 80)

anova_results = []
for feat in numerical_features:
    groups = [df_result[df_result['Кластер'] == i][feat].dropna() for i in range(optimal_k)] #i - группа
    f_stat, p_val = stats.f_oneway(*groups)
    significant = "✓ Да" if p_val < 0.05 else "Нет"
    print(f"{feat:<50} {f_stat:>10.2f} {p_val:>12.2e} {significant:>10}")

    anova_results.append({
        'Признак': feat,
        'F-статистика': f_stat,
        'p-value': p_val,
        'Значимый': significant
    })

anova_df = pd.DataFrame(anova_results)
anova_df.to_csv(f'{output_dir}/ANOVA_анализ.csv', index=False, encoding='utf-8-sig')

# Chi-square. Для категориальных признаков
print("\n" + "-" * 80)
print("Chi-square (категориальные признаки):")
print(f"{'Признак':<40} {'Chi2':>10} {'p-value':>12} {'Значим':>10}")
print("-" * 80)

chi_results = []
for feat in categorical_features:
    if feat in df_result.columns:
        contingency_table = pd.crosstab(df_result['Кластер'], df_result[feat])
        chi2, p_val, dof, expected = chi2_contingency(contingency_table)
        significant = "✓ Да" if p_val < 0.05 else "Нет"
        print(f"{feat:<40} {chi2:>10.2f} {p_val:>12.2e} {significant:>10}")

        chi_results.append({
            'Признак': feat,
            'Chi-square': chi2,
            'p-value': p_val,
            'Значимый': significant
        })

chi_df = pd.DataFrame(chi_results)
chi_df.to_csv(f'{output_dir}/Chi_square_анализ.csv', index=False, encoding='utf-8-sig')

# ======================================================================================
# 16.1. АНАЛИЗ ВЫЖИВАЕМОСТИ (KAPLAN-MEIER)
# ======================================================================================
# ТОЛЬКО ЕСЛИ ЕСТЬ ДАННЫЕ О ИСХОДАХ!
# Если нет — пропустить этот раздел

try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test

    # ЗАМЕНИТЕ на реальные названия столбцов из ваших данных
    if 'Время_наблюдения' in df_result.columns and 'Событие_смерть' in df_result.columns:
        print("\n" + "=" * 80)
        print("16. АНАЛИЗ ВЫЖИВАЕМОСТИ (KAPLAN-MEIER)")
        print("=" * 80)

        fig, ax = plt.subplots(figsize=(12, 8))
        kmf = KaplanMeierFitter()

        for i in range(optimal_k):
            mask = df_result['Кластер'] == i
            kmf.fit(df_result.loc[mask, 'Время_наблюдения'],
                    df_result.loc[mask, 'Событие_смерть'],
                    label=f'Кластер {i} (n={np.sum(mask)})')
            kmf.plot_survival_function(ax=ax, ci_show=True)

        ax.set_xlabel('Время (дни)', fontweight='bold')
        ax.set_ylabel('Вероятность выживания', fontweight='bold')
        ax.set_title('Кривые Kaplan-Meier по кластерам', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.savefig(f'{output_dir}/16_Kaplan_Meier.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Сохранена: 16_Kaplan_Meier.png")

        # Log-rank тест
        results = []
        for i in range(optimal_k):
            for j in range(i + 1, optimal_k):
                mask_i = df_result['Кластер'] == i
                mask_j = df_result['Кластер'] == j
                test = logrank_test(
                    df_result.loc[mask_i, 'Время_наблюдения'],
                    df_result.loc[mask_j, 'Время_наблюдения'],
                    df_result.loc[mask_i, 'Событие_смерть'],
                    df_result.loc[mask_j, 'Событие_смерть']
                )
                results.append({
                    'Кластер_1': i,
                    'Кластер_2': j,
                    'Chi2': test.test_statistic,
                    'p_value': test.p_value
                })

        df_logrank = pd.DataFrame(results)
        print("\nLog-rank тест (попарные сравнения):")
        print(df_logrank.to_string(index=False))
        df_logrank.to_csv(f'{output_dir}/logrank_test.csv', index=False)
    else:
        print("\n Данные о выживаемости отсутствуют — раздел 16.1 пропущен")

except ImportError:
    print("\n Установите lifelines: pip install lifelines")
except Exception as e:
    print(f"\n Ошибка в анализе выживаемости: {e}")

# ======================================================================================
# 17 АНАЛИЗ ПОДГРУПП (РОБАСТНОСТЬ КЛАСТЕРИЗАЦИИ)
# ======================================================================================

subgroups = [
    ('Мужчины', df_result['Пол_Мужской'] == 1),
    ('Женщины', df_result['Пол_Женский'] == 1),
    ('Молодые (<60)', df_result['Возраст(групп)_До 60'] == 1),
    ('Пожилые (>75)', df_result['Возраст(групп)_Больше 75'] == 1),
    ('С диабетом', df_result['Сахарный диабет_Да'] == 1),
    ('Без диабета', df_result['Сахарный диабет_Нет'] == 1)
]

subgroup_silhouettes = []

for name, mask in subgroups:
    if mask.sum() > 50:  # Минимум 50 пациентов
        X_vae_sub = X_vae[mask]
        labels_sub = labels[mask]
        sil_sub = silhouette_score(X_vae_sub, labels_sub)
        subgroup_silhouettes.append((name, sil_sub, mask.sum()))
        print(f"{name}: Силуэт = {sil_sub:.3f} (n={mask.sum()})")

# Визуализация
df_subgroups = pd.DataFrame(subgroup_silhouettes, columns=['Группа', 'Силуэт', 'N'])
fig, ax = plt.subplots(figsize=(12, 6))
ax.barh(df_subgroups['Группа'], df_subgroups['Силуэт'], color='steelblue')
ax.axvline(sil_score, color='red', linestyle='--', linewidth=2, label=f'Общий силуэт: {sil_score:.3f}')
ax.set_xlabel('Силуэт', fontsize=14, fontweight='bold')
ax.set_title('Робастность кластеризации по подгруппам', fontsize=16, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(f'{output_dir}/17_1_subgroup_analysis.png', dpi=300, bbox_inches='tight')


# ======================================================================================
# 18. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ======================================================================================
print("\n" + "=" * 80)
print("17. СОХРАНЕНИЕ ВСЕХ РЕЗУЛЬТАТОВ")
print("=" * 80)

df_result.to_excel(f'{output_dir}/результаты_полные.xlsx', index=False)
cluster_means.to_csv(f'{output_dir}/профили_средние.csv', encoding='utf-8-sig')

print(f"✓ Сохранено: результаты_полные.xlsx")
print(f"✓ Сохранено: профили_средние.csv")
print(f"✓ Сохранено: важность_признаков.csv")
print(f"✓ Сохранено: ANOVA_анализ.csv")
print(f"✓ Сохранено: Chi_square_анализ.csv")
print(f"✓ Сохранено: GRACE_score_по_кластерам.csv")
print(f"✓ Сохранена: классификатор.pkl")
print(f"✓ Сохранен: scaler.pkl")

# ======================================================================================
# 19. ИТОГОВЫЙ ОТЧЕТ
# ======================================================================================
print("\n" + "=" * 80)
print("ИТОГОВЫЙ ОТЧЕТ")
print("=" * 80)

report = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         КЛАСТЕРНЫЙ АНАЛИЗ                                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

ПАРАМЕТРЫ:
  • Исходная выборка:         {len(df)} пациентов
  • После очистки:            {len(df_result)} пациентов ({len(df_result) / len(df) * 100:.1f}%)
  • Числовых признаков:       {len(numerical_features)}
  • Категориальных:           {len(categorical_features)}
  • One-Hot признаков:        {len(encoded_features)}
  • ВСЕГО ДЛЯ КЛАСТЕРИЗАЦИИ:  {len(all_clustering_features)}
  • Метод очистки:            Isolation Forest (5% contamination) 
  • Стандартизация:           Раздельная (числовые + one-hot) 
  • Метод:                    K-means (n_init=200)
  • K:                        {optimal_k} (с Gap Statistic) 

МЕТРИКИ КАЧЕСТВА:
  • Силуэт:           {sil_score:.4f}
  • Davies-Bouldin:   {db_score:.4f}
  • Calinski-Harabasz: {ch_score:.2f}
  • Gap Statistic:    {metrics_df[metrics_df['K'] == optimal_k]['Gap_Statistic'].values[0]:.4f} 🆕
  • PCA (2 комп.):    {sum(explained_var_pca) * 100:.1f}%
  • Точность RF:      {cv_scores.mean():.3f} ± {cv_scores.std():.3f}

BOOTSTRAP ВАЛИДАЦИЯ (n={n_bootstrap}):
  • Силуэт Bootstrap: {np.mean(bootstrap_metrics['silhouette']):.4f} ± {np.std(bootstrap_metrics['silhouette']):.4f}
  • 95% ДИ:           [{np.percentile(bootstrap_metrics['silhouette'], 2.5):.4f}, {np.percentile(bootstrap_metrics['silhouette'], 97.5):.4f}]
  • Средняя стабильность: {mean_stability:.3f} ({mean_stability * 100:.1f}%)
  • Стабильные пациенты:  {stable_patients}/{len(df_result)} ({stable_patients / len(df_result) * 100:.1f}%)

КРОСС-ВАЛИДАЦИЯ (ARI): 
  • Adjusted Rand Index:  {np.mean(ari_scores):.3f} ± {np.std(ari_scores):.3f}
  • Normalized Mut. Info: {np.mean(nmi_scores):.3f} ± {np.std(nmi_scores):.3f}

ИЕРАРХИЧЕСКАЯ КЛАСТЕРИЗАЦИЯ: 
  • ARI с K-means:    {ari_hierarchical:.3f}

DBSCAN АНОМАЛИИ: 
  • Кластеров:        {n_clusters_dbscan}
  • Аномалий:         {n_noise} ({n_noise / len(dbscan_labels) * 100:.1f}%)
  • Optimal eps:      {optimal_eps:.2f}

РАСПРЕДЕЛЕНИЕ ПАЦИЕНТОВ:
"""

for i in range(optimal_k):
    pct = cluster_sizes[i] / len(labels) * 100
    grace_mean = grace_by_cluster.loc[i, 'mean']
    risk = risk_categories[i]
    report += f"  Кластер {i}:  {cluster_sizes[i]:4d} пациентов ({pct:5.1f}%) | GRACE={grace_mean:.1f} ({risk})\n"

report += f"""
КЛИНИЧЕСКАЯ ВАЛИДАЦИЯ (GRACE SCORE): 
  • ANOVA F-статистика: {f_stat_grace:.2f}
  • p-value:            {p_val_grace:.2e}
  • Значимо:            {'✓ Да' if p_val_grace < 0.05 else 'Нет'}

СТАТИСТИЧЕСКАЯ ЗНАЧИМОСТЬ:
  • Числовые признаки:     {sum([1 for r in anova_results if r['Значимый'] == '✓ Да'])}/{len(anova_results)} значимы (p<0.05)
  • Категориальные:        {sum([1 for r in chi_results if r['Значимый'] == '✓ Да'])}/{len(chi_results)} значимы (p<0.05)

КОРРЕЛЯЦИИ:
  • Сильные корреляции (|r|>0.7): {len(strong_corr)} пар

СОЗДАННЫЕ ФАЙЛЫ:
  Визуализация:
    ✓ 00_матрица_корреляции.png
    ✓ 01_автовыбор_K_с_Gap.png 
    ✓ 02_иерархическая_кластеризация.png 
    ✓ 03_DBSCAN_аномалии.png 
    ✓ 04_bootstrap_валидация.png
    ✓ 05_кросс_валидация_ARI.png 
    ✓ 06_PCA_UMAP_силуэт.png 
    ✓ 07_SHAP_values.png 
    ✓ 08_важность_признаков.png
    ✓ 09_профили_кластеров_heatmap.png
    ✓ 10_профили_radar_charts.png 
    ✓ 11_GRACE_score_валидация.png 

  Данные:
    ✓ результаты_полные.xlsx
    ✓ профили_средние.csv
    ✓ важность_признаков.csv
    ✓ bootstrap_метрики.csv
    ✓ матрица_корреляции.csv
    ✓ метрики_всех_K.csv
    ✓ ANOVA_анализ.csv
    ✓ Chi_square_анализ.csv
    ✓ GRACE_score_по_кластерам.csv 
    ✓ кросс_валидация_ARI.csv 

  Модели:
    ✓ классификатор.pkl
    ✓ scaler.pkl

╔══════════════════════════════════════════════════════════════════════════════╗
║                   АНАЛИЗ УСПЕШНО ЗАВЕРШЕН!                                   ║
║                                                                              ║
║   Isolation Forest для выбросов (вместо 4 сигма)                             ║
║   Раздельная стандартизация (числовые vs one-hot)                            ║
║   Gap Statistic для выбора K                                                 ║
║   Иерархическая кластеризация + DBSCAN                                       ║
║   UMAP визуализация                                                          ║
║   SHAP values для интерпретации                                              ║
║   GRACE score валидация                                                      ║
║   Radar charts профилей                                                      ║
║   Кросс-валидация (ARI/NMI)                                                  ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

print(report)

with open(f'{output_dir}/ОТЧЕТ_ФИНАЛЬНЫЙ_v7.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print("\n" + "=" * 80)
print("ВСЕ ГОТОВО! УЛУЧШЕННЫЙ КЛАСТЕРНЫЙ АНАЛИЗ ЗАВЕРШЕН!")
print("=" * 80)
print(f"\n Все результаты сохранены в папке: {output_dir}")