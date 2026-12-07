import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

os.makedirs("results", exist_ok=True)

# B1
wine = load_wine(as_frame=True)
X, cultivar = wine.data, wine.target
print(wine.DESCR)
print("\n--- B1: DATA DESCRIPTION ---")
print(X.describe())

# B2
pca_raw = PCA().fit(X)
raw_loadings = pd.Series(pca_raw.components_[0], index=X.columns)
print("\n--- B2: RAW PCA ---")
print("Explained variance ratios:", pca_raw.explained_variance_ratio_)
print("PC1 variance:", pca_raw.explained_variance_ratio_[0])
print("PC1 loadings:\n", raw_loadings.reindex(raw_loadings.abs().sort_values(ascending=False).index))

# B3
scaler = StandardScaler()
Z = scaler.fit_transform(X)
pca = PCA().fit(Z)
ratios = pca.explained_variance_ratio_
cumulative = np.cumsum(ratios)
print("\n--- B3: SCALED PCA ---")
print("Scaled means:", Z.mean(axis=0))
print("Scaled standard deviations:", Z.std(axis=0))
print("Explained variance ratios:", ratios)
print("Cumulative variance:", cumulative)
print("Components for 90%:", np.argmax(cumulative >= 0.90) + 1)
print("PC1-PC2 variance:", cumulative[1])

for i in range(2):
    loadings = pd.Series(pca.components_[i], index=X.columns)
    print(f"\nPC{i + 1} loadings:\n",
          loadings.reindex(loadings.abs().sort_values(ascending=False).index))

plt.figure(figsize=(8, 5))
components = np.arange(1, len(ratios) + 1)
plt.bar(components, ratios, label="Explained variance")
plt.plot(components, cumulative, marker="o", label="Cumulative variance")
plt.axhline(0.9, linestyle="--", label="90%")
plt.xlabel("Principal component")
plt.ylabel("Variance ratio")
plt.title("Scree plot")
plt.xticks(components)
plt.legend()
plt.tight_layout()
plt.savefig("results/B3_scree.png")
plt.show()

scores = pca.transform(Z)
plt.figure(figsize=(8, 5))
plt.scatter(scores[:, 0], scores[:, 1])
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Wines on PC1-PC2 (unlabelled)")
plt.tight_layout()
plt.savefig("results/B3_pca_scatter.png")
plt.show()

# B4
inertias = []
print("\n--- B4: K-MEANS, DIFFERENT INITIALISATIONS ---")
for state in range(8):
    model = KMeans(n_clusters=3, init="k-means++", n_init=1,
                   max_iter=300, random_state=state).fit(Z)
    inertias.append(model.inertia_)
    print(f"Random state {state}: inertia = {model.inertia_:.4f}")

k_values, k_inertias = range(1, 11), []
for k in k_values:
    model = KMeans(n_clusters=k, init="k-means++", n_init=10,
                   max_iter=300, random_state=0).fit(Z)
    k_inertias.append(model.inertia_)

print("\nInertia for k=1..10:", k_inertias)
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), k_inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("K-Means elbow method")
plt.xticks(list(k_values))
plt.grid()
plt.tight_layout()
plt.savefig("results/B4_elbow.png")
plt.show()

# B5
chosen_k = 3
km = KMeans(n_clusters=chosen_k, init="k-means++", n_init=10,
            max_iter=300, random_state=0).fit(Z)
labels = km.labels_
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=X.columns)
print("\n--- B5: CLUSTERS ---")
print("Cluster sizes:", np.bincount(labels))
print("Cluster centres in original units:\n", centres)

plt.figure(figsize=(8, 5))
plt.scatter(scores[:, 0], scores[:, 1], c=labels)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Wine clusters on PC1-PC2")
plt.tight_layout()
plt.savefig("results/B5_clusters.png")
plt.show()

# B6
def agreement(true_labels, cluster_labels):
    table = pd.crosstab(true_labels, cluster_labels)
    return table, table.max(axis=0).sum() / len(true_labels)

raw_km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
pca_km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(scores[:, :2])

versions = {
    "Scaled data": labels,
    "Raw data": raw_km.labels_,
    "First 2 PCs": pca_km.labels_
}
agreement_rows = []
print("\n--- B6: CULTIVAR REVEAL ---")
for name, cluster_labels in versions.items():
    table, score = agreement(cultivar, cluster_labels)
    print(f"\n{name} crosstab:\n{table}")
    agreement_rows.append([name, score])

agreement_df = pd.DataFrame(agreement_rows, columns=["K-Means version", "Agreement"])
print("\nAgreement comparison:\n", agreement_df.to_string(index=False))
agreement_df.to_csv("results/B_agreement.csv", index=False)

# BONUS: supervised classification
X_train, X_test, y_train, y_test = train_test_split(
    X, cultivar, test_size=0.25, random_state=42, stratify=cultivar
)

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
knn_pca = make_pipeline(StandardScaler(), PCA(n_components=2),
                         KNeighborsClassifier(5))
knn.fit(X_train, y_train)
knn_pca.fit(X_train, y_train)

print("\n--- BONUS: LABELS ---")
print("KNN test accuracy:", accuracy_score(y_test, knn.predict(X_test)))
print("Scaled PCA + KNN test accuracy:",
      accuracy_score(y_test, knn_pca.predict(X_test)))

print("\nSession B finished. Results saved in the results/ folder.")
