"""Week 3: K-Means clustering and PCA on the Iris dataset."""
import pickle
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUTPUT = Path(__file__).parent / "output"


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUTPUT / name, dpi=150)
    plt.close()


def main():
    OUTPUT.mkdir(exist_ok=True)
    iris = load_iris()
    scaler = StandardScaler()
    X = scaler.fit_transform(iris.data)

    # Elbow method
    ks = range(1, 11)
    inertia = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_ for k in ks]
    plt.plot(ks, inertia, marker="o")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.title("Elbow method")
    save_plot("elbow.png")

    # K-Means with k=3
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    clusters = kmeans.fit_predict(X)
    centers = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_),
                           columns=iris.feature_names)
    print("Cluster centers (cm):")
    print(centers.round(2).to_string())

    # PCA to 2 dimensions
    pca = PCA(n_components=2)
    points = pca.fit_transform(X)
    ratio = pca.explained_variance_ratio_
    print(f"\nExplained variance ratio: {ratio.round(3)}")
    print(f"Total variance kept: {ratio.sum():.1%}")

    # Predicted clusters vs true labels
    species = iris.target_names[iris.target]
    print("\nTrue species vs cluster:")
    print(pd.crosstab(species, clusters, rownames=["species"], colnames=["cluster"]))
    print(f"\nAdjusted Rand Index: {adjusted_rand_score(iris.target, clusters):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(points[:, 0], points[:, 1], c=clusters)
    centres_2d = pca.transform(kmeans.cluster_centers_)
    axes[0].scatter(centres_2d[:, 0], centres_2d[:, 1], c="red", marker="X", s=150)
    axes[0].set_title("K-Means clusters (red X = centers)")
    axes[1].scatter(points[:, 0], points[:, 1], c=iris.target)
    axes[1].set_title("True species")
    for axis in axes:
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")
    save_plot("clusters.png")

    # Save and reload the model with joblib and pickle
    model = make_pipeline(scaler, kmeans)
    joblib.dump(model, OUTPUT / "kmeans.joblib")
    with open(OUTPUT / "kmeans.pkl", "wb") as file:
        pickle.dump(model, file)
    with open(OUTPUT / "kmeans.pkl", "rb") as file:
        from_pickle = pickle.load(file)
    for loaded in (joblib.load(OUTPUT / "kmeans.joblib"), from_pickle):
        assert (loaded.predict(iris.data) == clusters).all()
    print("\nModels saved and reloaded successfully.")


if __name__ == "__main__":
    main()
