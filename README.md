# Week 3 ML Assignments: Clustering and PCA

K-Means and PCA on the Iris dataset (included with scikit-learn).

- Elbow method for choosing K
- K-Means with k=3, cluster centers and cluster plot
- PCA to 2D with explained variance ratio
- Comparison of clusters with true species
- Model saving and loading with joblib and pickle

Only load `.joblib` or `.pkl` files from sources you trust, because loading them can run code.

## How to run
```bash
pip install -r requirements.txt
python main.py
```

## Results
```
Cluster centers (cm):
   sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)
0               5.80              2.67               4.37              1.41
1               5.01              3.43               1.46              0.25
2               6.78              3.10               5.51              1.97

Explained variance ratio: [0.73  0.229]
Total variance kept: 95.8%

True species vs cluster:
cluster      0   1   2
species               
setosa       0  50   0
versicolor  39   0  11
virginica   14   0  36

Adjusted Rand Index: 0.620

Models saved and reloaded successfully.
```

![Elbow](output/elbow.png)
![Clusters](output/clusters.png)
