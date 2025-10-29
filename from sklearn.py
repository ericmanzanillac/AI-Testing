from sklearn.cluster import KMeans
import numpy as np

# Crear datos de ejemplo
data = np.array([[1, 2], [1, 4], [1, 0], [4, 2], [4, 4], [4, 0]])
kmeans = KMeans(n_clusters=2, random_state=42).fit(data)

print(f"Etiquetas asignadas por K-Means: {kmeans.labels_}")