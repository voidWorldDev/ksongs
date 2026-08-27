from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
import numpy as np
import pickle
from pathlib import Path


class KMeansProcessor:
    def __init__(self, path, n_clusters=10, random_state=42):
        self.kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init="auto",
        )
        self.path = str(Path(path).absolute() / Path("k_mean.pkl"))

    def fit(self, data):
        x = np.asarray(data, dtype=np.float32)
        x = normalize(x, norm="l2")

        self.kmeans.fit(x)

        return self

    def transform(self, data):
        x = np.asarray(data, dtype=np.float32)
        x = normalize(x, norm="l2")
        return self.kmeans.transform(x)

    def predict(self, data):
        x = np.asarray(data, dtype=np.float32)
        x = normalize(x, norm="l2")

        return self.kmeans.predict(x)

    def fit_transform(self, data):
        self.fit(data)
        return self.transform(data)

    def save(self):
        with open(self.path, "wb") as f:
            pickle.dump(self.kmeans, f)

    def load(self):
        with open(self.path, "rb") as f:
            self.kmeans = pickle.load(f)
        return self
