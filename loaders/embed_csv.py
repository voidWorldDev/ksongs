from pathlib import Path
import pandas as pd
import pickle


class EmbeddingLoader:
    def __init__(self, folder_path: str):
        dir_path = Path(folder_path)
        dir_path.mkdir(parents=True, exist_ok=True)

        self.csv_path = dir_path / "embed.csv"
        self.embedding_dir = dir_path / "embeddings"
        self.embedding_dir.mkdir(parents=True, exist_ok=True)

        if self.csv_path.exists():
            self.df = pd.read_csv(self.csv_path)

            if "id" not in self.df.columns:
                self.df.insert(0, "id", range(len(self.df)))
                self.commit()

        else:
            self.df = pd.DataFrame(
                columns=[
                    "id",
                    "raw_embedding",
                ]
            )

            self.commit()
            self.df["raw_embedding"] = self.df["raw_embedding"].fillna("").astype(str)
            self.df["pca_embedding"] = self.df["pca_embedding"].fillna("").astype(str)
            print(f"Created: {self.csv_path}")

    def get_raw_embedding(self, i):
        path = self.df.loc[i, "raw_embedding"]
        with open(path, "rb") as f:
            return pickle.load(f)

    def insert_raw_embedding(self, id, raw_embedding):
        embedding_path = self.embedding_dir / f"{id}.pkl"
        with open(embedding_path, "wb") as f:
            pickle.dump(raw_embedding, f)

        existing = self.df.index[self.df["id"] == id].tolist()
        if existing:
            self.df.loc[existing[0], "raw_embedding"] = str(embedding_path)
        else:
            self.df.loc[len(self.df)] = [
                id,
                str(embedding_path),
            ]
        self.commit()

    def get_all_raw_embeddings(self):
        ids = []
        embeddings = []

        for i in range(len(self.df)):
            ids.append(self.df.loc[i, "id"])
            embeddings.append(self.get_raw_embedding(i))

        return ids, embeddings

    def commit(self):
        self.df.to_csv(self.csv_path, index=False)
