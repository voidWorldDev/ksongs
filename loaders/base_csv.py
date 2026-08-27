from pathlib import Path
import pandas as pd


class DataLoader:
    def __init__(self, folder_path: str):
        dir_path = Path(folder_path)
        dir_path.mkdir(parents=True, exist_ok=True)

        self.csv_path = dir_path / "base_data.csv"

        if self.csv_path.exists():
            self.df = pd.read_csv(self.csv_path)

            if "id" not in self.df.columns:
                self.df.insert(0, "id", range(len(self.df)))
                self.commit()

        else:
            columns = [
                "id",
                "youtube_id",
                "audio_path",
                "download",
                "embedded",
                "classified",
                "cluster_id",
            ]

            self.df = pd.DataFrame(columns=columns)
            self.commit()

            print(f"Created: {self.csv_path}")

    def insert_multiple_vids(self, vids):
        if not vids:
            return

        # Remove duplicate YouTube IDs
        vids = list(dict.fromkeys(vids))

        # Remove IDs that already exist
        existing = set(self.df["youtube_id"].dropna())
        vids = [vid for vid in vids if vid not in existing]

        if not vids:
            return

        # Generate new IDs
        new_id = 0 if self.df.empty else self.df["id"].max() + 1

        for video_id in vids:
            self.df.loc[len(self.df)] = [
                new_id,
                video_id,
                None,
                False,
                False,
                False,
                None,
            ]

            new_id += 1

        self.commit()

    def get_untrue(self, value):
        return self.df.index[self.df[value] == False].tolist()

    def get(self, i, value):
        return self.df.loc[i, value]

    def mark_true(self, i, value):
        self.df.loc[i, value] = True
        self.commit()

    def set(self, i, value, data):
        self.df.loc[i, value] = data
        self.commit()

    def commit(self):
        self.df.to_csv(self.csv_path, index=False)
