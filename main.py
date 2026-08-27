from pathlib import Path
import numpy as np

from downloader.youtube import get_playlist_videos, load_music
from loaders.base_csv import DataLoader
from loaders.embed_csv import EmbeddingLoader
from pipeline.tenser_embed import get_combined_vector
from config.config import *
from pipeline.kmean import KMeansProcessor

base_loader = DataLoader(cache_dir)
embed_loader = EmbeddingLoader(cache_dir)

kModel = KMeansProcessor(saved_models)

playlist_videos = get_playlist_videos(playlist_url)
base_loader.insert_multiple_vids(playlist_videos)


for i in base_loader.get_untrue("download"):
    audio_path = f"{songs_dir}/{i}"
    print(f"Downloading song {i}")
    print(f"Output: {audio_path}")

    youtube_id = base_loader.get(i, "youtube_id")
    audio_path = load_music(youtube_id, audio_path)

    if not Path(audio_path).exists():
        print(f"ERROR: Download failed: {audio_path}")
        continue
    base_loader.set(i, "audio_path", audio_path)
    base_loader.mark_true(i, "download")
    print(f"Downloaded: {audio_path}")


for i in range(len(base_loader.df)):
    if base_loader.get(i, "embedded") != True:
        audio_path = base_loader.get(i, "audio_path")

        print()
        print(f"Generating embedding for song {i}")
        print(f"Audio: {audio_path}")

        try:
            vector = get_combined_vector(audio_path)
            print(f"Embedding shape: {vector.shape}")
            print(f"Embedding length: {len(vector)}")
            embed_loader.insert_raw_embedding(i, vector)
            base_loader.mark_true(i, "embedded")
            print(f"Embedding saved for song {i}")

        except Exception as e:
            print(f"ERROR generating embedding for song {i}")
            print(e)
            continue


print()
print("=" * 60)
print("FITTING KMEANS")
print("=" * 60)

ids, embeddings = embed_loader.get_all_raw_embeddings()

if len(embeddings) < kModel.kmeans.n_clusters:
    print(
        f"Not enough embeddings to fit KMeans: "
        f"{len(embeddings)} < {kModel.kmeans.n_clusters}"
    )
else:
    kModel.fit(embeddings)
    kModel.save()

    print(f"KMeans fitted on {len(embeddings)} embeddings")
    print(f"Model saved to: {kModel.path}")


# ============================================================
# 5. PREDICT CLUSTERS
# ============================================================

print()
print("=" * 60)
print("PREDICTING CLUSTERS")
print("=" * 60)

ids, embeddings = embed_loader.get_all_raw_embeddings()

cluster_ids = kModel.predict(embeddings)

for song_id, cluster_id in zip(ids, cluster_ids):

    base_loader.set(
        song_id,
        "cluster_id",
        int(cluster_id),
    )

    base_loader.mark_true(
        song_id,
        "classified",
    )

    print(f"Song {song_id} -> Cluster {cluster_id}")

print("Cluster assignment complete.")
