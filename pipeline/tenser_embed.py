import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import essentia
import numpy as np
import essentia.standard as es
from config.config import *


def get_combined_vector(audio_path: str) -> np.ndarray:
    embedding_model_path: str = "models/discogs-effnet-bs64-1.pb"
    tag_model_path: str = "models/mtg_jamendo_moodtheme-discogs-effnet-1.pb"

    audio = es.MonoLoader(filename=audio_path, sampleRate=sample_rate)()

    embedding_model = es.TensorflowPredictEffnetDiscogs(
        graphFilename=embedding_model_path, output="PartitionedCall:1"
    )

    frame_embeddings = embedding_model(audio)
    embedding = np.mean(frame_embeddings, axis=0)

    tag_model = es.TensorflowPredict2D(
        graphFilename=tag_model_path, input="model/Placeholder", output="model/Sigmoid"
    )
    frame_tag_scores = tag_model(frame_embeddings)
    tag_scores = np.mean(frame_tag_scores, axis=0)

    combined = np.concatenate(
        [
            embedding * embedding_weight,
            tag_scores * tag_weight,
        ]
    )

    return combined


if __name__ == "__main__":
    vector = get_combined_vector("../songs/0.mp3")
    print(vector)
    print(len(vector))
