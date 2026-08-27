"""
Audio -> Discogs-EffNet embedding + MTG-Jamendo mood/style scores
       -> combined vector

Output:
    1280 dimensions = Discogs-EffNet embedding
    56 dimensions   = MTG-Jamendo mood/theme scores
    -----------------------------------------------
    1336 dimensions = combined vector

GPU:
    ONNX Runtime CUDAExecutionProvider
"""

from pathlib import Path

import numpy as np
import torch
import torchaudio
import onnxruntime as ort

# ============================================================
# Configuration
# ============================================================

EMBEDDING_MODEL_PATH = "models/discogs-effnet-bsdynamic-1.onnx"

TAG_MODEL_PATH = "models/mtg_jamendo_moodtheme-discogs-effnet-1.onnx"

SAMPLE_RATE = 16000

EMBEDDING_WEIGHT = 0.7
TAG_WEIGHT = 0.3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# ONNX Runtime
# ============================================================

providers = ["CPUExecutionProvider"]

if torch.cuda.is_available():
    providers = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


embedding_session = ort.InferenceSession(
    EMBEDDING_MODEL_PATH,
    providers=providers,
)

tag_session = ort.InferenceSession(
    TAG_MODEL_PATH,
    providers=providers,
)


# ============================================================
# Print model information
# ============================================================

print("Device:", DEVICE)
print("ONNX providers:", embedding_session.get_providers())

print(
    "Embedding input:",
    embedding_session.get_inputs()[0].name,
    embedding_session.get_inputs()[0].shape,
)

print(
    "Embedding output:",
    [(x.name, x.shape) for x in embedding_session.get_outputs()],
)

print(
    "Tag input:",
    tag_session.get_inputs()[0].name,
)

print(
    "Tag outputs:",
    [(x.name, x.shape) for x in tag_session.get_outputs()],
)


# ============================================================
# Audio loading
# ============================================================


def load_audio(audio_path: str) -> torch.Tensor:

    waveform, sr = torchaudio.load(audio_path)

    # Convert stereo -> mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            SAMPLE_RATE,
        )

    return waveform.squeeze(0)


# ============================================================
# Mel spectrogram
# ============================================================

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=512,
    hop_length=256,
    win_length=512,
    n_mels=128,
    power=2.0,
)


def audio_to_mel(audio: torch.Tensor) -> torch.Tensor:

    mel = mel_transform(audio)

    # log mel
    mel = torch.log(torch.clamp(mel, min=1e-10))

    return mel


# ============================================================
# Create 128 x 96 patches
# ============================================================


def make_patches(
    mel: torch.Tensor,
    patch_size: int = 96,
    hop_size: int = 62,
) -> torch.Tensor:

    # mel:
    # [128, time]

    if mel.shape[1] < patch_size:

        padding = patch_size - mel.shape[1]

        mel = torch.nn.functional.pad(
            mel,
            (0, padding),
        )

    patches = mel.unfold(
        dimension=1,
        size=patch_size,
        step=hop_size,
    )

    # [128, num_patches, 96]
    patches = patches.permute(1, 0, 2)

    # [num_patches, 128, 96]
    return patches.contiguous()


# ============================================================
# Discogs-EffNet
# ============================================================


def get_frame_embeddings(
    audio_path: str,
) -> np.ndarray:

    audio = load_audio(audio_path)

    mel = audio_to_mel(audio)

    patches = make_patches(mel)

    # torch -> numpy
    patches_np = patches.detach().cpu().numpy().astype(np.float32)

    input_name = embedding_session.get_inputs()[0].name

    # ONNX:
    # [N, 128, 96]
    outputs = embedding_session.run(
        None,
        {
            input_name: patches_np,
        },
    )

    # Output 0 = 400 style predictions
    # Output 1 = 1280-d embedding
    frame_embeddings = outputs[1]

    return frame_embeddings


# ============================================================
# MTG-Jamendo mood/theme
# ============================================================


def get_tag_scores(
    frame_embeddings: np.ndarray,
) -> np.ndarray:

    input_name = tag_session.get_inputs()[0].name

    outputs = tag_session.run(
        None,
        {
            input_name: frame_embeddings.astype(np.float32),
        },
    )

    # Find 56-dimensional output
    tag_scores = None

    for output in outputs:

        if output.shape[-1] == 56:
            tag_scores = output
            break

    if tag_scores is None:
        raise RuntimeError("Could not find 56-dimensional tag output")

    return tag_scores


# ============================================================
# Combined vector
# ============================================================


def get_combined_vector(
    audio_path: str,
) -> np.ndarray:

    # -----------------------------------------
    # 1. EffNet
    # -----------------------------------------

    frame_embeddings = get_frame_embeddings(audio_path)

    # [num_frames, 1280]
    embedding = np.mean(
        frame_embeddings,
        axis=0,
    )

    # -----------------------------------------
    # 2. Mood/theme
    # -----------------------------------------

    frame_tag_scores = get_tag_scores(frame_embeddings)

    # [num_frames, 56]
    tag_scores = np.mean(
        frame_tag_scores,
        axis=0,
    )

    # -----------------------------------------
    # 3. Normalize components
    # -----------------------------------------

    embedding_norm = np.linalg.norm(embedding)

    if embedding_norm > 0:
        embedding = embedding / embedding_norm

    tag_norm = np.linalg.norm(tag_scores)

    if tag_norm > 0:
        tag_scores = tag_scores / tag_norm

    # -----------------------------------------
    # 4. Weight
    # -----------------------------------------

    embedding = embedding * EMBEDDING_WEIGHT

    tag_scores = tag_scores * TAG_WEIGHT

    # -----------------------------------------
    # 5. Concatenate
    # -----------------------------------------

    combined = np.concatenate(
        [
            embedding,
            tag_scores,
        ]
    )

    return combined.astype(np.float32)


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":

    vector = get_combined_vector("songs/0.mp3")

    print()
    print("Vector shape:", vector.shape)
    print("Vector length:", len(vector))
    print("dtype:", vector.dtype)

    print()
    print("First 10 values:")
    print(vector[:10])
