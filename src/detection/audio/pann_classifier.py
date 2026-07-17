"""
pann_classifier.py
==================
Stage 5 – Audio Classification via PANNs (CNN14).

Pre-trained Pretrained Audio Neural Networks (PANNs) are loaded from a local
checkpoint and used to produce 527-class AudioSet probability distributions for
every audio chunk.

Model download
--------------
Download the CNN14 checkpoint once and place it at the path you pass to
``PANNClassifier``:

    https://zenodo.org/record/3987831/files/CNN14_16k_mAP%3D0.438.pth

The file is ~319 MB.  The pipeline will tell you exactly where to put it if it
is missing.

Usage::

    from your_pipeline.audio.pann_classifier import PANNClassifier
    clf = PANNClassifier(checkpoint_path="models/CNN14_16k.pth")
    probs = clf.predict_batch(chunks)   # list of {class_name: prob}
"""

from __future__ import annotations

import logging
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# AudioSet class labels (527 classes) – abbreviated list.
# Full list at: https://github.com/qiuqiangkong/audioset_tagging_cnn
# We embed only the classes needed for the decision logic below.
# ──────────────────────────────────────────────────────────────────────────────

# Indices are stable across all PANNs checkpoints.
SPEECH_INDICES: list[int] = [0, 1, 2, 3, 4, 5, 15]   # Speech, Male speech, Female speech, Child speech, Conversation, Narration, Whispering
SINGING_INDICES: list[int] = [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 255] # Singing, Choir, Yodeling, Chant, Mantra, male/female/child/synthetic singing, Rapping, A capella
VOCAL_MUSIC_INDICES: list[int] = [254, 255, 266, 271] # Vocal music, A capella, Song, Lullaby
MUSIC_INDICES: list[int] = [
    137, 138, 216, 217, 219, 227, 230, 233, 234, 237, 239, 240, 
    245, 246, 247, 248, 249, 252, 253, 256, 258, 259, 260, 261, 
    262, 264, 265, 266, 267, 268, 269, 270, 272, 273, 274, 275, 
    276, 277, 278, 279, 280, 281, 282
]

# Full class list path – optional, for human-readable label logging.
_CLASS_LABELS_PATH = Path(__file__).parent / "audioset_labels.csv"


# ──────────────────────────────────────────────────────────────────────────────
# Minimal CNN14 architecture (16 kHz variant)
# Replicated from: https://github.com/qiuqiangkong/audioset_tagging_cnn
# ──────────────────────────────────────────────────────────────────────────────

def _init_bn(bn: nn.BatchNorm2d) -> None:
    nn.init.constant_(bn.weight, 1.0)
    nn.init.constant_(bn.bias, 0.0)


def _init_layer(layer: nn.Linear | nn.Conv2d) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        _init_layer(self.conv1)
        _init_layer(self.conv2)
        _init_bn(self.bn1)
        _init_bn(self.bn2)

    def forward(
        self, x: torch.Tensor, pool_size: tuple[int, int] = (2, 2)
    ) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        x = F.avg_pool2d(x, pool_size)
        return x


class CNN14(nn.Module):
    """CNN14 model – 16 kHz variant, 527 AudioSet classes."""

    def __init__(self, sample_rate: int = 16_000, classes_num: int = 527) -> None:
        super().__init__()
        self.bn0 = nn.BatchNorm2d(64)
        _init_bn(self.bn0)

        self.conv_block1 = _ConvBlock(1, 64)
        self.conv_block2 = _ConvBlock(64, 128)
        self.conv_block3 = _ConvBlock(128, 256)
        self.conv_block4 = _ConvBlock(256, 512)
        self.conv_block5 = _ConvBlock(512, 1024)
        self.conv_block6 = _ConvBlock(1024, 2048)

        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)

        _init_layer(self.fc1)
        _init_layer(self.fc_audioset)

        # Mel-spectrogram frontend
        self._sample_rate = sample_rate
        self._n_mels = 64
        self._hop_length = 160
        self._n_fft = 1024
        self._fmin = 50
        self._fmax = 8000

    def _log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert ``(B, T)`` waveform to log-mel spectrogram ``(B, 1, n_mels, T')``."""
        import torchaudio.transforms as T

        mel_tf = T.MelSpectrogram(
            sample_rate=self._sample_rate,
            n_fft=self._n_fft,
            hop_length=self._hop_length,
            n_mels=self._n_mels,
            f_min=self._fmin,
            f_max=self._fmax,
        ).to(waveform.device)
        mel = mel_tf(waveform)                    # (B, n_mels, T')
        mel = (mel + 1e-8).log()
        mel = mel.unsqueeze(1)                    # (B, 1, n_mels, T')
        mel = mel.permute(0, 1, 3, 2)            # (B, 1, T', n_mels)
        # Batch-norm over freq axis
        mel = mel.transpose(1, 3)                 # (B, n_mels, T', 1)
        mel = self.bn0(mel)
        mel = mel.transpose(1, 3)                 # (B, 1, T', n_mels)
        return mel

    def forward(self, waveform: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return ``{"clipwise_output": (B, 527), "embedding": (B, 2048)}``."""
        x = self._log_mel(waveform)              # (B, 1, T', 64)
        x = self.conv_block1(x, (2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, (2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, (2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, (2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block5(x, (2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block6(x, (1, 1))
        x = F.dropout(x, p=0.2, training=self.training)

        x = x.mean(dim=3)                         # avg over freq
        x1, _ = x.max(dim=2)
        x2 = x.mean(dim=2)
        x = x1 + x2

        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        embedding = F.dropout(x, p=0.5, training=self.training)
        clipwise = torch.sigmoid(self.fc_audioset(embedding))
        return {"clipwise_output": clipwise, "embedding": embedding}


# ──────────────────────────────────────────────────────────────────────────────
# Public class
# ──────────────────────────────────────────────────────────────────────────────

class PANNClassifier:
    """Load a CNN14 checkpoint and run batch inference on audio chunks.

    Parameters
    ----------
    checkpoint_path:
        Path to the ``CNN14_16k_mAP=0.438.pth`` file.
    device:
        ``"cpu"`` or ``"cuda"``.
    batch_size:
        Number of chunks to classify in one forward pass.
    sample_rate:
        Must match the checkpoint (16 000 Hz for the 16 kHz variant).
    """

    CHECKPOINT_URL = (
        "https://zenodo.org/record/3987831/files/CNN14_16k_mAP%3D0.438.pth"
    )

    def __init__(
        self,
        checkpoint_path: str,
        device: str | None = None,
        batch_size: int = 16,
        sample_rate: int = 16_000,
    ) -> None:
        self.checkpoint_path = str(checkpoint_path)
        self.device = _resolve_device(device)
        self.batch_size = batch_size
        self.sample_rate = sample_rate

        self._model = self._load_model()

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self) -> CNN14:
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"PANNs checkpoint not found: {self.checkpoint_path}\n"
                f"Download it from:\n  {self.CHECKPOINT_URL}\n"
                f"and save it to: {self.checkpoint_path}"
            )
        logger.info("Loading CNN14 from %s …", self.checkpoint_path)
        model = CNN14(sample_rate=self.sample_rate)
        state = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        # The official checkpoint wraps weights under "model" key.
        state_dict = state.get("model", state)
        model.load_state_dict(state_dict, strict=False)
        model = model.to(self.device)
        model.eval()
        logger.info("CNN14 loaded on %s.", self.device)
        return model

    # ── Inference ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict_batch(
        self, chunks: list[torch.Tensor]
    ) -> list[dict[str, float]]:
        """Run CNN14 on every chunk and return per-chunk score dicts.

        Parameters
        ----------
        chunks:
            List of ``(1, N)`` float32 tensors at ``self.sample_rate`` Hz.

        Returns
        -------
        list of dict with keys ``"speech_score"``, ``"music_score"``,
        ``"singing_score"``, and ``"raw_probs"`` (numpy array, 527).
        """
        if not chunks:
            return []

        results: list[dict[str, float]] = []

        for batch_start in range(0, len(chunks), self.batch_size):
            batch = chunks[batch_start : batch_start + self.batch_size]
            # Stack → (B, N)
            batch_tensor = torch.cat(batch, dim=0).to(self.device)  # (B, N)

            output = self._model(batch_tensor)
            probs = output["clipwise_output"].cpu().numpy()          # (B, 527)

            for prob in probs:
                results.append(_probs_to_scores(prob))

        logger.debug("PANN scored %d chunks.", len(results))
        return results


# ──────────────────────────────────────────────────────────────────────────────
# Score helpers
# ──────────────────────────────────────────────────────────────────────────────

def _probs_to_scores(prob: np.ndarray) -> dict[str, float]:
    """Aggregate 527-dim probability vector into three interpretable scores."""
    return {
        "speech_score":       float(prob[SPEECH_INDICES].max()),
        "music_score":        float(prob[MUSIC_INDICES].max()),
        "singing_score":      float(prob[SINGING_INDICES].max()),
        "vocal_music_score":  float(prob[VOCAL_MUSIC_INDICES].max()),
        "raw_probs":          prob,          # kept for debugging / logging
    }


def _resolve_device(device: str | None) -> str:
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"
