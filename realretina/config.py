"""
Central paths and device selection.

Every path can be overridden with an environment variable, which keeps the
JupyterHub setup working without edits:

    REALRETINA_ROOT        repo root (default: parent of this file's package)
    REALRETINA_DATA        data directory
    REALRETINA_CHECKPOINTS checkpoint directory
    REALRETINA_OUTPUTS     output directory
    REALRETINA_DEVICE      force "cpu" or "cuda"
"""

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("REALRETINA_ROOT", Path(__file__).resolve().parent.parent))

DATA_DIR = Path(os.environ.get("REALRETINA_DATA", REPO_ROOT / "data"))
CHECKPOINT_DIR = Path(os.environ.get("REALRETINA_CHECKPOINTS", REPO_ROOT / "checkpoints"))
OUTPUT_DIR = Path(os.environ.get("REALRETINA_OUTPUTS", REPO_ROOT / "outputs"))
EXAMPLES_DIR = REPO_ROOT / "examples"

FOUNDATION_CKPT = CHECKPOINT_DIR / "realretina_foundation.pt"
LINEAR_DECODER = CHECKPOINT_DIR / "linear_decoder_weights.npz"
STIMULUS_DECODER = CHECKPOINT_DIR / "realretina_stimulus_decoder.pt"

GOLDIN_H5 = DATA_DIR / "goldin_2022" / "mouse-session-1_structured_data.h5"
GOLDIN_SAMPLE_H5 = DATA_DIR / "goldin_2022_sample_100scenes.h5"

MOSAIC_SIZES = (512, 1024, 2048, 4096)


def mosaic_decoder(neurons):
    return CHECKPOINT_DIR / f"mosaic_{neurons}_decoder_weights.npz"


def resolve_device(requested=None):
    """
    Pick a torch device, degrading to CPU when CUDA is unavailable.

    The original code defaulted several entry points to device="cuda", which
    hard-fails on a CPU-only install. Passing an explicit "cuda" here warns and
    falls back rather than raising.
    """
    import torch

    env = os.environ.get("REALRETINA_DEVICE")
    if env:
        requested = env

    if requested is None:
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[realretina] CUDA unavailable, falling back to CPU.")
        return "cpu"

    return requested


def goldin_h5():
    """
    Full dataset if present, otherwise the 100-scene sample, with a clear
    message when neither exists.
    """
    if GOLDIN_H5.exists():
        return str(GOLDIN_H5)
    if GOLDIN_SAMPLE_H5.exists():
        print(f"[realretina] Full dataset not found; using sample {GOLDIN_SAMPLE_H5.name} "
              "(100 train scenes). Build the full set with scripts/build_goldin_h5.py")
        return str(GOLDIN_SAMPLE_H5)
    raise FileNotFoundError(
        f"No Goldin dataset found at {GOLDIN_H5} or {GOLDIN_SAMPLE_H5}.\n"
        "Build it with:  python scripts/build_goldin_h5.py"
    )


def require_decoder(neurons):
    """
    Resolve a decoder checkpoint, explaining what is missing instead of
    surfacing a bare FileNotFoundError.
    """
    if neurons == 41:
        path = LINEAR_DECODER
    elif neurons in MOSAIC_SIZES:
        path = mosaic_decoder(neurons)
    else:
        raise ValueError(
            f"Unsupported neuron count: {neurons}. Choose from {(41,) + MOSAIC_SIZES}."
        )

    if not path.exists():
        if neurons == 41:
            raise FileNotFoundError(f"Missing {path}")
        raise FileNotFoundError(
            f"Missing {path.name}.\n"
            f"  The mosaic decoders ({', '.join(str(n) for n in MOSAIC_SIZES)} neurons) "
            "are not part of the distribution package and must be obtained separately.\n"
            "  Only --neurons 41 works without them.\n"
            "  Note: the mosaic path does not use the CNN encoder; it builds rates as\n"
            "  ReLU(image @ mosaic_filters.T), a linear projection of the ground truth."
        )
    return str(path)
