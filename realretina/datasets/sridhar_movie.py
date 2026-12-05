"""
Loader for the Sridhar et al. 2025 marmoset natural-movie recordings.

Stimulus: a sequence of natural images (14,544 frames on disk, already
downsampled 4x to 30 um of retina per pixel and padded) viewed along simulated
gaze paths at 85 Hz. Each line of a fixation file is one frame:
    img_index  0  11.8(ms)  center_x  center_y  flip
Responses are spike counts per frame.

Layout of a fixation file, as used by openretina:
    lines 0 .. 5099                    the TEST clip (same for every trial)
    then 25,500 lines per trial        TRAINING, a different path per trial
Responses: train (cells, 25500, trials), test (cells, 5100, trials).

Sessions 01/03/04 use complete_fixations_seed_2022and2023_s4_fixed.txt
(20 trials; its last trial is one frame short). Session 02 uses
complete_fixations_seed2022_s4.txt, which equals the first 10 trials of that
file. Recordings can have more response trials than the fixation file covers
(01 has 21, 02 has 11); only trials covered by the file are used.

Frame geometry reproduces openretina's crop_based_on_fixation + retina crop
[35, 35, 55, 55] on 200x150 crops with padding 50, giving 80x90 frames
(2.4 x 2.7 mm of retina). For fixation (x, y) the output pixel (row i, col j)
shows image[x + 5 + j, y + 10 + i], or image[x + 5 + j, y + 89 - i] when
flip == 0 (openretina flips when the flag is 0). Verified against a literal
port in scripts/sridhar_audit.py.

LEAK: the test clip's images (indices 0-1443, in the same order and timing)
are replayed inside training trials 3, 5, 7, 9, 13, 15, 17, 19 along different
gaze paths -- about 8% of training frames. openretina trains on them.
`train_mask` marks them so they can be excluded.

Source : https://gin.g-node.org/gollischlab/Sridhar_Gollisch_2025_Marmoset_RGC_Responses_Naturalistic_Movies
         (mirror: huggingface open-retina, gollisch_lab/sridhar_2025)
Paper  : Sridhar et al. 2025, bioRxiv 10.1101/2024.03.05.583449
"""

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path("data/sridhar_2025")
REFRESH_HZ = 85.0
TEST_FRAMES = 5100
TRIAL_FRAMES = 25500
N_TEST_IMAGES = 1444                  # test clip uses image indices 0..1443
FRAME_HW = (80, 90)
PIXEL_UM = 30.0
SESSIONS = ("01", "02", "03", "04")
FIXATION_FILE = {"01": "complete_fixations_seed_2022and2023_s4_fixed.txt",
                 "02": "complete_fixations_seed2022_s4.txt",
                 "03": "complete_fixations_seed_2022and2023_s4_fixed.txt",
                 "04": "complete_fixations_seed_2022and2023_s4_fixed.txt"}
# Cells excluded by the original authors as unreliable (openretina config
# dataloader/sridhar_nm_2025.yaml). Session 03 has no list.
EXCLUDED = {
    "01": [1, 5, 6, 7, 9, 10, 14, 16, 19, 20, 22, 25, 26, 29, 30, 31, 32, 33, 34, 35, 43, 46, 53, 54, 57, 62, 63, 64,
           70, 71, 72, 77, 78, 79, 81, 82, 83, 86, 89, 90, 91, 94, 96, 97, 101, 103, 106, 112, 114, 116, 121, 122, 126,
           127, 128, 130, 133, 136, 140, 143, 144, 145, 146, 148, 149, 155, 159, 162, 171, 176, 177, 178, 182, 185,
           189, 191, 193, 197, 200, 209, 221, 222, 227, 230, 231, 234, 235, 236, 242, 243, 245, 247, 250, 254, 257,
           258, 261, 262, 269, 271, 273, 274, 277, 281, 292, 296, 301, 303, 304, 307, 310, 311, 312, 313, 317, 318,
           320, 325, 330, 331, 332, 333, 340, 341, 342, 344, 350, 352, 353, 354, 357, 358, 362, 363, 365],
    "02": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 17, 18, 21, 24, 25, 26, 28, 29, 32, 42, 43, 44, 45, 46, 48,
           50, 51, 53, 57, 58, 59, 60, 61, 64, 66, 69, 70, 72, 74, 77, 78, 80, 81, 82, 83, 84, 85, 86, 87, 89, 90, 91,
           92, 95, 96, 98, 100, 101, 103, 107, 108, 111, 112, 113, 115, 117, 118, 119, 120, 121, 123, 124, 125, 127,
           128, 129, 130, 131, 134, 136, 138, 140, 141, 143, 144, 145, 146, 147, 149, 150, 151, 152, 153, 154, 156,
           159, 160, 162, 163, 164, 166, 170, 172, 173, 174, 175, 176, 179, 181],
    "03": [],
    "04": [0, 1, 13, 15, 19, 21, 22, 24, 29, 33, 34, 40, 41, 46, 47, 49, 51, 55, 57, 59, 62, 65, 71, 84, 89, 90, 94, 99,
           103, 108],
}
# Session 01's test-clip responses differ between its two stimulus-seed blocks
# (scripts/sridhar_audit.py: cross-block r 0.11 vs within-block ceilings 0.91-0.94),
# as openretina also notes; only the first block's 10 repeats are used.
TEST_REPEATS = {"01": slice(0, 10)}
IMAGE_CACHE = ROOT / "images_padded_4_f16.npy"
VIDEO_CACHE = ROOT / "video_80x90_u8.npy"
VIDEO_SCALE = ROOT / "video_80x90_u8_scale.json"


def read_fixations(name="complete_fixations_seed_2022and2023_s4_fixed.txt"):
    return np.loadtxt(ROOT / "fixations" / name).astype(np.int64)


def load_images():
    """All frames on disk as float16 (14544, 350, 300), indexed [x, y]; cached."""
    if IMAGE_CACHE.exists():
        return np.load(IMAGE_CACHE, mmap_mode="r")
    files = sorted(p for p in (ROOT / "stimuli_padded_4").iterdir() if "_img_" in p.name)
    assert [int(p.name.split("_")[0]) for p in files] == list(range(len(files)))
    out = np.lib.format.open_memmap(IMAGE_CACHE, mode="w+", dtype=np.float16, shape=(len(files), 350, 300))
    for i, p in enumerate(files):
        out[i] = np.load(p)
    out.flush()
    return np.load(IMAGE_CACHE, mmap_mode="r")


def image_cache(scale=1):
    """Frame store at 30/scale um per pixel (scale 2 is built by scripts/prepare_fullres_sridhar.py)."""
    return IMAGE_CACHE if scale == 1 else ROOT / f"images_padded_{4 // scale}_f16.npy"


def frame_hw(scale=1):
    return FRAME_HW[0] * scale, FRAME_HW[1] * scale


def video_cache(scale=1):
    if scale == 1:
        return VIDEO_CACHE, VIDEO_SCALE
    h, w = frame_hw(scale)
    return ROOT / f"video_{h}x{w}_u8.npy", ROOT / f"video_{h}x{w}_u8_scale.json"


def crop_indices(fix, scale=1):
    """(N, 6) fixation lines -> index arrays (N, 80*scale, 90*scale) into image[x, y].

    Fixation coordinates are in 30 um store pixels; at `scale` the same gaze path is
    sampled on a grid `scale` times finer (scale 1 reproduces the original exactly).
    """
    hw = frame_hw(scale)
    i = np.arange(hw[0])[None, :, None]
    j = np.arange(hw[1])[None, None, :]
    x, y, flip = fix[:, 3, None, None], fix[:, 4, None, None], fix[:, 5, None, None]
    X = np.broadcast_to(scale * (x + 5) + j, (len(fix), *hw))
    Y = np.where(flip == 0, scale * (y + 89) + (scale - 1) - i, scale * (y + 10) + i)
    return X, np.broadcast_to(Y, (len(fix), *hw))


def render_video(device="cuda", chunk=4096, scale=1):
    """Render every line of the 20-trial fixation file to uint8 80x90 frames (cached, ~3.7 GB).
    scale 2 (15 um, 160x180) must be built first by scripts/prepare_fullres_sridhar.py."""
    import json
    if scale != 1:
        vpath, spath = video_cache(scale)
        return np.load(vpath, mmap_mode="r"), json.loads(spath.read_text())
    if VIDEO_CACHE.exists():
        return np.load(VIDEO_CACHE, mmap_mode="r"), json.loads(VIDEO_SCALE.read_text())
    images = load_images()
    fix = read_fixations()
    sample = np.asarray(images[:: 97]).astype(np.float32)
    lo, hi = np.percentile(sample, [0.1, 99.9]).tolist()
    scale = {"offset": lo, "step": (hi - lo) / 255.0}
    imgs = torch.as_tensor(np.asarray(images), device=device)                        # float16, ~3 GB
    out = np.lib.format.open_memmap(VIDEO_CACHE, mode="w+", dtype=np.uint8, shape=(len(fix), *FRAME_HW))
    for s in range(0, len(fix), chunk):
        f = fix[s:s + chunk]
        X, Y = crop_indices(f)
        img_idx = torch.as_tensor(f[:, 0], device=device)[:, None, None]
        v = imgs[img_idx, torch.as_tensor(X, device=device), torch.as_tensor(Y, device=device)].float()
        out[s:s + chunk] = ((v - lo) / scale["step"]).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    out.flush()
    VIDEO_SCALE.write_text(json.dumps(scale))
    del imgs
    torch.cuda.empty_cache()
    return np.load(VIDEO_CACHE, mmap_mode="r"), scale


@dataclass
class SridharSession:
    name: str
    train_counts: np.ndarray        # (trials, 25500, cells) float32, trials covered by the fixation file
    test_counts: np.ndarray         # (repeats, 5100, cells) float32
    train_lines: np.ndarray         # (trials, 25500) row index into the rendered video
    test_lines: np.ndarray          # (5100,)
    train_mask: np.ndarray          # (trials, 25500) False where the frame shows a test-clip image
    excluded: list

    @property
    def n_cells(self):
        return self.train_counts.shape[-1]


def load_session(name, drop_excluded=False, all_test_repeats=False):
    with open(ROOT / "responses" / f"cell_responses_{name}_fixation_movie.pkl", "rb") as fh:
        d = pickle.load(fh)
    fix_all = read_fixations()
    n_lines = len(read_fixations(FIXATION_FILE[name])) if FIXATION_FILE[name] != FIXATION_FILE["01"] else len(fix_all)
    n_trials = min(d["train_responses"].shape[2], (n_lines - TEST_FRAMES + 1) // TRIAL_FRAMES)
    train = np.ascontiguousarray(d["train_responses"][:, :, :n_trials].transpose(2, 1, 0)).astype(np.float32)
    test = np.ascontiguousarray(d["test_responses"][:, :, slice(None) if all_test_repeats else TEST_REPEATS.get(name, slice(None))]
                                .transpose(2, 1, 0)).astype(np.float32)
    lines = TEST_FRAMES + np.arange(n_trials)[:, None] * TRIAL_FRAMES + np.arange(TRIAL_FRAMES)[None, :]
    lines = np.minimum(lines, len(fix_all) - 1)            # last trial of the _fixed file is one frame short
    mask = fix_all[lines, 0] >= N_TEST_IMAGES
    mask[lines >= len(fix_all) - 1] = False
    excluded = EXCLUDED[name]
    if drop_excluded and excluded:
        keep = np.setdiff1d(np.arange(train.shape[-1]), excluded)
        train, test = train[..., keep], test[..., keep]
    return SridharSession(name, train, test, lines, np.arange(TEST_FRAMES), mask, excluded)
