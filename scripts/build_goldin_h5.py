"""
Convert the raw Goldin et al. 2022 Zenodo pickle into the HDF5 layout that
realretina/datasets/goldin.py expects.

Source : https://zenodo.org/records/6868362  (DOI 10.5281/zenodo.6868362)
         "Context-dependent selectivity to natural scenes in the retina"
         Goldin, Lefebvre, Virgili et al. 2022.  CC-BY-4.0
File   : data2_41mixed_tr28.pkl  (150.17 MB, md5 55c898759543f5ca601cbcda3bd7cf2e)

The pickle holds a `data.Dataset` instance with these attributes:

    images_train     (2910, 108, 108, 1) float32
    images_val       ( 250, 108, 108, 1) float32
    images_test      (  30, 108, 108, 1) float32
    responses_train  (2910, 41)          float64   spike counts / 300 ms
    responses_val    ( 250, 41)          float64
    responses_test   (  30,  30, 41)     float64   (trials, stimuli, neurons)

Two facts were established empirically by comparing against the 100-scene
sample that shipped with the RealRetina package, not assumed:

  1. `binned` == the raw pickle values;
     `firing_rate_300ms` == binned / 0.3   (300 ms window -> Hz, ratio 3.333333)
  2. `responses_test` axis 0 is TRIALS, axis 1 is STIMULI.
     Confirmed because mean over axis 0 reproduces the sample's test response
     exactly, and mean over axis 1 does not.

Usage:
    python scripts/build_goldin_h5.py
"""

import hashlib
import os
import pickle
import sys

import h5py
import numpy as np

RAW = os.path.join("data", "goldin_2022", "raw", "data2_41mixed_tr28.pkl")
OUT = os.path.join("data", "goldin_2022", "mouse-session-1_structured_data.h5")
SAMPLE = os.path.join("data", "goldin_2022_sample_100scenes.h5")

EXPECTED_MD5 = "55c898759543f5ca601cbcda3bd7cf2e"
BIN_WIDTH_S = 0.3  # 300 ms response window


class Dataset:
    """Inert stand-in for the pickle's `data.Dataset`; no upstream code runs."""


class SafeUnpickler(pickle.Unpickler):
    """Only resolve numpy plus the inert Dataset stub."""

    def find_class(self, module, name):
        if module == "data" and name == "Dataset":
            return Dataset
        if module.startswith("numpy"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global: {module}.{name}")


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_raw():
    if not os.path.exists(RAW):
        sys.exit(
            f"missing {RAW}\n"
            "download it with:\n"
            '  curl -L -o "data/goldin_2022/raw/data2_41mixed_tr28.pkl" \\\n'
            '    "https://zenodo.org/records/6868362/files/data2_41mixed_tr28.pkl?download=1"'
        )
    got = md5(RAW)
    if got != EXPECTED_MD5:
        sys.exit(f"checksum mismatch\n  expected {EXPECTED_MD5}\n  got      {got}")
    print(f"  checksum OK ({got})")
    with open(RAW, "rb") as fh:
        return SafeUnpickler(fh).load().__dict__


def write_h5(d):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    img = {s: d[f"images_{s}"].squeeze(-1).astype(np.float32) for s in ("train", "val", "test")}
    # (N, 41) -> (41, N), matching the loader's expected orientation
    resp = {s: d[f"responses_{s}"].T.astype(np.float64) for s in ("train", "val")}

    repeats = d["responses_test"]                    # (trials, stimuli, neurons)
    resp["test"] = repeats.mean(axis=0).T.astype(np.float64)  # (41, 30)

    with h5py.File(OUT, "w") as f:
        for split in ("train", "val", "test"):
            g = f.create_group(split)
            g.create_dataset("stimulus", data=img[split], compression="gzip", compression_opts=4)
            r = g.create_group("response")
            r.create_dataset("binned", data=resp[split], compression="gzip", compression_opts=4)
            r.create_dataset(
                "firing_rate_300ms",
                data=resp[split] / BIN_WIDTH_S,
                compression="gzip",
                compression_opts=4,
            )

        rg = f["test"].create_group("repeats")
        for cell in range(repeats.shape[2]):
            # (30 trials, 30 stimuli), matching the sample's layout
            rg.create_dataset(f"cell{cell}", data=repeats[:, :, cell].astype(np.float64))

        f.attrs["source_doi"] = "10.5281/zenodo.6868362"
        f.attrs["source_file"] = "data2_41mixed_tr28.pkl"
        f.attrs["source_md5"] = EXPECTED_MD5
        f.attrs["citation"] = (
            "Goldin, Lefebvre, Virgili et al. 2022, "
            "Context-dependent selectivity to natural scenes in the retina (CC-BY-4.0)"
        )
        f.attrs["bin_width_s"] = BIN_WIDTH_S
        f.attrs["built_by"] = "scripts/build_goldin_h5.py"

    return img, resp


def verify(img, resp):
    """Cross-check the overlapping subset against the shipped 100-scene sample."""
    if not os.path.exists(SAMPLE):
        print("  (sample absent, skipping cross-check)")
        return True

    ok = True
    with h5py.File(SAMPLE, "r") as s, h5py.File(OUT, "r") as o:
        checks = [
            ("train/stimulus[:100]", np.array(s["train"]["stimulus"]), np.array(o["train"]["stimulus"])[:100]),
            ("train/binned[:, :100]", np.array(s["train"]["response"]["binned"]),
             np.array(o["train"]["response"]["binned"])[:, :100]),
            ("train/firing_rate[:, :100]", np.array(s["train"]["response"]["firing_rate_300ms"]),
             np.array(o["train"]["response"]["firing_rate_300ms"])[:, :100]),
            ("test/stimulus", np.array(s["test"]["stimulus"]), np.array(o["test"]["stimulus"])),
            ("test/firing_rate", np.array(s["test"]["response"]["firing_rate_300ms"]),
             np.array(o["test"]["response"]["firing_rate_300ms"])),
        ]
        for cell in (0, 17, 40):
            checks.append((f"test/repeats/cell{cell}",
                           np.array(s["test"]["repeats"][f"cell{cell}"]),
                           np.array(o["test"]["repeats"][f"cell{cell}"])))

        for label, a, b in checks:
            match = a.shape == b.shape and np.allclose(a, b, atol=1e-5)
            ok &= match
            print(f"  {'OK  ' if match else 'FAIL'} {label}")
    return ok


def main():
    print("Loading raw pickle...")
    d = load_raw()
    print(f"  {d['num_neurons']} neurons, "
          f"{d['images_train'].shape[0]} train / {d['images_val'].shape[0]} val / "
          f"{d['images_test'].shape[0]} test scenes")

    print("Writing HDF5...")
    img, resp = write_h5(d)
    print(f"  wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")

    print("Verifying against the shipped 100-scene sample...")
    if not verify(img, resp):
        sys.exit("verification FAILED")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
