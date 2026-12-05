"""Print the Optic application metrics directly from the saved run outputs."""

import json
from pathlib import Path


OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def read_result(name):
    return json.loads((OUTPUTS / (name + ".json")).read_text())


def main():
    training = read_result("sridhar_encoder_multisession")["sessions"]
    benchmark = read_result("flash_validation")["pooled"]
    replication = read_result("seed_replication_summary")
    print("Training units:", sum(session["cells"] for session in training.values()))
    print("Flashed-image benchmark cells:", benchmark["cells"])
    print(f"CNN median fraction of noise ceiling: {benchmark['median_frac_cnn']:.2%}")
    print(f"Baseline median fraction of noise ceiling: {benchmark['median_frac_ln']:.2%}")
    runs = replication["conditions"]
    optimized = runs["single"]
    print("Simulated nerves:", len(replication["seeds"]))
    print(f"Baseline whole-photo identification: {runs['naive']['identify_whole']['mean']:.1%}")
    print(f"Optimised whole-photo identification: {optimized['identify_whole']['mean']:.1%}")
    print(f"Optimised coarse-layout identification: {optimized['identify_coarse']['mean']:.1%}")
    print(f"Optimised brightness correlation: {optimized['brightness_r']['mean']:.3f}")


if __name__ == "__main__":
    main()
