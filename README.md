# Optic

Optic is a Python simulation of a camera-to-optic-nerve visual prosthesis. It measures how much visual information survives when stimulation electrodes recruit axons whose visual locations are uncertain. The retinal response benchmark and the optic nerve stimulation benchmark are separate experiments.

## Retinal response prediction

A causal spatiotemporal CNN was trained on movie responses from four marmoset retinal recording sessions with 1,157 recorded units. For the flashed-image transfer benchmark, the convolutional core was frozen and new per-cell readouts were fitted with five-fold cross-validation over images in three retinas absent from training.

| Held-out flashed-image benchmark | Result |
|---|---:|
| Qualifying cells | 505 |
| CNN median fraction of the response noise ceiling | 86.65% |
| Linear-nonlinear baseline median fraction of the response noise ceiling | 30.47% |
| Cells on which the CNN outperformed the baseline | 494 of 505 |

The metric divides the correlation between predicted and observed responses by the estimated noise ceiling. [Training code](scripts/train_multisession_encoder.py) · [Training metrics](outputs/sridhar_encoder_multisession.json) · [Benchmark code](scripts/flash_validation.py) · [Benchmark results](outputs/flash_validation.json)

## Simulated optic nerve stimulation

The benchmark used five simulated nerves, each with 1.2 million axons, 512 penetrating electrodes and a 24 × 24 representation of a 30° field. The optimiser selected electrode currents using one estimated fibre map built from simulated phosphene reports. Recruitment was evaluated on the ground-truth simulated nerve. The brightness objective targets the spatial distribution of light. This experiment does not use the CNN predictions as its target.

| Five-nerve mean | Whole-photo identification | Coarse-layout identification | Brightness correlation |
|---|---:|---:|---:|
| Direct brightness-to-current mapping | 11.8% | 16.6% | 0.456 |
| Optimised currents with one estimated fibre map | 49.2% | 83.9% | 0.493 |

A software reader matched each simulated output to one of 280 natural photographs from the evaluation pool. Chance was 0.36%. The coarse score repeats matching after a 5 × 5 blur. Brightness correlation measures agreement between the simulated brightness pattern and the target. These are simulation metrics.

[Simulation code](scripts/seed_replication.py) · [Current optimisation](realretina/nerve/engine.py) · [Individual runs](outputs/seed_replication.json) · [Aggregate results](outputs/seed_replication_summary.json)

## Inspect the saved results

From the repository root, run `python scripts/show_results.py`. This reads the saved JSON with the Python standard library. It needs no external datasets or model dependencies.

## Rerun the experiments

Install dependencies with `python -m pip install -r requirements.txt`. The original runs used Python 3.14 and PyTorch. A CUDA GPU is useful for the five-nerve simulation. Large third-party datasets are obtained from their original sources.

- **Training:** Obtain the Sridhar et al. marmoset natural movie files using the [download script](scripts/download_hf.py). Unpack the stimulus, fixation and response files into `data/sridhar_2025/stimuli_padded_4/`, `data/sridhar_2025/fixations/` and `data/sridhar_2025/responses/`, respectively. Run `python scripts/train_multisession_encoder.py`. The saved headline checkpoint is included.
- **Flashed-image benchmark:** Run `python scripts/download_karamanlis.py marmoset`, `python scripts/karamanlis_quality.py` and `python scripts/flash_validation.py`. The benchmark uses the included CNN weights and fits readouts on the downloaded Karamanlis et al. recordings.
- **Optic nerve stimulation:** Place `data2_41mixed_tr28.pkl` from [Goldin et al.](https://doi.org/10.5281/zenodo.6868362) in `data/goldin_2022/raw/` and run `python scripts/build_goldin_h5.py`. In a working copy, move the bundled `outputs/seed_replication.json` out of `outputs/` to trigger a fresh run. Run `python scripts/seed_replication.py --seeds 5` followed by `python scripts/seed_replication_summary.py`.

The simulation assumes an axon layout, an all-or-none recruitment model, and a relation between recruited fibres and the resulting brightness pattern.
