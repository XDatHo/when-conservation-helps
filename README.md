# SHIELD — When Does Enforcing a Conservation Law Help a Learned Simulator?

Code for the AAAI-27 paper. SHIELD is a graph neural simulator for hypervelocity and
Taylor-rod impact. Every pairwise force is added to one particle and subtracted from the
other, so total linear momentum is conserved exactly, whatever the network predicts.
The repository also contains every baseline the paper compares against.

## What is here

```
shield/
  model.py        SHIELD: edge features, encoder, FiLM gate, message passing, force = magnitude x direction
  sph.py          SPH kernel, density, pressure (Mie-Gruneisen), velocity divergence, density gradient
  graph.py        radius neighbour graph (rebuilt every step)
  data.py         H5Part trajectories (frames sorted by particle id)
  windows.py      training windows
  train.py        one-step training with input noise
  rollout.py      autoregressive rollout from the first frame
  metrics.py      KEwCD, KE drift, velocity ratio, outcome class, Chamfer, EMD
  models.py       build any model from a checkpoint
  baselines/      GNS, SEGNN, HNN, dissipative HNN, GENERIC, deep energy
scripts/
  evaluate.py     roll out one checkpoint on one simulation and score it
  battery.py      the 14-case plate test set
```

Variants used in the paper are options of `ShieldConfig`: the central-force projection
(`central=True`), the sign-flipped exchange (`exchange="signflip"`), the epsilon control
(`exchange="eps", eps=...`), and the rod model (`steps=9, mach=False, body=False, l2_direction=True`).

## Install

```
pip install -r requirements.txt     # jax, flax, e3nn-jax, optax, h5py, scipy
```

Tested with Python 3.12 and the versions pinned in `requirements.txt`. For an NVIDIA GPU, also run
`pip install "jax[cuda12]==0.9.2"`; the paper's runs used V100 GPUs.

## Quick start

```
python scripts/evaluate.py checkpoints/bl_s23.npz <data>/plate_2/1_plate/dump_plate_1_21/volume.h5part out.h5part
python scripts/battery.py  checkpoints/bl_s23.npz <data> results/bl_s23
python -m shield.train runs/shield --train <three training impacts> --val <validation impact>
```

`<data>` is the folder you unzipped the Zenodo data into. `bl_s23` is the paper's SHIELD model
(seed 23). The first line rolls it out on one impact, the second scores it on the paper's 14 test
impacts, and the third trains a new model. Scores are KEwCD, the paper's main error measure: a
kinetic-energy-weighted Chamfer distance, in % of the size of the final ground-truth particle
cloud (lower is better; see `shield/metrics.py`).

## Reproducing the paper

`REPRODUCE.md` lists every number in the paper with the checkpoint, script and settings that
produce it, and says which numbers reproduce exactly. This code is a cleaned-up version of the
paper's research code and matches its output on every released checkpoint.

**Reproducibility notes.**
- Evaluating the released plate checkpoints gives the paper's numbers to within rounding. The rod
  results reproduce in direction but not in exact value, and some numbers come from stored results
  rather than re-runs; `REPRODUCE.md` marks both.
- GPU runs can differ in the last digits from run to run. CPU runs are deterministic.
- Training from scratch will not give the published digits. Our retrained SHIELD scored 3.42% KEwCD,
  inside the spread of the 12 published seeds (2.6% to 4.0%).
- By default the code counts padded neighbour slots, as the paper's runs did, so the released
  checkpoints reproduce. For new models, set `SHIELD_MASK_PADDING=1` (see `REPRODUCE.md`).

## Data and checkpoints

The data, checkpoints and supplement are on Zenodo, DOI [10.5281/zenodo.24782165](https://doi.org/10.5281/zenodo.24782165):
the ground-truth data zips, `checkpoints.zip` (97 checkpoints and their `MANIFEST.md`) and
`supplementary.pdf`. `DATA.md` describes the data: families, file format, body labels and the
train/validation/test splits. The public LagrangeBench fluid sets are not included (see `DATA.md`).

## Citation

```bibtex
@inproceedings{ho2027conservation,
  title     = {When Does Enforcing a Conservation Law Help a Learned Simulator?},
  author    = {Ho, Xuan Dat and Ryan, Shannon and Tran, Truyen},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Code: MIT (see `LICENSE`). Data, checkpoints and the supplement on Zenodo: CC BY 4.0.
