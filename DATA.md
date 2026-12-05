# Data card: SHIELD ground truth (AAAI-27)

Licence: CC BY 4.0. DOI: 10.5281/zenodo.24782165. Code: https://github.com/XDatHo/when-conservation-helps
(paths such as `shield/data.py` and `scripts/...` below refer to that repository).

This package holds the ground-truth simulations behind the paper. It has six families. Five
come from our own simulations. The sixth (drag-TGV) is a fluid set we made with JAX-SPH.
The public LagrangeBench sets (TGV-2D, RPF, DAM2D) are not included. Download them from
LagrangeBench (MIT licence).

The package was built with `scripts/prepare_data.py`. Every data file is listed in `SHA256SUMS_data.txt` (written by that script as `SHA256SUMS`).
Unzip all the data zips into one folder; that folder is the `<data>` root the scripts expect.

## Contents

| family | directory | simulations | frames | particles | size |
|---|---|---|---|---|---|
| plate impact, 1 to 3 plates | `plate_2/{1_plate,2_plate,3_plate,plate_geom}` | 115 (25 + 25 + 25 + 40) | 51 | 6,432 to 19,336 | 2.11 GB |
| multi-projectile multi-plate | `plate_2/multiproj_multiplate` | 24 | 61 | 12,936 to 29,216 | 0.82 GB |
| Taylor rod-on-rod | `taylor_rod_on_rod/simple` | 33 | 51 (`tror_0`: 50) | 2,704 to 10,752 | 0.41 GB |
| cross-material (Al, steel, Cu, Ti plates) | `multimat/{al,steel,cu,ti}` | 20 (5 each) | 51 | 6,536 | 0.24 GB |
| N-body gravity | `nbody_gravity` | 12 | 241 | 6 | 0.01 GB |
| drag-TGV (fluid) | `fluids/2D_DRAGTGV_ON_2500_10kevery100` | 3 files | 126 per trajectory | 2,500 | 0.51 GB |
| **total** | | 204 simulations + 1 fluid set | | | **4.10 GB** (412 files) |

Next to the data:
- every impact simulation has its solver input deck (`.k`). The deck is the exact record of
  the geometry, velocity, material and output settings.
- `plate_geom/{manifest.csv,split.json}`, `multiproj_multiplate/{manifest.csv,split.json}`,
  `multimat/<m>/manifest.csv`, the rod manifests `manifest_tror_11_20.csv` and
  `manifest_tror_21_32.csv`, and the rod deck generator `generate_taylor_rod_on_rod.py`.
- The generators draw random values without a recorded seed. Trust the decks, not the generators.

## Solver and materials

The impact data comes from a commercial γ-SPH solver. It implements the γ-SPH method cited
in the paper. All runs use SI units. The SPH spacing is dx = 0.5 mm (rods: 0.8 mm). Every
body uses a Johnson-Cook strength model and a Mie-Grüneisen equation of state. The values
below are copied from the decks.

| bodies | density kg/m³ | E (GPa) | ν | Johnson-Cook | Grüneisen s, Γ0 |
|---|---|---|---|---|---|
| Al6061 projectiles and plates (plate, MPMP, cross-material projectile) | 2703 | 76 | 0.30 | A = 260 MPa only | 1.338, 2.0 |
| Al6061 rods | 2703 | 68.9 | 0.33 | A 324 MPa, B 114 MPa, n 0.42, C 0.002, m 1.34 | 1.338, 1.97 |
| steel plate | 7850 | 210 | 0.30 | A = 792 MPa | 1.49, 1.93 |
| copper plate | 8960 | 117 | 0.34 | A = 90 MPa | 1.49, 2.0 |
| titanium plate | 4430 | 113.8 | 0.342 | A = 1098 MPa | 1.028, 1.23 |

The rod decks use a different Al6061 parameter set from the plate decks. The plate decks give
only the yield stress A, with no hardening or rate terms.

Plate impacts run for 10 µs (MPMP: 12 µs) with output every 0.2 µs. Rods run for 100 µs with
output every 2 µs. Frame times are close to these values but not evenly spaced. For example,
plate frame gaps range from 0.16 to 0.24 µs. The true time of each frame is the `time`
attribute of its `Step#k` group. Use it, not the nominal step.

## File format

Each simulation is one H5Part file with one group `Step#k` per frame, k = 0, 1, ...
Each group has one dataset per field, one value per particle. Particles can change order
between frames. Sort by `uid` before you compare frames (`shield/data.py` does this).

Impact files keep 15 of the solver's ~40 fields. The values are bit-identical to the solver
output. The datasets are gzip-compressed (lossless; h5py reads them directly).

| field | meaning | unit | dtype |
|---|---|---|---|
| `x y z` | position | m | float32 |
| `vx vy vz` | velocity | m/s | float32 |
| `m` | particle mass | kg | float32 |
| `rho` | density | kg/m³ | float32 |
| `u` | specific internal energy | J/kg | float32 |
| `p` | pressure | Pa | float32 |
| `c` | sound speed | m/s | float32 |
| `h` | smoothing length | m | float32 |
| `vonMises` | von Mises equivalent stress | Pa | float32 |
| `part` | body label (below) | - | int32 |
| `uid` | particle id, stable over time | - | int32 |

Dropped fields: stress and strain tensors, damage, temperature, plastic strain, strain rate,
artificial viscosity terms, fragment and contact counters, surface normals, initial positions.

Each `Step#k` group keeps all of the solver's attributes. These include `time` (s), `iteration`,
`minDt`, `box` and `numParticlesGlobal`.

N-body files are copied unchanged. They hold `x y z vx vy vz m part id` in units with G = 1.
They have no `time` attribute; the frame step is 0.05.

The drag-TGV files are in LagrangeBench format (`train.h5`, `valid.h5`, `test.h5`,
`metadata.json`), plus `momentum_diag.json`. They are copied unchanged.

## Body labels (`part`)

In the solver output, `part` numbers the bodies in deck order.

- Plate families: 1 = projectile; 2, 3, 4 = first, second, third plate. The plate models read these as is.
- MPMP: 1 to n_proj = projectiles, then the plates (`n_proj` is in `manifest.csv`). The models
  were trained on single projectiles, so their input used a copy with projectiles set to 1 and
  plates to 2. The scores were computed against the original labels. The remap script is
  `scripts/data/remap_multiproj.py`.
- Cross-material: these files are the copies the models trained and tested on, not the raw
  solver output. The raw output labels every plate 2. In these copies the plate label encodes
  the material: Al 2, steel 3, Cu 4, Ti 5. The projectile stays 1. `scripts/data/relabel_multimat.py`
  rebuilds these copies from the raw output for all four materials. No original script survives for
  titanium; its rule (plate 2 becomes 5) was read off the published files and model configs.
- Rods: 1 and 2 are the two rods. They fly at each other with equal and opposite speed.
- N-body: every body is 1.

## Splits used in the paper

**Plate.** Train on `1_plate/dump_plate_1_{1,7,18}`. Validate on `dump_plate_1_21`. The 14
test cases are:
- velocity: `dump_plate_1_{21..25}`
- geometry: `dump_plate_2_{21,22}`, `dump_plate_3_{21,22}`, `dump_plate_geom_{4,11,27,38,39}`

The data-scaling runs train on N = 5 (`1_{1,6,7,13,18}`), N = 10
(`1_{1,4,5,6,7,10,11,13,16,18}`) or N = 20 (`1_{1..20}`). They use the same validation impact.
The Cour-Palais and ejecta half-angle checks use all 25 single-plate impacts. No experiment
trains on `plate_geom`. Its `split.json` (30 train, 10 test) is the generator's own split.
The other plate sims are shipped so each family is complete. No paper number uses them.

Overlap: the validation impact `dump_plate_1_21` is also one of the 14 test cases. It is
also the impact shown in several figures. For SHIELD the plate validation score is NaN, so
the last epoch is used. We have not checked which baseline checkpoints were selected on it.

**MPMP.** All 24 are test cases (`split.json`: `test_ood`). Rollouts are 60 steps.

**Rod.** Train on `dump_tror_{0,1,2,7,8,9}` (150 to 341 m/s). Validate on `dump_tror_4`
(387 m/s). The 20-case test battery is `dump_tror_{3,5,6,10,13,15,17,20,21..32}` (274 to 387
m/s). The six low-velocity rods `dump_tror_{11,12,14,16,18,19}` (130 to 248 m/s) are reported
separately.

**Cross-material.** Train on `al_{1..4}` and `steel_{1..4}`. Validate on `al_5` and `steel_5`.
Test on `cu_{1..5}` and `ti_{1..5}`. The per-material `manifest.csv` lists each impact's
velocity and geometry. Its `split` column is the generator's default, not the split above.

**N-body.** Train on `sim_{0..9}`. Hold out `sim_{10,11}`.

**drag-TGV.** As LagrangeBench: `train.h5`, `valid.h5`, `test.h5`. The paper's drag-TGV row
used 150-step rollouts over 8 test trajectories (GNS) or 11 to 12 (GNS + momentum).

## drag-TGV

A 2-D periodic Taylor-Green vortex with linear drag -γu, simulated with JAX-SPH. It is a new
simulation, not a post-processed TGV-2D. From `metadata.json`: drag γ = 0.3, background
pressure factor 0.02, a random bulk drift of magnitude 0.5 per trajectory, viscosity 0.01,
dx 0.02, dt 4e-4, output every 100 steps, 126 frames, 100 training and 50 test trajectories.
The generation script has been lost. The data is shipped so the row can be re-scored.

## Regenerating the N-body set

Six equal masses (m = 1), G = 1, softened gravity with ε = 0.25. Leapfrog with dt = 2e-3,
saved every 25 steps (frame step 0.05), 241 frames, numpy seed 7. Start positions and
velocities are drawn from N(0, 1) and moved to the centre-of-mass frame. Velocities are
scaled so KE = |PE| / 2. A trajectory is redrawn if any pair gets farther apart than 8 or
closer than 0.15. The generator `scripts/data/gen_nbody.py` reproduces all 12 files bit for bit.

## Known issues

- `dump_tror_0` has 50 frames, not 51. One output is missing between `Step#31` and `Step#32`
  (a 4 µs gap); the step numbers stay contiguous. Read the `time` attribute.
- No original script records how titanium was relabelled; `scripts/data/relabel_multimat.py` reproduces it (see Body labels).
- The drag-TGV generator is lost (see drag-TGV).
- The decks contain a `*SCHEDULER_OPTIONS` line with the job settings of our cluster. The solver
  needs it to submit a run. Change it for your own cluster.
