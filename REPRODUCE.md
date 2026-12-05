# Reproducing the paper's numbers

One row per number reported in the paper (main text and supplement): where it appears, the
checkpoints it comes from, the script that rolls them out, the script that turns the rollouts
into the number, how the checkpoint was chosen, and whether the number reproduces.

## KE drift: legacy mass correction

Every published plate rollout stored particle mass as 0.971254 × the true mass (the legacy writer
divided by `s + 1e-8` and multiplied back by `s`), and the legacy drift used that stored mass. The
camera-ready paper prints drift with the true mass; `analysis/cells.py` applies the same exact
correction (`LEGACY_MASS`) when it reads a legacy ledger. Check: on the 12 published SHIELD seeds × 14
cases, a clean `scripts/battery.py` re-run (true masses) minus the corrected ledger has median 0.00
points (143/168 cells within 1 point), against +3.48 for the uncorrected ledger. KEwCD and velocity
ratio never used the stored mass.

## How the pieces fit

1. **Roll out.** A driver rolls a checkpoint out on a test set and writes one *cell* per rollout
   (`cells.jsonl`: KEwCD, KE drift, velocity ratio, outcome class, symmetric Chamfer, EMD).
   `scripts/battery.py` does the 14-case plate set, `scripts/rod_battery.py` the 20-impact rod
   battery, `scripts/eval/*` the other test sets.
2. **Analyse.** `analysis/` turns cells (or ground-truth files) into the paper's numbers. Every
   script takes its inputs as arguments and names, in its docstring, the sentence or table it produces.
   The analysis scripts also read the published ledgers (`cells_<run>.txt`, one `CELL | run | case |
   kew_cd=... vel_ratio=... ke_drift=...` line per rollout), so each published number can be
   recomputed from the cells that produced it.

| script | produces |
|---|---|
| `analysis/cells.py` | reads both cell formats; the aggregation rule and outcome classes |
| `analysis/aggregate.py` | supp. Table 3 rows, the drop-the-validation-impact numbers, Table 5, Table 14 |
| `analysis/eps_control.py` | epsilon control: KEwCD test and the blow-up counts |
| `analysis/ablation_tests.py` | Table 11 sign tests (components, per-particle decoder); central-force paired gaps |
| `analysis/mann_whitney.py` | sign-flip Mann-Whitney; data-scaling tests |
| `analysis/rod_cells.py` | scores stored rod rollouts into rod cells |
| `analysis/rod_battery_stats.py` | Table 15 and its caption (sign tests, CI, net-torque arm), Table 16, low-velocity rods |
| `analysis/momentum_residual.py` | linear-momentum residual of rollouts |
| `analysis/gt_energy.py` | 47% plate KE destroyed, 99.5-100% rod KE dissipated, Table 18 GT row, "fastest 10% carry 96%" |
| `analysis/gt_pressure.py` | 96 GPa vs 0.26 GPa (370x); rod ~6x |
| `analysis/stats.py` | the exact tests and the bootstrap interval |

**Aggregation rule (used for every KEwCD in the paper).** For each seed, the median KEwCD over the
test cases; then mean ± sample sd over seeds. Outcome classes (supp. Table 3): explode = velocity
ratio > 2; collapse = ratio < 0.5 or KE drift < -50%; under-reacts = KE drift > +100% at ratio <= 2;
plausible otherwise. Rates are pooled over all rollouts of a model. Exceptions: the data-scaling points (supp. Fig. 5, main
§6.1) are the mean over all 15 velocity rollouts (= mean of per-seed means), and the GNS N=20 point is
the median over its 15 rollouts. A rollout meeting both the collapse
and the under-react rule was counted as under-reacting in Table 3 (`aggregate.py` default; it decides
SEGNN's 98%) but as collapsed in the epsilon blow-up count (`eps_control.py`, `shield.metrics.outcome`).

**Padding.** Graphs are padded to fixed sizes, and the published runs counted the padded neighbour
slots in their sums (and SEGNN in its message sums and norms). The released checkpoints were trained
that way, so the code does the same by default and the default reproduces the published numbers.
`SHIELD_MASK_PADDING=1` masks padding correctly (SHIELD 3.03% -> 3.06%, copper 5.52% -> 5.78%; SEGNN then
explodes instead of under-reacting). None of the paper's comparisons change under correct masking for
the results we re-ran: SHIELD still outperforms every baseline and the sign-flipped models still blow up.
What changes is how SEGNN fails and the PySPH margin (one SHIELD rollout at a velocity ratio of 2.01
against the threshold of 2).

**Known differences:**
- *Clean rewrite.* This code is a rewrite of the code the paper's runs used. For every published
  checkpoint the one-step output matches the original to a relative error below 1e-5, and the 12-seed
  SHIELD test set gives KEwCD 3.035 ± 0.340% with 20.8% blow-ups, against 3.031 ± 0.344% and 20.8%
  published.
- *GPU rollouts are not bit-identical.* Two rollouts of the same checkpoint on the same GPU differ by
  about 2e-6 m (SHIELD), because the GPU sums in a varying order; CPU rollouts are deterministic.
- *Training from scratch.* Retraining SHIELD with `shield.train` (seed 23, the paper's recipe, 13 min on
  one V100) gives KEwCD 3.42% on the 14-case test set with the same outcome classes as the published
  seed-23 checkpoint (2.95%); the 12 published seeds span 2.6% to 4.0% (mean 3.04%).
- *Rod magnitudes depend on a noise feature.* Edge feature 22 is the density-gradient direction,
  ∇ρ / sqrt(|∇ρ|² + 1e-12) dotted with the edge direction. On an undeformed lattice ∇ρ cancels by
  symmetry, so this feature is round-off, and its exact bits pick one of several equally likely rod
  trajectories. The contact edges between the two rods, which carry the impact, match the original code
  (features to 1e-7); the difference is confined to same-body edges of the resting lattice. The
  clean code reproduces the direction of every rod finding (20/20) but not the published magnitudes
  (cap-formation cost +0.13 mm clean against +0.067 mm published). The rod rows below are therefore
  reproduced from the **published rollouts**; re-running the rod battery with the clean code gives the
  same signs, not the same values.
- *Copper evaluation radius.* The published copper evaluation used a 1.5 mm neighbour radius (the model
  was trained with 1.2 mm; the legacy tool overrode it). The clean code reproduces 5.52% only with 1.5 mm.
- *Parameter counts.* The paper's counts (rows 6 and S8) are stored parameters. Fewer reach the output:
  SHIELD uses 52.8k of its 65k (the rest sit in unused heads), and HNN and GENERIC use 16.9k, because they
  are pair potentials of distance only and the SHIELD backbone stored with them never reaches the force.
  Effective counts of the others: dissipative HNN 41.0k, deep energy 42.9k, GNS 84.3k, SEGNN 87.3k.
- *History filling.* GNS seed 5 was evaluated with the velocity history filled in (`fill_history`, read
  from the checkpoint metadata); every other plate checkpoint was evaluated with it masked.
- *Checkpoint selection.* No run stopped early. Most models are scored at the last epoch (**last**).
  The data-scaling runs, the data-efficiency rows, GNS-big at N=3, GNS seeds 1 and 42 and SEGNN seed 2
  use the best-validation checkpoint (**best-val**), chosen on `dump_plate_1_21`, which is also one of
  the 14 test cases. The rod pair uses epoch 250 for every arm (matched).

**Checkpoint names** are the published run names (they map to the converted `checkpoints/<name>.npz`).
SHIELD's 12 plate seeds are `bl_s{2,7,18,23,31,44}` and `bodylevel_stab_s{1,5,11,13,21,42}` (ledgers
`cells_bl_s<seed>`); a 13th seed, `bl_s3`, is lost (4 of its 14 cells survive), so tables that say
"13 seeds" include it from its ledger and cannot be re-run.

**Status key.** *exact* = the analysis script prints the paper's value from the published cells /
ground truth. *within X* = differs by at most X. *not reproducible* = with the reason. Job ids are Slurm jobs that ran the analysis (`5052373`, `5052377` and
`5052376`; later ones listed per row).

## Main paper

| # | number | where | checkpoints | driver | analysis | selection | status |
|---|---|---|---|---|---|---|---|
| 1 | plate impacts destroy 47% of KE | §1, §3 | ground truth `dump_plate_1_{1..25}` | — | `gt_energy.py plate` | — | exact (median 0.4728; job 5052376) |
| 2 | rods dissipate 99.5-100% (33 rods, solver velocities) | §1, §3 | ground truth `dump_tror_{0..32}` | — | `gt_energy.py rod` | — | exact (99.54-100.00%; 5052376) |
| 3 | only 3-6% of the force is transverse (3 seeds) | §4 | `epsdial_e0_s{1,5,11}` (epoch 100) | — | legacy `angular_momentum_gate.py` (force-weighted perp share, teacher-forced frames of `dump_plate_1_{21..25}`) | last | not reproducible yet: needs per-edge forces on teacher-forced frames from checkpoints not yet converted; published 2.73/3.33/6.10% (legacy job 4170359) |
| 4 | angular momentum drift ~1% (plate, unconstrained) | §4, §6.4 | `bl_s{2,7,18,23,31,44}` (epoch 100) | — | legacy `angular_momentum_gate.py` | — | confirmed on published rollouts (not yet ported to `analysis/`): ‖L(t)−L(0)‖/‖L(0)‖ about the centre of mass, `bl_s{2,7,18,23,31,44}` on `dump_plate_1_{21..25}`, median 0.63% at the last frame, 0.82% maximum; the ground truth itself drifts 0.48% (trace job 5054170). The legacy figure was a per-step estimate on run 2921502 |
| 5 | SEGNN fails on 98% of multi-projectile rollouts | §4, §6.1 | `plate_lite3_ood_segnn_match_s*` (6 seeds) | driver: `scripts/eval/mpmp.py` | `aggregate.py` | best-val s2, last otherwise | exact from ledgers (97.9% under-react, KE drift mass-corrected) |
| 6 | SHIELD 65k parameters, baselines 65k-88k, up to 18x | §5 | — | — | parameter count | — | not a statistic; effective counts differ (SHIELD 52.8k, HNN/GENERIC 16.9k; see Known differences) |
| 7 | dissipative HNN power < 0.3% of the conservative part (rod) | §5 | rod dHNN | — | not scripted here | last | confirmed from the original probe outputs (not in the release): the ratio of mean dissipative to conservative power is 0.26% at most over 25 teacher-forced frames, 0.32% on the single worst frame. The probe was run on retrained dissipative HNNs, not on the Table 17 checkpoint |
| 8 | fastest 10% carry 96% of KE, 84% barely move | §5 | ground truth `dump_plate_1_21` | — | `gt_energy.py concentration` | — | within 1 point (95.3/96.1% and 83.6/84.3% at frames 10/25); original script lost, definition reconstructed |
| 9 | symmetric Chamfer 2.6x lower than GNS | §6.1 | see supp. Table 14 | `scripts/battery.py` | `aggregate.py --metric chamfer_mm` | as Table 3 | see row S23 |
| 10 | SHIELD 3.09 ± 0.17%, 6 seeds × 24 cases; blows up on 28% of 144; GNS 59% | §6.1 | SHIELD `bl_s{2,7,18,23,31,44}`, GNS `plate_lite3_ood_gns_match_s*` | driver: `scripts/eval/mpmp.py` | `aggregate.py` | last (GNS s1,s42 best-val) | exact from ledgers (3.09 ± 0.17, 27.8%, 59.0%) |
| 11 | GNS 18.8% (N=3) to ~7.5% (N=20); GNS-big 5.7%; SEGNN 14.1% to 12.4%; SHIELD 3.0-3.4% | §6.1, supp. Fig. 5 | SHIELD `bl_n{3,5,10,20}` best-val s{1,5,42}; GNS `gns_n*`; SEGNN `segnn_n*`; `gnsbig_n20_s*` | driver: `scripts/eval/scaling.py` | `aggregate.py --cases velocity` | best-val (last where none) | see row S9 |
| 12 | SHIELD's four points do not differ (Mann-Whitney, 15 rollouts each, p > 0.09); 3 seeds cannot reach p < 0.10 | §6.1 | as row 11 | `scripts/eval/scaling.py` | `mann_whitney.py --per-rollout --cases velocity` | best-val | see row S9 |
| 13 | epsilon=1 momentum residual ~24% (SHIELD 3.1e-8) | §6.2 | `epsdial_e10_s*`, `epsdial_e0_s*` | `scripts/battery.py` (eps option) | `momentum_residual.py` | last | exact after the camera-ready correction (the paper printed 8.6%, a formula value never measured on these models): median 24.4% at the last frame over the 168 rollouts (one per seed and case; IQR 13.4-39.4%); 19% on `dump_plate_1_21`. epsilon=0 twins 0.0%; SHIELD 2.1e-8 against the printed 3.1e-8, same order (jobs 5054226, 5052401, 5052473) |
| 14 | KEwCD 3.02% -> 4.36% (+1.34), worse on 11/12 seeds, p = 0.0005 | §6.2, supp. Table 11 | `epsdial_e0_s*`, `epsdial_e10_s*` (12 seeds, epoch 100) | `scripts/battery.py` | `eps_control.py` | last | exact (3.020 / 4.357, 11/12, one-sided p = 0.00049) |
| 15 | blow-ups 17% -> 29%, mostly collapses (explosions 17% -> 18%), p = 0.10 | §6.2 | as row 14 | `scripts/battery.py` | `eps_control.py` | last | counts exact (28/168 -> 48/168; explode 28 -> 30, collapse 0 -> 18). p: the exact one-sided paired randomisation test, counting tied permutations, gives **0.098** (400/4096), printed 0.10 (the submitted paper's 0.086 came from float round-off dropping some tied permutations). Not significant (job 5052402) |
| 16 | on three seeds KEwCD rises steadily over five values of epsilon | §6.2 | `epsdial_e{0,0.03,0.1,0.3,1}` s{1,5,11} | `scripts/battery.py` | `aggregate.py --per-seed` | last | the 3-seed mean rises at every step (2.84, 2.97, 3.11, 3.16, 3.51); per seed s1 rises monotonically (2.59, 2.67, 3.12, 3.16, 3.19), s5 falls twice (2.73, 2.68, 2.54, 2.72, 3.39) and s11 dips once (3.21, 3.54, 3.69, 3.60, 3.95) (job 5052402) |
| 17 | per-particle decoder 3.03% -> 10.6% (~3.5x), every seed worse than every SHIELD seed | §6.2 | `shield_freeaccel_s{1,5,11,13,21,42}` vs `bodylevel_stab_s{...}` | `scripts/battery.py` | `ablation_tests.py` | last | exact (10.61, 6/6, separated) |
| 18 | sign flip residual 120% | §6.2 | `abl_momsym_s*` | `scripts/battery.py` | `momentum_residual.py` | last | matches the printed value: ‖P(t)−P(0)‖/‖P(0)‖ (the §6.2 definition) at the last frame has median 1.22 over the 168 published rollouts (12 seeds × 14 cases; IQR 0.68-2.09), recomputed with that definition from the stored rollouts, which are not in the release (jobs 5054380, 5054430). The submitted paper's 9.1e-2 was a per-step statistic, not this definition |
| 19 | sign flip KEwCD 3.03% -> 6.13% | §6.2 | `abl_momsym_s*` (12 seeds) | `scripts/battery.py` | `aggregate.py` | last | exact |
| 20 | sign flip blow-ups 20% -> 51% | §6.2, supp. Fig. 8 | `bl` 7 seeds, `abl_momsym` 6 seeds (stored rollouts) | — | `self_detection.py` (blown-up counts per model) | last | exact (18/88 vs 43/84 = 20% / 51%) from the published per-rollout detector rows (`runtime_detector_eval.json`, label KE drift > +100%); the rollouts themselves are not in the release (job 5052426) |
| 21 | soft momentum penalty 5.33% (6 seeds) | §6.2 | `bodylevel_softmom_s*` | `scripts/battery.py` | `aggregate.py` | last | exact |
| 22 | removing SPH / GRU / FiLM changes KEwCD by 0.1-0.3 points, none significant | §6.2 | `abl_nosphv26_s*`, `abl_nomem6_s*`, `abl_nofilm6_s*` | `scripts/battery.py` (ablation switches not in the clean `ShieldConfig`) | `ablation_tests.py` | last | exact from ledgers (+0.29 / +0.11 / +0.15, p = 0.6875 each) |
| 23 | GNS 8.49% on the same cases; epsilon=1 still 4.36% | §6.2 | `plate_lite3_ood_gns_match_s*` (7 seeds) | `scripts/battery.py` | `aggregate.py` | best-val s1,s42; last otherwise | exact |
| 24 | removing e3nn ties SHIELD (unpaired, one case) | §6.2 | `abl_noe3nn_s{1,5,42}` vs `bl_s{2,7,18,23,31,44}`, `bodylevel_c3_baseline_s3` | — | `aggregate.py --cases dump_plate_1_21` | last | matches: the case is `dump_plate_1_21`; `abl_noe3nn_s{1,5,42}` give 3.823 and the 7-run control (`bl_s{2,7,18,23,31,44}` + `bodylevel_c3_baseline_s3`) 4.130, from each run's `shape_metrics.json`. The printed ± uses the sample SD for e3nn (0.30) and the population SD for SHIELD (0.30; sample SD 0.32). The earlier mismatch came from reading the `kd_noe3nn_*` runs, which are different runs |
| 25 | non-equivariant variant ties (3.07 vs 3.06) | §6.2 | `noneq_fsep_s*` (12 seeds) | `scripts/battery.py` | `aggregate.py` | last | exact |
| 26 | PySPH: sign-flipped models explode on 5/5 cases × 3 seeds, SHIELD does not | §6.2 | `pysph_shield_s{1,3,42}`, `pysph_signflip_s{1,3,42}` | `scripts/pysph/` + `scripts/evaluate.py` | outcome class | last (epoch 300) | exact with the default (published) padding: 15/15 vs 0/15; with masked padding SHIELD has 1/15 (ratio 2.009 against the threshold 2) |
| 27 | plate HNN explodes on 42/42, median drift +12,933% vs +13,581% (dHNN); GENERIC -33%, 36% collapse | §6.3 | `hnn_capmatch_s*`, `portham_capmatch_s*`, `onsager_capmatch_s*` | `scripts/battery.py` | `aggregate.py` | last (epoch 300) | exact |
| 28 | energy baselines conserve momentum to order 1e-7 (HNNs) / near 1e-6 (GENERIC) | §6.3 | as row 27 | `scripts/battery.py` | `momentum_residual.py` | last | matches: the §6.2 residual at the last frame, median over 42 rollouts each (3 seeds × 14 cases), is 1.3e-7 (HNN), 1.2e-7 (dissipative HNN) and 2.5e-6 (GENERIC), recomputed from the stored rollouts, which are not in the release (jobs 5054382, 5054430) |
| 29 | oracle retraining does not help (Table 12) | §6.3 | `hnn_oracleu_s*`, `onsager_oracleu_s*` | `scripts/battery.py` | `aggregate.py` | last | exact (42/42 explode; GENERIC -36%, 35.7% collapse) |
| 30 | N-body: HNN 0.5% / 2.6% vs GNS 24% / 17% drift | §6.3 | `hnn_gravity`, `gns_gravity` | `scripts/nbody.py` | (in the driver) | last | exact (0.52 / 2.64 vs 23.96 / 17.30) |
| 31 | peak pressure 96 GPa vs 0.26 GPa cap (370x) | §6.4 | ground truth `dump_plate_1_21` (fields `p`, `vonMises`) | — | `gt_pressure.py` | — | exact (95.63 / 0.260 GPa = 368) |
| 32 | SHIELD's force 94-97% central | §6.4 | as row 3 | — | as row 3 | last | as row 3 |
| 33 | central variant 0.04-0.21 points better on the two seeds with all 14 cases; identical explosion counts | §6.4 | `angmom_plate_s{1,42}` vs `bodylevel_stab_s{1,42}` | `scripts/battery.py` | `ablation_tests.py`, `aggregate.py --per-seed` | last | exact (-0.21 on s1, -0.04 on s42; 2/28 explode in both; job 5052402) |
| 34 | rod angular-momentum drift ~1e-8 with the projection | §6.4 | `angmom_m_central_s*` | — | legacy `score_rod_multisim.py` (not ported to `analysis/`) | epoch 250 | reproduced from the published rollouts (5 rods × 3 seeds): drift = ‖L(T)−L(0)‖ / L_char with L_char = Σ m ‖r−R_cm‖ ‖v−V_cm‖ at the first frame, with unit masses and finite-difference velocities, as the legacy script computed it. Recomputing gives a median of 1.2e-8 (6.4e-9 to 2.9e-8), the same range as the legacy scores (job 5054430). The paper does not state the normalisation |
| 35 | projection worse on all 17 separating impacts, median +0.067 mm, p = 1.5e-5 | §6.4, supp. Table 15 | `angmom_m_{central,off}_s{1,3,42}` | `scripts/rod_battery.py` (clean code: signs only, see known differences) | `rod_cells.py` on the published rollouts + `rod_battery_stats.py` | epoch 250 (matched) | exact from the published rollouts (17/17, 3 ties, +0.067, p = 1.5e-5) |
| 36 | 45% of the rod force non-central | §6.4 | `rod_mp9_fb_L` (epoch 100) | — | legacy `angmom_smoke.py` | — | confirmed with the plate estimator (force-weighted perpendicular share, as for the 94-97%): the paper's rod model `rod_mp9_fb_L` (epoch 100) gives a median of 46.4% over `dump_tror_1..6` (per case 36.6-47.7%; trace job 5054173). The 37-42% came from the `angmom_m_off_s*` runs, a different model |
| 37 | rod peak pressure ~6x the deviatoric cap | §6.4 | ground truth `dump_tror_4` | — | `gt_pressure.py` | — | exact (6.4x on the validation rod; 1.5-6.8x, median 3.9x, over the 33 rods) |
| 38 | net-torque penalty: +0.037 mm, worse on 19/20 | §6.4 | `angmom_m_torqm2_s{1,3,42}` | `scripts/rod_battery.py` | `rod_battery_stats.py` | epoch 250 | exact from the published rollouts |
| 39 | at settling the projection is closer on all 20 (median -0.65 mm), not for every seed | §6.4 | as row 35 | as row 35 | `rod_battery_stats.py` | epoch 250 | exact (-0.652; per-seed medians -0.375 / -1.910 / +0.340) |
| 40 | fluids: momentum 0.82x / 0.67x (closed), 1.12x / 1.45x (open) | §6.5, Fig. 4 | `fluid_p2_gns_{base,cons}_*` | `scripts/eval/fluid.py` | ratio of seed means | last (final step) | reproduced by `scripts/eval/fluid.py`: every Table 19 value and ratio matches (TGV-2D 0.82, RPF 0.67, drag-TGV 1.12, DAM2D 1.45; jobs 5052387, 5052448-53, 5052490-95, 5052506-11, table job 5052830). drag-TGV uses the published trajectory list recovered from the rollouts (in the driver) |
| 41 | DAM2D diverged particles 34.7% -> 10.5% | §6.5 | `fluid_p2_gns_dam2d_*` | `scripts/eval/fluid.py` | — | last | not ported: the diverged-particle count is not implemented in `scripts/eval/fluid.py` yet; the published figures come from the legacy evaluation |
| 42 | SHIELD blows up in 20-28% of held-out rollouts (14- and 24-case) | §6.6 | as rows 10 and S3 | `scripts/battery.py`, `scripts/eval/mpmp.py` | `aggregate.py` | last | exact (20.3% / 27.8%) |
| 43 | self-detection precision 0.88, recall 0.82 over 172 rollouts; SHIELD alone 0.93 / 0.78 | §6.6 | `bl` (7 seeds) + `abl_momsym` (6 seeds) stored rollouts | — | `self_detection.py` | last | exact from the published per-rollout detector rows (`runtime_detector_eval.json`): pooled 0.877 / 0.820, SHIELD (`bl`) 0.933 / 0.778 (job 5052426). The 172 = 6 full `bl` seeds + `bl_s3` on its 4 surviving cases (the "7 seeds") + 6 `abl_momsym` seeds x 14; the 1.2 threshold was chosen on the same rollouts; the rollouts are not in the release |
| 44 | copper 5.5% KEwCD | §7, supp. Table 13 | `mm_fsep_s42` | driver: `scripts/eval/multimat.py` | mean over 5 cases | last | 5.51% with the published padding and the 1.5 mm radius (see Known differences; 5.78% masked) |
| 45 | titanium does not transfer | §7 | `mm_fsep_s42` | `scripts/eval/multimat.py` | — | last | reproduced by `scripts/eval/multimat.py`: titanium velocity ratio 2.29 / 2.07 / 1.79 / 1.92 / 2.17 (3 of 5 in the explode class) with KEwCD 3.6-4.1% (jobs 5052395, 5052396); the supplement sentence was corrected to match (camera-ready cr_v8) |

## Supplement

| # | number | where | checkpoints | driver | analysis | selection | status |
|---|---|---|---|---|---|---|---|
| S1 | fluid seeds 2 / 5 / 3 / 3; ratios = seed-averaged error over baseline | §P | `fluid_p2_gns_*` | `scripts/eval/fluid.py` | — | last | reproduced (as row 40): 2 / 5 / 3 / 3 seeds, ratios are seed-averaged error over the baseline |
| S2 | DAM2D diverged 34.7 ± 14.5% vs 10.5 ± 6.1%; periodic sets 68% / 97% (GT), <= 0.4% unwrapped | §P | `fluid_p2_gns_dam2d_*`, others | `scripts/eval/fluid.py` | — | last | not ported: the diverged-particle count is not implemented in `scripts/eval/fluid.py` yet; the published figures come from the legacy evaluation |
| S3 | Table 3, 24-case rows (SHIELD 3.09 ± 0.17, 69/28/3/0, +46; GNS 6.57 ± 0.30, 32/59/5/4, +136; SEGNN 8.16 ± 0.11, 1/1/98/0, +345) | Table 3 | as row 10, SEGNN `plate_lite3_ood_segnn_match_s*` | driver: `scripts/eval/mpmp.py` | `aggregate.py` | last (GNS s1,s42 / SEGNN s2 best-val) | exact from ledgers |
| S4 | Table 3, 14-case rows: SHIELD 3.06 ± 0.34 (13 seeds) 78/20/2/0 +15; sign flip 6.13 ± 1.46; soft penalty 5.33 ± 1.31; GNS 8.49 ± 2.17; SEGNN 10.75 ± 1.06; non-equivariant 3.07 ± 0.26; HNN 3.87 ± 0.09; dHNN 3.85 ± 0.08; GENERIC 9.21 ± 0.03; central 2.75 ± 0.10 (with class rates and drifts) | Table 3 | as the main rows; SHIELD 13th seed `bl_s3` from its 4 surviving cells | `scripts/battery.py` | `aggregate.py --cases sims14` | last (GNS s1,s42 / SEGNN s2 best-val) | exact from ledgers, every column of every row. The 13-seed 3.06 cannot be re-run (`bl_s3` lost); the 12 recoverable seeds give 3.03 ± 0.34, and the clean code gives 3.035 ± 0.340 with 20.8% explode (job 5051957) |
| S5 | Table 3, GNS-big 9.62 ± 1.54 (26/55/0/19, +37); SEGNN-big 11.94 ± 0.57 (55/0/45/0, +72); Table 4 55% / 45% | Table 3, Table 4 | `gnsbig_s{1,3,42}`, `segnnbig_s{1,3,42}` (capacity control, N=3) | `scripts/battery.py` | `aggregate.py --cases sims14` | best-val GNS-big; last SEGNN-big | exact on the 14 test cases (SEGNN-big seed 42 has 12 of the 14). The first printing pooled seven extra plate cases present in the same evaluation files (7.48 / 11.41); the camera-ready corrected this |
| S6 | Table 3, data-efficiency rows: SHIELD N=3 2.79 ± 0.10, off 5.43 ± 1.52; SHIELD N=20 2.81 ± 0.37 (2 seeds), off 8.15 ± 1.00 | Table 3, Table 5 | `de_shield_n{3,20}`, `de_momsym_n{3,20}` s{1,11,42} | driver: `scripts/eval/scaling.py` | `aggregate.py` | best-val | exact from ledgers (classes too) |
| S7 | Table 5 fixed budget: SHIELD 5.56%, sign flip 8.10% (N=20) | Table 5 | as S6, epoch 100 | as S6 | `aggregate.py` | last | exact (5.56 / 8.10; seed 11 from the `de_*_n20_s11` ledgers; job 5052402) |
| S8 | Table 4 parameter counts (65.0k / 84.3k / 1.54M / 87.5k / 854k) | Table 4 | — | — | parameter count | — | not a statistic; effective counts differ (see Known differences) |
| S9 | Fig. 5 / Fig. 6 KEwCD values | Fig. 5, 6 | as row 11 | `scripts/eval/scaling.py` | `aggregate.py --cases velocity` | best-val | pooled from the published best-val ledger (`scaling_best_results.txt`, labels `blbest_n{3,5,10,20}_s{1,5,42}`): SHIELD 3.41 / 3.04 / 3.10 / 3.00 exact (the plotted points are the mean over 15 rollouts). Pairwise Mann-Whitney over 15 rollouts: smallest p = 0.0975 (N=3 vs N=20) with scipy's exact method; the published 0.0929 used the tie-corrected normal approximation; both > 0.09. SHIELD vs GNS N=20 per-seed means, 3 vs 3: U = 0, p = 0.10 at every N, exact. GNS N=20 (`gns_n20_s{1,2,42}`, seeds 1, 2, 42): plotted 7.49 is the pooled **median** (mean 7.40), unlike the SHIELD points; the Fig. 5 and Fig. 6 captions state this (SHIELD points are means, GNS and SEGNN points medians). Fig. 6's GNS-big 5.7 is the mean of its two seeds' medians on the 14-case set. GNS N=3/5/10 (18.79 / 10.78 / 7.15) and SEGNN: per-rollout ledgers are not in the release, not re-checked. Which run directories the `blbest` labels came from is not recorded (jobs 5052426, 5052473) |
| S10 | drop the validation impact: SHIELD 3.03 -> 2.99, sign flip 6.13 -> 5.80, GNS 8.49 -> 7.81, SEGNN 10.75 -> 10.33, GENERIC 9.21 -> 8.18, epsilon 3.02 vs 4.36 -> 2.96 vs 4.14 | §D | as the 14-case rows | `scripts/battery.py` | `aggregate.py --drop dump_plate_1_21` | as Table 3 | exact (all twelve values) |
| S11 | data scaling (main rows 11-12) | §6.1, Fig. 5 | as row 11 | as row 11 | as row 11 | as row 11 | see row S9 |
| S12 | GRU removed 3.03 -> 3.14, p = 0.69 | §D, Table 11 | `abl_nomem6_s*` (same cells as `NOMEM_s*`) | `scripts/battery.py` | `ablation_tests.py` | last | exact |
| S13 | Table 7: ~47%, 99.5-100% | Table 7 | ground truth | — | `gt_energy.py` | — | exact (rows 1-2) |
| S14 | Tables 8-10 (materials, simulation counts, parameter ranges) | §E | — | — | — | — | not analysis numbers: read from the `.k` decks (see `DATA.md`); the range table was extracted by hand (no script survives) |
| S15 | non-equivariant 3.07 vs 3.06 | §F | as row 25 | | `aggregate.py` | last | exact |
| S16 | Table 11, every row; outlier 3.97%; memory delta +0.38 without it; per-particle decoder +7.58, 6/6, p = 0.031; sign flip +3.10 | Table 11 | as rows 14, 17, 19, 22 | `scripts/battery.py` | `ablation_tests.py --drop-seed 21`, `eps_control.py` | last | exact (outlier = `bodylevel_stab_s21`, 3.968) |
| S17 | e3nn removed: 3.82 ± 0.30% (3 seeds) vs SHIELD 4.13 ± 0.30% (7 seeds), one case | Table 11 caption | `abl_noe3nn_s{1,5,42}` vs `bl_s{2,7,18,23,31,44}`, `bodylevel_c3_baseline_s3` | — | `aggregate.py --cases <case> --per-seed` | last | matches: the case is `dump_plate_1_21`; `abl_noe3nn_s{1,5,42}` give 3.823 and the 7-run control (`bl_s{2,7,18,23,31,44}` + `bodylevel_c3_baseline_s3`) 4.130, from each run's `shape_metrics.json`. The printed ± uses the sample SD for e3nn (0.30) and the population SD for SHIELD (0.30; sample SD 0.32). The earlier mismatch came from reading the `kd_noe3nn_*` runs, which are different runs |
| S18 | Fig. 8: 12 paired seeds, means 3.03 / 6.13, exact Mann-Whitney p = 7.4e-7; 18/88 vs 43/84 blow-ups; 45% under the explode class | Fig. 8 | `bl_s*`, `abl_momsym_s*` | `scripts/battery.py` | `mann_whitney.py --paired-seeds`; `aggregate.py` | last | Mann-Whitney exact (U = 0, p = 7.4e-7); 45.2% explode exact; 18/88 vs 43/84 exact (`self_detection.py`, job 5052426) |
| S19 | Table 12 oracle | Table 12 | as row 29 | | `aggregate.py` | last | exact |
| S20 | Fig. 9 legend Δ (mm), Fig. 10, Fig. 11, Fig. 12 curves; Fig. 12 caption 0.18 vs 0.003, HNNs ~4x, GENERIC 0.26 | Figs. 9-12 | published rollouts on `dump_tror_4`, `dump_plate_1_21` | — | `figures/` (plotted from `figures/data/`) | — | figure data are byte copies of the published `.dat` files; GT 0.003 / 99.7% exact (`gt_energy.py rod`, `dump_tror_4`: 2.896e-3) |
| S21 | Table 13, copper per case | Table 13 | `mm_fsep_s42` | driver: `scripts/eval/multimat.py` | — | last | every case within 0.04 points with the 1.5 mm radius (see Known differences) |
| S22 | Cour-Palais 24/25; half-angle 36 ± 2° over 25 impacts; surrogate 5/5, within 0.1-0.6° on 4/5 | §L | GT `dump_plate_1_{1..25}`; SHIELD rollouts on `1_{21..25}` (6 seeds) | — | legacy `gt_external_validation.py` | — | not ported; re-run with the original script on the released data: Cour-Palais 24/25 (the one miss, `1_15`, predicts 1.93 mm against the 2 mm plate), forward-jet half-angle 36.4 ± 2.1° over all 25 impacts (90th-percentile definition). The surrogate comparison was re-scored on regenerated rollouts: 5/5 perforate as in GT and Cour-Palais, half-angle within 0.0-0.5° on 4/5 (the printed 0.1-0.6° came from the original rollouts, which no longer exist) |
| S23 | Table 14: CD / EMD per model (SHIELD 0.40 ± 0.19 / 1.41 ± 0.41 mm, ...); SHIELD 2.6x below GNS, 2.3x below the twin | Table 14 | stored rollouts of every 14-case model | `scripts/battery.py` (writes `chamfer_mm`, `emd_mm`) | `aggregate.py --metric chamfer_mm` / `emd_mm` | as Table 3 | SHIELD within 0.01 mm with the clean code (12 seeds, default padding: CD 0.41 ± 0.20, EMD 1.42 ± 0.43 against 0.40 ± 0.19 / 1.41 ± 0.41 over 13 seeds; job 5052402). Other rows need their stored rollouts (not in the release) re-scored, or clean batteries |
| S24 | six low-velocity rods: median gap 0.008 mm, three of six tied | §O | as row 35 | as row 35 | `rod_battery_stats.py --cases 11 12 14 16 18 19` | epoch 250 | exact |
| S25 | Table 15, all 20 rows and the medians; CI [+0.051, +0.092]; net-torque p = 4e-5 / settling -0.045, p = 0.06 | Table 15 | `angmom_m_{central,off,torqm2}_s{1,3,42}` | as row 35 | `rod_cells.py` + `rod_battery_stats.py --table` | epoch 250 | exact from the published rollouts, every entry |
| S26 | Table 16 (five rods, mean ± sd over seeds); unprojected better on 9 of 15 pairs, five ties, one reversal; median gap 0.06 mm | Table 16 | as row 35 | as row 35 | `rod_battery_stats.py --table --cases 4 3 5 6 10` | epoch 250 | exact (pair counts use a 0.05 mm tie band) |
| S27 | angular-momentum drift 6e-9 to 3e-8 projected vs 5e-6 to 1.6e-4 | §O | as row 35 | — | legacy `score_rod_multisim.py` (not ported) | epoch 250 | reproduced as row 34: 6.4e-9 to 2.9e-8 projected, 4.8e-6 to 1.6e-4 unprojected (15 rollouts each; job 5054430) |
| S28 | Table 17 (energy variants on the five rods, Chamfer at frames 22 / 50) | Table 17 | `hnn_rod_capmatch_s3`, `dissiphnn_rod_capmatch_s3`, `onsager_capmatch_s3` (rod), `rod_mp9_fb_L` (one seed each) | `scripts/rod_battery.py` | `rod_cells.py --` then read the per-case lines | matched | confirmed from the stored rollouts (not in the release): all 40 cells match. The clean rod code reproduces signs, not magnitudes (see Known differences) |
| S29 | Table 18 GT row 0.0029 / 0.0046 / 1.5e-4 / 1.3e-4 / 6.9e-6 | Table 18 | ground truth `dump_tror_{4,3,5,6,10}` | — | `gt_energy.py rod` | — | exact (2.896e-3, 4.591e-3, 1.465e-4, 1.347e-4, 6.939e-6) |
| S30 | Table 18 model rows (KE_last/KE_0 of stored rollouts) | Table 18 | as S28 | — | legacy `score_rod_multisim.py` (finite-difference velocities) | matched | confirmed from the stored rollouts (not in the release): all 20 model cells match (final over initial KE with finite-difference velocities, as the table states) |
| S31 | Table 19 fluid absolute errors | Table 19 | `fluid_p2_gns_*` | `scripts/eval/fluid.py` | — | last | reproduced by `scripts/eval/fluid.py`: every Table 19 value and ratio matches (TGV-2D 0.82, RPF 0.67, drag-TGV 1.12, DAM2D 1.45; jobs 5052387, 5052448-53, 5052490-95, 5052506-11, table job 5052830). drag-TGV uses the published trajectory list recovered from the rollouts (in the driver) |
