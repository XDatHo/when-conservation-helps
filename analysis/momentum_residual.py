"""Linear-momentum residual of stored rollouts (main §6.2).

Paper: "At epsilon=1 the momentum residual ||P(t)-P(0)|| / ||sum_i m_i v_i(0)|| reaches about 24%
(SHIELD: 3.1e-8)", the sign-flipped twin's "residual 120%", and (§6.3) the HNNs "at order 1e-7" and
GENERIC "near 1e-6", each the median final residual (SHIELD's printed 3.1e-8 came from a per-step
statistic; its median final residual is 2.1e-8, the same order). For each rollout this prints the
largest and the final residual over its frames, then the median over the rollouts given.

  python analysis/momentum_residual.py [--norm total|abs] ROLLOUT.h5part [...]
`--norm abs` divides by the sum of momentum magnitudes sum_i m_i |v_i(0)| instead (the normalisation of
supp. Figs. 11-12).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shield.metrics import load_frames  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    norm = "total"
    if args[0] == "--norm":
        norm, args = args[1], args[2:]
    peak, final = [], []
    for path in args:
        fr = load_frames(path)
        P = np.array([(fr[t]["mass"][:, None] * fr[t]["vel"]).sum(0) for t in sorted(fr)])
        f0 = fr[min(fr)]
        scale = (np.linalg.norm(P[0]) if norm == "total"
                 else np.sum(f0["mass"] * np.linalg.norm(f0["vel"], axis=1)))
        r = np.linalg.norm(P - P[0], axis=1) / scale
        peak.append(r.max())
        final.append(r[-1])
        print(f"{os.path.basename(path):<40} max {r.max():.3e}  final {r[-1]:.3e}")
    print(f"median over {len(peak)} rollouts: max {np.median(peak):.3e}  final {np.median(final):.3e}")
