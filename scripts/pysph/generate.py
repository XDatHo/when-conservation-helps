"""Regenerate one PySPH plate impact of the cross-validation (main paper §6.2).

python scripts/pysph/generate.py CASE OUT_DIR       # CASE from configs/pysph_cases.csv, e.g. 1_21

Needs pysph==1.0b2 (with compyle 0.9.1, cyarray 1.2, Cython 3.2.8) and a C compiler with OpenMP;
set OMP_NUM_THREADS. Writes PySPH's own output (impact_abstrao_<step>.hdf5, every property) to
OUT_DIR; convert it with to_h5part.py. About 20 min (dt 1e-9) or 40 min (dt 5e-10) on 16 threads.

An Al-6061 sphere hits an Al-6061 plate. The scheme is PySPH's shipped solid-mechanics stack
(examples/solid_mech/impact3d.py) unchanged: Mie-Gruneisen EoS, Hooke-Jaumann stress rate, von Mises
plasticity, Monaghan artificial stress and viscosity, XSPH, Gaussian kernel, EPEC integrator.
There is no fracture model. Only geometry, material constants and the velocity are matched to the
gamma-SPH input deck. PySPH's impact axis is +X (gamma-SPH: -Z); to_h5part.py rotates it.
"""
import csv, os, sys
import numpy as np
from pysph.base.kernels import Gaussian
from pysph.base.utils import get_particle_array
from pysph.solver.application import Application
from pysph.solver.solver import Solver
from pysph.sph.basic_equations import (ContinuityEquation, MonaghanArtificialViscosity, XSPHCorrection,
                                       VelocityGradient3D)
from pysph.sph.equation import Group
from pysph.sph.integrator import EPECIntegrator
from pysph.sph.integrator_step import SolidMechStep
from pysph.sph.solid_mech.basic import (MomentumEquationWithStress, HookesDeviatoricStressRate,
                                        MonaghanArtificialStress, EnergyEquationWithStress)
from pysph.sph.solid_mech.hvi import VonMisesPlasticity2D, MieGruneisenEOS

# Shared by all cases (the gamma-SPH decks give dx 5e-4, sphere r 1.5 mm, plate 20 x 20 x 2 mm,
# MAT_JC rho 2703 / E 76 GPa / nu 0.3 / A 260 MPa with no hardening, EOS_GRUNEISEN S 1.338 / gamma0 2.0).
DX = 5.0e-4
HDX = 1.3
H = HDX * DX
R_PROJ = 1.5e-3
PLATE_T, PLATE_HALF = 2.0e-3, 10.0e-3
RHO0 = 2703.0
C0 = 5328.0        # published Al-6061 bulk sound speed (the decks do not set c0)
S1 = 1.338
GAMMA0 = 2.0
G = 28.6e9         # shear modulus as used in the published data (E / 2(1+nu) would give 29.2 GPa)
Y0 = 260.0e6       # perfectly plastic (Johnson-Cook A only)
CS = np.sqrt(RHO0 * C0 * C0 / RHO0)
AV_ALPHA, AV_BETA, AV_ETA, XSPH_EPS, ART_STRESS_EPS = 1.0, 1.5, 0.1, 0.5, 0.3


def read_case(case, table=os.path.join(os.path.dirname(__file__), "..", "..", "configs", "pysph_cases.csv")):
    with open(table) as f:
        rows = {r["case"]: r for r in csv.DictReader(line for line in f if not line.startswith("#"))}
    return rows[case]


def solid(pa):
    """Add the per-particle state of the solid-mechanics stack."""
    for p in ("e", "v00", "v01", "v02", "v10", "v11", "v12", "v20", "v21", "v22",
              "r00", "r01", "r02", "r11", "r12", "r22", "s00", "s01", "s02", "s11", "s12", "s22",
              "as00", "as01", "as02", "as11", "as12", "as22", "s000", "s010", "s020", "s110", "s120", "s220",
              "arho", "au", "av", "aw", "ax", "ay", "az", "ae",
              "rho0", "u0", "v0", "w0", "x0", "y0", "z0", "e0"):
        pa.add_property(name=p)
    pa.add_constant("G", G)
    pa.add_constant("n", 4)
    pa.add_constant("wdeltap", Gaussian(dim=3).kernel(rij=DX, h=H))
    pa.set_lb_props(list(pa.properties.keys()))
    return pa


def particles(name, x, y, z, **vel):
    one = np.ones_like(x)   # products written left to right as in the published run (same rounding)
    return solid(get_particle_array(name=name, x=x, y=y, z=z, h=one * H, m=one * DX * DX * DX * RHO0,
                                    rho=one * RHO0, cs=one * CS, **vel))


class Impact(Application):
    def __init__(self, c):
        # gamma-SPH velocity: speed V, obliquity angles ZX and XY; here split into axial (+X) and two
        # transverse components. 1_1 has no gap: normal incidence with a 2*dx standoff.
        self.v = float(c["speed_mps"])
        zx, xy = np.deg2rad(float(c["zx_deg"])), np.deg2rad(float(c["xy_deg"]))
        self.vel = (self.v * np.cos(xy) * np.cos(zx), self.v * np.sin(xy), self.v * np.cos(xy) * np.sin(zx))
        # standoff = sphere bottom to plate front; the deck's gap is the sphere-centre height
        self.standoff = max(float(c["gap_m"]) - R_PROJ, 2 * DX) if c["gap_m"] else 2 * DX
        self.case = c["case"]
        super().__init__(fname="impact_abstrao")

    def create_particles(self):
        x, y, z = np.mgrid[0:PLATE_T + DX:DX, -PLATE_HALF:PLATE_HALF + DX:DX, -PLATE_HALF:PLATE_HALF + DX:DX]
        plate = particles("plate", x.ravel(), y.ravel(), z.ravel())
        plate.v[:] = 0.0
        x, y, z = (a.ravel() for a in np.mgrid[-R_PROJ:R_PROJ + 1e-6:DX, -R_PROJ:R_PROJ + 1e-6:DX,
                                                -R_PROJ:R_PROJ + 1e-6:DX])
        keep = np.flatnonzero(x * x + y * y + z * z <= R_PROJ * R_PROJ)
        x, y, z = x[keep] - (R_PROJ + self.standoff), y[keep], z[keep]
        one = np.ones_like(x)
        proj = particles("projectile", x, y, z, u=one * self.vel[0], v=one * self.vel[1], w=one * self.vel[2])
        print(f"case {self.case}: {len(plate.x)} plate + {len(x)} projectile particles, "
              f"V={self.v:.0f} axial={self.vel[0]:.0f} m/s, standoff {self.standoff * 1e3:.3f} mm")
        return [plate, proj]

    def create_solver(self):   # dt, tf and output frequency come from the command line
        return Solver(kernel=Gaussian(dim=3), dim=3,
                      integrator=EPECIntegrator(projectile=SolidMechStep(), plate=SolidMechStep()))

    def create_equations(self):
        both = ["projectile", "plate"]
        each = lambda eq, **kw: [eq(dest="plate", **kw), eq(dest="projectile", **kw)]
        self_src = lambda eq, **kw: [eq(dest=d, sources=[d], **kw) for d in ("plate", "projectile")]
        # the order of the equations matters for bit-identical output: it is the published one
        return [
            Group(equations=each(MieGruneisenEOS, sources=None, gamma=GAMMA0, r0=RHO0, c0=C0, S=S1)
                  + self_src(VelocityGradient3D)
                  + each(VonMisesPlasticity2D, sources=None, flow_stress=Y0)
                  + each(MonaghanArtificialStress, sources=None, eps=ART_STRESS_EPS)),
            Group(equations=each(ContinuityEquation, sources=both)
                  + [MomentumEquationWithStress(dest="projectile", sources=both),
                     MomentumEquationWithStress(dest="plate", sources=both)]
                  + each(EnergyEquationWithStress, sources=both, alpha=AV_ALPHA, beta=AV_BETA, eta=AV_ETA)
                  + each(MonaghanArtificialViscosity, sources=both, alpha=AV_ALPHA, beta=AV_BETA)
                  + each(HookesDeviatoricStressRate, sources=None)
                  + self_src(XSPHCorrection, eps=XSPH_EPS)),
        ]


if __name__ == "__main__":
    case, out = sys.argv[1], sys.argv[2]
    c = read_case(case)
    Impact(c).run(["--directory", out, "--openmp", "--tf", c["tf_s"], "--timestep", c["dt_s"],
                   "--pfreq", c["pfreq"], "--detailed-output"] + sys.argv[3:])
