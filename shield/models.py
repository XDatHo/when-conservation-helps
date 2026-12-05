"""Build any model in the paper from a checkpoint, and step it with one common call."""
from flax import nnx

from shield import checkpoint
from shield.baselines.energy import GENERIC, HNN, DeepEnergy, DissipativeHNN, EnergyConfig
from shield.baselines.gns import GNS, GNSConfig
from shield.baselines.segnn import SEGNN, SEGNNConfig
from shield.model import SHIELD, FreeAccel, ShieldConfig
from shield.multimat import MultiMatConfig, MultiMatSHIELD

FAMILIES = {"strainrate_shield": (SHIELD, ShieldConfig), "gns": (GNS, GNSConfig), "segnn": (SEGNN, SEGNNConfig),
            "hnn": (HNN, EnergyConfig), "dissipative_hnn": (DissipativeHNN, EnergyConfig),
            "generic": (GENERIC, EnergyConfig), "deep_energy": (DeepEnergy, EnergyConfig),
            "shield_freeaccel": (FreeAccel, ShieldConfig),
            "multimat_fsep": (MultiMatSHIELD, MultiMatConfig)}


def load(path):
    """Return (model, meta) for a clean .npz checkpoint."""
    import json, numpy as np
    meta = json.loads(str(np.load(path)["__meta__"]))
    cls, cfg_cls = FAMILIES[meta.get("family", "strainrate_shield")]
    cfg = cfg_cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta.get("config", {}).items()})
    model = cls(cfg, rngs=nnx.Rngs(0))
    checkpoint.load(model, path)
    return model, meta


def step(model, g, s, scales):
    """(acceleration, position, velocity, memory) for any family; GNS and SEGNN carry no memory."""
    if isinstance(model, (GNS, SEGNN)):
        acc, pos, vel = model(g, s)
        return acc, pos, vel, s.memory
    return model(g, s, scales)
