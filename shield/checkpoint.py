"""Save and load model weights as a flat .npz (one array per parameter path)."""
import json

import jax.numpy as jnp
import numpy as np
from flax import nnx, traverse_util


def _flat(model):
    out = {}
    for path, var in nnx.to_flat_state(nnx.state(model, nnx.Param)):
        key = "/".join(str(p) for p in path)
        if isinstance(var.value, dict):          # e3nn parameter trees
            for sub, v in traverse_util.flatten_dict(var.value, sep="/").items():
                out[f"{key}//{sub}"] = np.asarray(v)
        else:
            out[key] = np.asarray(var.value)
    return out


def save(model, path, meta=None):
    np.savez(path, **_flat(model), __meta__=json.dumps(meta or {}))


def load(model, path):
    data = np.load(path)
    for path_, var in nnx.to_flat_state(nnx.state(model, nnx.Param)):
        key = "/".join(str(p) for p in path_)
        if isinstance(var.value, dict):
            subs = {k.split("//", 1)[1]: jnp.asarray(data[k]) for k in data.files if k.startswith(key + "//")}
            var.value = traverse_util.unflatten_dict(subs, sep="/")
        else:
            assert data[key].shape == var.value.shape, key
            var.value = jnp.asarray(data[key])
        nnx.update(model, nnx.from_flat_state([(path_, var)]))
    return json.loads(str(data["__meta__"]))
