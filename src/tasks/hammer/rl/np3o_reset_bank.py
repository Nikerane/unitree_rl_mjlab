"""Immutable raw reset inputs for the local N-P3O critic plug-in estimator."""
import hashlib
import torch


BANK_SCHEMA = "np3o_raw_reset_bank_u22_v1"
PROVENANCE = "final_native_reset_post_observation_adapter_before_actions"


def _digest(observations):
    digest = hashlib.sha256()
    for key in sorted(observations):
        value = observations[key].detach().cpu().contiguous()
        digest.update(str((key, tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def seal_bank(obs, critic, count, *, layout):
    observations = {key: obs[key].detach().clone() for key in critic.obs_groups}
    bank = dict(schema=BANK_SCHEMA, provenance=PROVENANCE,
                count=count, observations=observations, sha256=_digest(observations))
    return validate_bank(bank, critic, next(critic.parameters()).device, layout=layout)


def validate_bank(bank, critic, device, *, layout):
    """Validate before checkpoint mutation; bank size need not equal evaluator worlds."""
    if (not isinstance(bank, dict)
            or set(bank) != {"schema", "provenance", "count", "observations", "sha256"}
            or bank["schema"] != BANK_SCHEMA or bank["provenance"] != PROVENANCE
            or type(bank["count"]) is not int or bank["count"] <= 0):
        raise ValueError("missing or invalid N-P3O reset bank")
    obs = bank["observations"]
    if not isinstance(obs, dict) or set(obs) != set(critic.obs_groups):
        raise ValueError("invalid N-P3O reset bank observation keys")
    dtype = next(critic.parameters()).dtype
    for name, value in obs.items():
        if (not torch.is_tensor(value) or value.shape != (bank["count"], layout[name])
                or value.dtype != dtype or not torch.isfinite(value).all()):
            raise ValueError("invalid N-P3O reset bank tensor")
    if sum(value.shape[1] for value in obs.values()) != critic.obs_dim or bank["sha256"] != _digest(obs):
        raise ValueError("N-P3O reset bank shape or digest differs")
    return dict(bank, observations={key: value.detach().to(device).clone() for key, value in obs.items()})
