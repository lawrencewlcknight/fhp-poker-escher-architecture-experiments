"""Read-only native checkpoint extraction and exact replay sufficient statistics."""
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from experiments.fhp.exp38_fhp_strength_critic2500_48h import contract as source
from experiments.fhp.exp4_fhp_average_policy_audit.data import Groups, group_diagnostics
from fhp_escher.checkpointing import load_checkpoint_payload, sha256_file
from fhp_escher.features import encoder_from_metadata
from .config import SOURCE_RUN


def metadata(worker, seed):
    return source.validate_metadata({n: (Path(worker)/n).read_bytes()
                                    for n in source.METADATA_FILES}, seed=seed, hours=48)


def fetch_source(bucket, seed, directory):
    started = perf_counter()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    remote = f"{bucket.rstrip('/')}/{SOURCE_RUN}/workers/{source.worker_name(seed)}"
    for name in source.METADATA_FILES:
        subprocess.run(["gcloud", "storage", "cp", remote+"/"+name, str(directory/name)], check=True)
    data = metadata(directory, seed)
    row = data["checkpoint_manifest.json"][-1]
    for key, folder, hashkey in (("path", "checkpoints", "sha256"),
                                ("training_state_path", "training_states", "training_state_sha256")):
        relative = source.safe_path(row[key], folder)
        path = directory/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or sha256_file(path) != row[hashkey]:
            subprocess.run(["gcloud", "storage", "cp", remote+"/"+relative, str(path)], check=True)
        if sha256_file(path) != row[hashkey]:
            raise ValueError("Source checksum mismatch: "+relative)
    (directory/"staging_receipt.json").write_text(json.dumps(dict(seed=seed,
        staging_seconds=perf_counter()-started, source_worker=remote,
        note="Includes source transfer, metadata validation and staging checksums for this attempt."), indent=2)+"\n")
    return directory


def load_source(worker, seed):
    worker = Path(worker)
    data = metadata(worker, seed)
    row = data["checkpoint_manifest.json"][-1]
    policy = worker/source.safe_path(row["path"], "checkpoints")
    path = worker/source.safe_path(row["training_state_path"], "training_states")
    if sha256_file(policy) != row["sha256"] or sha256_file(path) != row["training_state_sha256"]:
        raise ValueError("Corrupt source checkpoint")
    payload = load_checkpoint_payload(policy)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if (payload.get("audit_synthetic_fixture")
            or state.get("type") != source.LEARNER_NAME+"_full_training_state"
            or state.get("schema_version") != 1 or state.get("seed") != seed
            or state.get("checkpoint_id") != "time_48h"
            or source.digest(state["config"]) != source.CONFIG_SHA256
            or state["solver"]["training_elapsed_seconds"] < 48*3600
            or payload.get("seed") != seed or payload.get("algorithm_id") != source.ALGORITHM_ID
            or payload.get("experiment_id") != 36
            or state["solver"]["num_iteration"] != payload["outer_iteration"]
            or payload["feature_encoder"] != state["strategic_feature_contract"]
            or payload["policy_model"]["type"] != "structured_fhp_mlp_v1"):
        raise ValueError("Policy/replay do not match the pinned Experiment 38 endpoint")
    encoder_from_metadata(payload["feature_encoder"])
    if any(not torch.equal(v, state["average_policy_trainer"]["model"][k])
           for k, v in payload["policy_state_dict"].items()):
        raise ValueError("Source policy and replay-state weights disagree")
    buffer, iteration = state["average_policy_trainer"]["buffer"], state["solver"]["num_iteration"]
    del state
    gc.collect()
    return buffer, iteration, payload, dict(seed=seed, source_run=SOURCE_RUN,
        policy_sha256=row["sha256"], state_sha256=row["training_state_sha256"],
        learner_ref=source.TRAINING_REF, iteration=iteration, checkpoint="time_48h")


@dataclass
class Replay:
    features: np.ndarray
    targets: np.ndarray
    masks: np.ndarray
    weights: np.ndarray


def raw_replay(buffer, iteration, width, gamma=2.):
    size = int(buffer["size"])
    if size <= 0 or iteration <= 0:
        raise ValueError("Empty replay or invalid iteration")
    values = buffer["infostate"]
    if isinstance(values, dict):
        raise ValueError("Pinned rich-AE source must use its native dense replay")
    x = np.asarray(values[:size], dtype=np.float32)
    y = np.asarray(buffer["q_value"][:size], dtype=np.float64)
    m = np.asarray(buffer["q_value_mask"][:size], dtype=np.float32)
    t = np.asarray(buffer["iteration"][:size], dtype=np.float64).reshape(-1)
    if (x.shape != (size, width) or y.shape != (size, 3) or m.shape != y.shape
            or t.shape != (size,) or not all(np.isfinite(a).all() for a in (x, y, m, t))
            or np.any(t < 0) or np.any(t > iteration) or np.any(y < 0)
            or not np.allclose(y.sum(1), 1, atol=1e-5) or not np.isin(m, [0, 1]).all()
            or np.any(m.sum(1) == 0) or np.any(np.abs(y[m == 0]) > 1e-7)):
        raise ValueError("Invalid source policy replay")
    return Replay(x, y.astype(np.float32), m, (2*t/iteration)**gamma)


def group_replay(raw):
    x, first, inverse, counts = np.unique(raw.features, axis=0,
        return_index=True, return_inverse=True, return_counts=True)
    masses = np.zeros(len(x), dtype=np.float64)
    sums = np.zeros((len(x), 3), dtype=np.float64)
    np.add.at(masses, inverse, raw.weights)
    np.add.at(sums, inverse, raw.targets.astype(np.float64)*raw.weights[:, None])
    if np.any(masses <= 0):
        raise ValueError("A grouped target has no positive historical mass")
    masks = raw.masks[first]
    for start in range(0, len(inverse), 65536):
        sl = slice(start, start+65536)
        if not np.array_equal(raw.masks[sl], masks[inverse[sl]]):
            raise ValueError("Legal masks disagree within a group")
    groups = Groups(x, (sums/masses[:, None]).astype(np.float32), masks,
                    masses, counts, len(inverse))
    return groups, inverse


def prepare(buffer, iteration, width, *, smoke=False):
    started = perf_counter()
    raw = raw_replay(buffer, iteration, width)
    validation_seconds = perf_counter()-started
    started = perf_counter()
    groups, inverse = group_replay(raw)
    grouping_seconds = perf_counter()-started
    full = group_diagnostics(groups)
    # Cloud smoke checks the real full-state extraction/grouping, then fits a
    # bounded subset of complete groups, preserving different historical targets.
    if smoke and len(groups.features) > 64:
        chosen = np.random.default_rng(44).choice(len(groups.features), 64, replace=False)
        selected = np.isin(inverse, chosen)
        raw = Replay(*(getattr(raw, k)[selected] for k in ("features", "targets", "masks", "weights")))
        started = perf_counter()
        groups, inverse = group_replay(raw)
        grouping_seconds = perf_counter()-started
    # Raw extraction is common. The incremental grouping cost is charged only
    # to A/C; conducting diagnostics must not charge B for grouping it never uses.
    return raw, groups, inverse, dict(full_source=full, fit_replay=group_diagnostics(groups),
        common_validation_seconds=validation_seconds, grouping_seconds=grouping_seconds,
        scope="Exact encoded-state grouping, not strategic abstraction. No oracle labels or new replay.")
