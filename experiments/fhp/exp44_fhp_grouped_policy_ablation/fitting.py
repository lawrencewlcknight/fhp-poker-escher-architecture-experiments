"""Three unbiased SGD estimators, matched resets and durable fitting endpoints."""
from copy import deepcopy
import json
from pathlib import Path
import pickle
import random
from time import perf_counter

import numpy as np
import torch

from experiments.fhp.exp4_fhp_average_policy_audit.fitting import write_json, state_hash, diagnostics
from fhp_escher.checkpointing import sha256_file
from fhp_escher.features import FeatureLayout, StructuredFHPMLP
from .config import ARMS


def fresh_model(template, seed):
    meta = template["policy_model"]
    layout = FeatureLayout(**meta["layout"])
    saved = np.random.get_state()
    try:
        np.random.seed(seed)  # Sonnet initialisation also uses SciPy/NumPy.
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return StructuredFHPMLP(layout, meta["hidden_layers"], meta["output_size"],
                                    branch_width=meta["branch_width"])
    finally:
        np.random.set_state(saved)


class Sampler:
    def __init__(self, raw, groups, inverse, arm, seed, batch_size):
        if arm not in ARMS:
            raise ValueError(arm)
        self.raw, self.groups, self.arm = raw, groups, arm
        self.group_rng = random.Random(seed)
        self.target_rng = np.random.default_rng(seed+1)
        self.size = len(raw.features) if arm == "rows" else len(groups.features)
        self.batch_size = min(self.size, batch_size)
        if arm == "matched_groups":
            self.order = np.argsort(inverse, kind="stable")
            self.ends = np.cumsum(groups.counts)
            self.starts = self.ends-groups.counts
            # One global monotone CDF supports vectorised within-group draws.
            self.cdf = np.cumsum(raw.weights[self.order], dtype=np.float64)
            self.lo = np.where(self.starts > 0, self.cdf[np.maximum(self.starts-1, 0)], 0.)
            self.hi = self.cdf[self.ends-1]

    def state(self):
        return dict(group=self.group_rng.getstate(), target=deepcopy(self.target_rng.bit_generator.state))

    def restore(self, state):
        self.group_rng.setstate(state["group"])
        self.target_rng.bit_generator.state = state["target"]

    def sample(self):
        ids = (np.arange(self.size) if self.batch_size == self.size else
               np.asarray(self.group_rng.sample(range(self.size), self.batch_size)))
        if self.arm == "rows":
            return self.raw.features[ids], self.raw.targets[ids], self.raw.masks[ids], self.raw.weights[ids]
        weights = self.groups.masses[ids]*len(self.groups.features)/self.groups.rows
        targets = self.groups.targets[ids]
        if self.arm == "matched_groups":
            draws = self.lo[ids]+self.target_rng.random(len(ids))*(self.hi[ids]-self.lo[ids])
            positions = np.searchsorted(self.cdf, draws, side="right")
            positions = np.clip(positions, self.starts[ids], self.ends[ids]-1)
            targets = self.raw.targets[self.order[positions]]
        return self.groups.features[ids], targets, self.groups.masks[ids], weights


def loss_for(model, batch):
    x, targets, masks, weights = (torch.as_tensor(v, dtype=torch.float32) for v in batch)
    logits = model(x).masked_fill(masks != 1, -1e20)
    return (-(targets*torch.log_softmax(logits, -1)).sum(1)*weights).mean()


def save_policy(template, model, path, identity):
    payload = dict(template, experiment_id=44, experiment_name="exp44_fhp_grouped_policy_ablation",
        algorithm_id="exp44_"+identity["arm"],
        policy_state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        offline_fitting=identity)
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def fit(raw, groups, inverse, template, *, config, seed, replicate, arm,
        directory, preprocessing_seconds, time_budget=None, on_progress=None):
    """One path saves both update- and time-matched endpoints; never test-selects.

    Time is measured only around preprocessing, model/optimiser/sampler setup and
    SGD. Saving/diagnostics are separately timed. An indivisible optimiser update
    may cross the time target: its overshoot and actual update count are reported.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if arm != "grouped" and (time_budget is None or not np.isfinite(time_budget) or time_budget <= 0):
        raise ValueError("Alternative fits require the measured grouped reference budget")
    init_seed = config["initialisation_seed_base"]+seed*100+replicate
    sample_seed = config["sampling_seed_base"]+seed*100+replicate
    started = perf_counter()
    model = fresh_model(template, init_seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    sampler = Sampler(raw, groups, inverse, arm, sample_seed, config["batch_size"])
    setup_seconds = perf_counter()-started
    identity = dict(config=config, seed=seed, replicate=replicate, arm=arm,
        initialisation_seed=init_seed, initial_sha256=state_hash(model), time_budget=time_budget)
    lock = directory/"fit_contract.json"
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise ValueError("Fit resume identity differs; use a new output run")
    write_json(lock, identity)
    result_path, resume_path = directory/"metrics.json", directory/"resume.pt"
    endpoints = json.loads(result_path.read_text()) if result_path.exists() else {}
    if not set(endpoints).issubset({"updates", "time"}):
        raise ValueError("Unexpected saved fitting endpoint")
    for endpoint, row in endpoints.items():
        if sha256_file(directory/(endpoint+".pkl")) != row["policy_sha256"]:
            raise ValueError("Corrupt fitted endpoint")
    if set(endpoints) == {"updates", "time"}:
        return endpoints
    step, seconds, reporting_seconds = 0, preprocessing_seconds+setup_seconds, 0.
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Optimizer resume contract mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler.restore(saved["sampler"])
        step, seconds, reporting_seconds = saved["step"], saved["seconds"], saved["reporting_seconds"]
        setup_seconds, preprocessing_seconds = saved["setup_seconds"], saved["preprocessing_seconds"]
    # If an endpoint was uploaded just before its resume state, repeat the
    # deterministic prefix; do not turn its weights into a warm-started fit.
    latest_saved_step = max((r["updates"] for r in endpoints.values()), default=0)

    def persist():
        nonlocal reporting_seconds
        start = perf_counter()
        temporary = resume_path.with_suffix(".tmp")
        torch.save(dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
            sampler=sampler.state(), step=step, seconds=seconds, reporting_seconds=reporting_seconds,
            setup_seconds=setup_seconds, preprocessing_seconds=preprocessing_seconds), temporary)
        temporary.replace(resume_path)
        reporting_seconds += perf_counter()-start
        if on_progress:
            on_progress()

    def endpoint(name, budget):
        nonlocal reporting_seconds
        if name in endpoints:
            return
        start = perf_counter()
        row = dict(arm=arm, seed=seed, replicate=replicate, endpoint=name, updates=step,
            initial_sha256=identity["initial_sha256"], preprocessing_seconds=preprocessing_seconds,
            setup_seconds=setup_seconds, fitting_seconds=seconds,
            time_target_seconds=budget, time_overshoot_seconds=max(0., seconds-budget) if budget else 0.,
            processed_examples=step*sampler.batch_size)
        save_policy(template, model, directory/(name+".pkl"), row)
        row["policy_sha256"] = sha256_file(directory/(name+".pkl"))
        # Descriptive fit fidelity on retained replay, NOT held-out performance.
        row["replay_diagnostics"] = diagnostics(model, groups)
        reporting_seconds += perf_counter()-start
        row["reporting_seconds_so_far"] = reporting_seconds
        endpoints[name] = row
        write_json(result_path, endpoints)

    while set(endpoints) != {"updates", "time"}:
        if arm != "grouped" and seconds >= time_budget and step >= latest_saved_step:
            endpoint("time", time_budget)
        if step >= config["updates"]:
            endpoint("updates", None)
            if arm == "grouped":
                # Exactly the same A checkpoint is the reference for both cuts.
                endpoint("time", seconds)
        if set(endpoints) == {"updates", "time"}:
            break
        started = perf_counter()
        loss = loss_for(model, sampler.sample())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {arm} loss at {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        seconds += perf_counter()-started
        if step % config["resume_every_updates"] == 0:
            print(f"seed={seed} fit={replicate} arm={arm} updates={step} seconds={seconds:.1f} loss={loss.item():.6g}", flush=True)
            persist()
    persist()
    return endpoints
