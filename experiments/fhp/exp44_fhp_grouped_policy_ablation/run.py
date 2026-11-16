"""Frozen-replay fitting/evaluation worker. Never starts or restores the learner."""
import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import subprocess
import sys
import threading
from time import perf_counter

import numpy as np
import torch

from fhp_escher.checkpointing import CHECKPOINT_TYPE, CHECKPOINT_VERSION, sha256_file
from fhp_escher.features import StructuredFHPMLP
from fhp_escher.game import load_fhp_game, serialisable_game_definition
from experiments.fhp.exp39_fhp_48h_evaluation import rare as known_rare
from .config import ARMS, contract
from .data import fetch_source, load_source, prepare
from .evaluation import evaluate, digest, build_tasks
from .fitting import fit, write_json
from .report import aggregate, collapse


@contextmanager
def uploader(directory):
    """Atomic local writes + regular cloud publication, including optimiser states.

    Transient background upload failures warn rather than throw away computation;
    final publication is checked before SUCCESS is advertised.
    """
    remote = os.environ.get("EXP44_REMOTE_WORKER")
    stop, lock = threading.Event(), threading.Lock()
    last_sync = [float("-inf")]

    def sync(strict=False, force=False):
        if not remote:
            return
        with lock:
            if not (strict or force) and perf_counter()-last_sync[0] < 55:
                return
            result = subprocess.run(["gcloud", "storage", "rsync", "--recursive",
                "--exclude", r"\.tmp$", str(directory), remote], check=False)
            last_sync[0] = perf_counter()
            if result.returncode:
                if strict:
                    raise RuntimeError("Final artifact upload failed; local outputs remain recoverable")
                print("Warning: background artifact upload failed; will retry", flush=True)

    def loop():
        while not stop.wait(60):
            sync()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield sync
    finally:
        stop.set()
        thread.join()
        sync(force=True)


def synthetic_inputs():
    """Actual rich features and architecture, artificial replay: smoke only."""
    from fhp_escher.strategic_features import StrategicFeatureEncoder
    encoder, game, rng = StrategicFeatureEncoder("AE"), load_fhp_game(), np.random.default_rng(44)
    states = []
    while len(states) < 16:
        state = game.new_initial_state()
        while not state.is_terminal() and len(states) < 16:
            if state.is_chance_node():
                outcomes = state.chance_outcomes()
                state.apply_action(int(rng.choice([a for a, _ in outcomes], p=[p for _, p in outcomes])))
            else:
                states.append((encoder.information_state(state), np.asarray(state.legal_actions_mask(), dtype=np.float32)))
                state.apply_action(int(rng.choice(state.legal_actions())))
    features = np.repeat(np.stack([x for x, _ in states]), 3, axis=0)
    masks = np.repeat(np.stack([m for _, m in states]), 3, axis=0)
    targets = rng.random(masks.shape)*masks
    targets /= targets.sum(1)[:, None]
    saved = np.random.get_state()
    try:
        np.random.seed(44)
        with torch.random.fork_rng():
            torch.manual_seed(44)
            model = StructuredFHPMLP(encoder.policy_layout, [192, 192], 3, branch_width=64)
    finally:
        np.random.set_state(saved)
    template = dict(type=CHECKPOINT_TYPE, version=CHECKPOINT_VERSION, game=serialisable_game_definition(),
        seed=0, experiment_id=36, algorithm_id="strategic_ae_critic2500_ucv_escher", outer_iteration=10,
        input_size=encoder.policy_size, num_actions=3, policy_network_layers=[192, 192],
        feature_encoder=encoder.metadata(), policy_model=model.checkpoint_metadata(),
        policy_state_dict=model.state_dict(), audit_synthetic_fixture=True)
    buffer = dict(size=len(features), infostate=features, q_value=targets.astype(np.float32),
        q_value_mask=masks, iteration=rng.integers(1, 11, (len(features), 1)))
    return buffer, 10, template, dict(seed=0, synthetic=True)


def rare_results(policies, directory, panel_path, fingerprint):
    panel = known_rare.load_panel(Path(panel_path))
    (directory/"rare_panel.json").write_bytes(Path(panel_path).read_bytes())
    results = []
    for record in policies:
        path = directory/"rare_results"/(record["name"]+".json")
        identity = dict(fingerprint=fingerprint, policy_sha256=record["sha256"],
                        panel_sha256=known_rare.PANEL_SHA256)
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["identity"] != identity or digest(saved["result"]) != saved["result_digest"]:
                raise ValueError("Rare-state cache mismatch")
            result = saved["result"]
        else:
            result = known_rare.base.assess(dict(checkpoint_path=record["path"],
                checkpoint_sha256=record["sha256"], experiment=record["name"], seed=record["seed"]), panel)
            write_json(path, dict(identity=identity, result=result, result_digest=digest(result)))
        results.append(dict(result, arm=record["arm"], replicate=record["replicate"], endpoint=record["endpoint"],
            scope=known_rare.SCOPE))
    return results


def worker(source, output, seed, panel_path, *, smoke=False, workers=12, synthetic=False):
    cfg = contract(smoke)
    if seed not in cfg["seeds"] or not 1 <= workers <= 16 or (synthetic and not smoke):
        raise ValueError("Invalid worker contract")
    torch.set_num_threads(cfg["fitting_threads"])
    directory = Path(output)/"workers"/f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with uploader(directory) as sync:
        buffer, iteration, template, provenance = synthetic_inputs() if synthetic else load_source(source, seed)
        staging_seconds = perf_counter()-started
        code_digest = hashlib.sha256(b"".join(p.name.encode()+p.read_bytes()
            for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()
        manifest = dict(config=cfg, seed=seed, provenance=provenance, code_digest=code_digest,
            workflow_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            python=sys.version, torch=torch.__version__, numpy=np.__version__, evaluation_workers=workers,
            rare_panel_sha256=known_rare.PANEL_SHA256)
        manifest_path = directory/"manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Existing run has different inputs/code/runtime; choose a new RUN_ID")
        write_json(manifest_path, manifest)
        fingerprint = digest(manifest)
        if (directory/"SUCCESS.json").exists():
            success = json.loads((directory/"SUCCESS.json").read_text())
            if success["fingerprint"] != fingerprint or any(digest(json.loads((directory/name).read_text())) != value
                    for name, value in success["artifacts"].items()):
                raise ValueError("Corrupt completed worker outputs")
            return
        raw, groups, inverse, replay_info = prepare(buffer, iteration, template["input_size"], smoke=smoke)
        del buffer
        gc.collect()
        replay_path = directory/"replay_diagnostics.json"
        if replay_path.exists():
            prior = json.loads(replay_path.read_text())
            if prior["full_source"] != replay_info["full_source"] or prior["fit_replay"] != replay_info["fit_replay"]:
                raise ValueError("Replay statistics changed on resume")
            replay_info = prior  # Keep original accounting across retries.
        write_json(replay_path, replay_info)
        archived = directory/"archived.pkl"
        if not archived.exists():
            with archived.with_suffix(".tmp").open("wb") as stream:
                pickle.dump(template, stream, protocol=pickle.HIGHEST_PROTOCOL)
            archived.with_suffix(".tmp").replace(archived)
        policies = [dict(name="archived", arm="archived", replicate=-1, endpoint="archived",
            seed=seed, path=str(archived.resolve()), sha256=sha256_file(archived))]
        fits, fit_start = [], perf_counter()
        for replicate in range(cfg["fit_replicates"]):
            time_budget = None
            # A must precede B/C to define the time budget. Alternate B/C order
            # across source/replicate to limit systematic thermal/order effects.
            alternatives = list(ARMS[1:])
            if (seed+replicate) % 2:
                alternatives.reverse()
            for arm in ["grouped", *alternatives]:
                cost = replay_info["common_validation_seconds"]
                if arm != "rows":
                    cost += replay_info["grouping_seconds"]
                target = directory/"fits"/f"rep_{replicate}"/arm
                endpoints = fit(raw, groups, inverse, template, config=cfg, seed=seed,
                    replicate=replicate, arm=arm, directory=target,
                    preprocessing_seconds=cost, time_budget=time_budget, on_progress=sync)
                fits.extend(endpoints.values())
                if arm == "grouped":
                    time_budget = endpoints["updates"]["fitting_seconds"]
                for endpoint in cfg["endpoints"]:
                    if arm == "grouped" and endpoint == "time":
                        continue
                    path = target/(endpoint+".pkl")
                    policies.append(dict(name=f"{arm}_r{replicate}_{endpoint}", arm=arm, seed=seed,
                        replicate=replicate, endpoint=endpoint, path=str(path.resolve()),
                        sha256=endpoints[endpoint]["policy_sha256"]))
        fitting_wall_seconds = perf_counter()-fit_start
        write_json(directory/"fits.json", fits)
        write_json(directory/"policy_index.json", policies)
        del raw, groups, inverse, template
        gc.collect()
        torch.set_num_threads(1)
        eval_started = perf_counter()
        results = evaluate(policies, cfg, seed, directory/"evaluation_tasks", fingerprint, workers)
        if len(results) != len(build_tasks(policies, cfg, seed)):
            raise ValueError("Incomplete evaluation")
        write_json(directory/"evaluation_summary.json", collapse(results))
        evaluation_seconds = perf_counter()-eval_started
        rare_started = perf_counter()
        write_json(directory/"rare_summary.json", rare_results(policies, directory, panel_path, fingerprint))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(directory/"resources.json", dict(seed=seed, source_read_seconds=staging_seconds,
            source_staging=(json.loads((Path(source)/"staging_receipt.json").read_text())
                if source is not None and (Path(source)/"staging_receipt.json").exists() else None),
            fitting_wall_seconds_this_attempt=fitting_wall_seconds, evaluation_wall_seconds_this_attempt=evaluation_seconds,
            rare_wall_seconds_this_attempt=perf_counter()-rare_started,
            total_worker_seconds_this_attempt=perf_counter()-started,
            peak_parent_rss_mib=peak/(1024**2 if sys.platform == "darwin" else 1024),
            note="Parent peak excludes subprocesses; Batch VM resource snapshots include evaluation workers and staging. Attempt wall times include checkpoint/upload overhead; resumed fit counters exclude recomputation/setup on retries. Fitting totals and their component timers overlap; virtual per-extraction preprocessing charges are not extra physical wall time."))
        sync(strict=True)
        names = ("fits.json", "policy_index.json", "evaluation_summary.json", "rare_summary.json",
                 "replay_diagnostics.json", "resources.json", "rare_panel.json")
        write_json(directory/"SUCCESS.json", dict(fingerprint=fingerprint, seed=seed, smoke=smoke,
            artifacts={name: digest(json.loads((directory/name).read_text())) for name in names}))
        sync(strict=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("worker", "aggregate", "smoke-local"):
        p = commands.add_parser(action)
        p.add_argument("--output-root", type=Path, required=True)
        if action == "worker":
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--source-worker", type=Path, required=True)
        if action != "aggregate":
            p.add_argument("--rare-panel", type=Path, required=True)
            p.add_argument("--evaluation-workers", type=int, default=12)
        p.add_argument("--smoke", action="store_true")
    p = commands.add_parser("fetch-source")
    p.add_argument("--bucket", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--directory", type=Path, required=True)
    commands.add_parser("contract")
    args = parser.parse_args(argv)
    if args.action == "contract":
        print(json.dumps(contract(), indent=2))
    elif args.action == "fetch-source":
        fetch_source(args.bucket, args.seed, args.directory)
    elif args.action == "aggregate":
        aggregate(args.output_root, args.smoke)
        print(f"Analysis complete: {args.output_root/'analysis'}", flush=True)
    elif args.action == "smoke-local":
        worker(None, args.output_root, 0, args.rare_panel, smoke=True, workers=args.evaluation_workers, synthetic=True)
        aggregate(args.output_root, True)
        print(f"SMOKE ONLY complete: {args.output_root/'analysis'}", flush=True)
    else:
        worker(args.source_worker, args.output_root, args.seed, args.rare_panel,
               smoke=args.smoke, workers=args.evaluation_workers)


if __name__ == "__main__":
    main()
