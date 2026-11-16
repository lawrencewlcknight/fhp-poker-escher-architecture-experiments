"""Sharded paired gameplay using the existing FHP evaluation protocol."""
import hashlib
import json
from pathlib import Path

from experiments.fhp.exp37_fhp_critic_budget_evaluation.execution import run_tasks
from fhp_escher.checkpointing import sha256_file
from fhp_evaluation.rule_agents import PUBLISHED_AGENT_NAMES


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_tasks(policies, config, seed):
    """A's time endpoint is identical to its update endpoint; score it only once."""
    tasks = []
    index = {(r["arm"], r["replicate"], r["endpoint"]): r for r in policies}

    def fields(record, side):
        return {f"policy_{side}_path": str(Path(record["path"]).resolve()),
                f"policy_{side}_name": record["name"], f"policy_{side}_sha256": record["sha256"]}

    def append(record, kind, opponent, deals, shard_size, reference=None):
        for shard, start in enumerate(range(0, deals, shard_size)):
            name = f"{record['name']}_{kind}_{opponent}_{shard:04d}"
            # Common opponent deal/action streams across fitting methods. Direct
            # cells have independent streams, shared within each seat-swapped pair.
            stream = ([seed, record["replicate"], opponent, shard] if kind == "rule" else [seed, name])
            ev_seed = int(digest([config["evaluation_seed_base"], stream])[:15], 16)
            task = dict(task_id=name, kind=kind, opponent=opponent, source_seed=seed,
                arm=record["arm"], replicate=record["replicate"], endpoint=record["endpoint"],
                num_deals=min(shard_size, deals-start), evaluation_seed=ev_seed, **fields(record, "a"))
            if reference:
                task.update(fields(reference, "b"))
            if kind == "lbr":
                task.update(lbr_seed=int(digest([ev_seed, "lbr"])[:15], 16), lbr_rollouts=config["lbr_rollouts"])
            tasks.append(task)

    for record in policies:
        for opponent in PUBLISHED_AGENT_NAMES:
            append(record, "rule", opponent, config["rule_deals"], config["rule_shard_deals"])
        append(record, "lbr", "local_best_response", config["lbr_deals"], config["lbr_shard_deals"])
        if record["arm"] in ("rows", "matched_groups"):
            reference = index[("grouped", record["replicate"], "updates")]
            append(record, "direct_crossplay", "grouped", config["direct_deals"],
                   config["direct_shard_deals"], reference)
        elif record["arm"] == "grouped":
            append(record, "direct_crossplay", "archived", config["direct_deals"],
                   config["direct_shard_deals"], index[("archived", -1, "archived")])
    return tasks


def evaluate(policies, config, seed, directory, fingerprint, workers):
    for row in policies:
        if sha256_file(row["path"]) != row["sha256"]:
            raise ValueError("Policy changed before evaluation")
    tasks = build_tasks(policies, config, seed)
    return run_tasks(tasks, workers, Path(directory), fingerprint)
