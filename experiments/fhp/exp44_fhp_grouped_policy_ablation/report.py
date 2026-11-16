"""Cluster by source trajectory, not hands or fitting restarts."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from .config import contract
from .evaluation import digest
from .fitting import write_json


def interval(values, confidence=.95):
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Missing/nonfinite source measurements")
    mean = float(values.mean())
    se = float(values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else None
    delta = float(t.ppf((1+confidence)/2, len(values)-1)*se) if se is not None else None
    return dict(mean=mean, source_seeds=len(values), se=se,
        ci_low=None if delta is None else mean-delta, ci_high=None if delta is None else mean+delta,
        confidence=confidence)


def collapse(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["source_seed"], row["replicate"], row["arm"], row["endpoint"], row["kind"], row["opponent"])
        groups[key].append(row)
    result = []
    for key, shards in sorted(groups.items()):
        n = sum(r["num_deal_pairs"] for r in shards)
        mean = sum(r["mean_mbb_per_hand"]*r["num_deal_pairs"] for r in shards)/n
        # Independent shards for this fixed policy matchup. Not a training CI.
        se = float(np.sqrt(sum((r["se_mbb_per_hand"]*r["num_deal_pairs"])**2 for r in shards))/n)
        result.append(dict(zip(("seed", "replicate", "arm", "endpoint", "kind", "opponent"), key),
            mean=mean, deal_pairs=n, conditional_deal_se=se,
            conditional_deal_ci95=[mean-1.96*se, mean+1.96*se]))
    return result


def summarise(rows):
    # Average fitting replicates within each independently trained source first.
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["arm"], row["endpoint"], row["kind"], row["opponent"])
        groups[key][row["seed"]].append(row["mean"])
    return [dict(zip(("arm", "endpoint", "kind", "opponent"), key),
                 **interval([np.mean(v) for v in seeds.values()]),
                 per_source={str(s): float(np.mean(v)) for s, v in seeds.items()})
            for key, seeds in sorted(groups.items())]


def aggregate(root, smoke=False):
    root, cfg = Path(root), contract(smoke)
    fits, matches, manifests, resources, rare, replay = [], [], [], [], [], []
    for seed in cfg["seeds"]:
        worker = root/"workers"/f"seed_{seed}"
        manifest = json.loads((worker/"manifest.json").read_text())
        success = json.loads((worker/"SUCCESS.json").read_text())
        if manifest["config"] != cfg or manifest["seed"] != seed or success["fingerprint"] != digest(manifest):
            raise ValueError("Worker completion does not match the frozen contract")
        for name, expected in success["artifacts"].items():
            body = json.loads((worker/name).read_text())
            if digest(body) != expected:
                raise ValueError("Incomplete/corrupt result: "+name)
        fit_rows = json.loads((worker/"fits.json").read_text())
        expected = {(a, r, e) for a in cfg["arms"] for r in range(cfg["fit_replicates"]) for e in cfg["endpoints"]}
        if {(r["arm"], r["replicate"], r["endpoint"]) for r in fit_rows} != expected or len(fit_rows) != len(expected):
            raise ValueError("Missing or duplicate fitting endpoints")
        for rep in range(cfg["fit_replicates"]):
            hashes = {r["initial_sha256"] for r in fit_rows if r["replicate"] == rep}
            if len(hashes) != 1:
                raise ValueError("Unmatched initial weights")
        manifests.append(manifest)
        fits.extend(fit_rows)
        matches.extend(json.loads((worker/"evaluation_summary.json").read_text()))
        rare.extend(json.loads((worker/"rare_summary.json").read_text()))
        resources.append(json.loads((worker/"resources.json").read_text()))
        replay.append(dict(seed=seed, **json.loads((worker/"replay_diagnostics.json").read_text())))
    summaries = summarise(matches)
    panel = defaultdict(list)
    for r in matches:
        if r["kind"] == "rule":
            panel[(r["seed"], r["replicate"], r["arm"], r["endpoint"])].append(r["mean"])
    panel_rows = [dict(seed=k[0], replicate=k[1], arm=k[2], endpoint=k[3], kind="rule_panel", opponent="panel",
                       mean=float(np.mean(v))) for k, v in panel.items()]
    rare_rows = []
    for r in rare:
        for group, metrics in r["metrics"].items():
            for metric in ("mean_fold_probability", "mean_gap_bb", "p95_gap_bb", "max_gap_bb"):
                if metric in metrics:
                    rare_rows.append(dict(seed=r["seed"], replicate=r["replicate"], arm=r["arm"], endpoint=r["endpoint"],
                        kind=metric, opponent=group, mean=metrics[metric]))
    # Same-replicate common-opponent differences; do not claim a paired deal CI.
    paired = []
    index = {(r["seed"], r["replicate"], r["arm"], r["endpoint"], r["kind"], r["opponent"]): r for r in matches}
    for r in matches:
        if r["arm"] not in ("rows", "matched_groups") or r["kind"] == "direct_crossplay":
            continue
        base = index[(r["seed"], r["replicate"], "grouped", "updates", r["kind"], r["opponent"])]
        paired.append(dict(r, mean=r["mean"]-base["mean"]))
    result = dict(config=cfg, status="smoke_only" if smoke else "complete", summaries=summaries,
        paired_common_opponent_differences=summarise(paired), matches=matches, fits=fits,
        rare=rare, rare_summaries=summarise(rare_rows), rule_panel_summaries=summarise(panel_rows),
        resources=resources, manifests=manifests, replay=replay,
        interpretation="Policy extraction from fixed retained replay, not changes to regret learning; no exact average-strategy oracle or Nash claim. No automatic winner or equivalence declaration. Three source trajectories; fitting replicates are nested. Replay fidelity is in-sample. Rare positions are previously examined diagnostics, not fresh holdout evidence.")
    output = root/"analysis"
    output.mkdir(parents=True, exist_ok=True)
    (output/"rare_panel.json").write_bytes((root/"workers"/f"seed_{cfg['seeds'][0]}"/"rare_panel.json").read_bytes())
    write_json(output/"summary.json", result)
    direct = [r for r in summaries if r["kind"] == "direct_crossplay"]
    lines = ["# Experiment 44 — grouped policy fitting on the strongest FHP reference", "",
        "SMOKE ONLY — not scientific evidence." if smoke else result["interpretation"], "",
        "Positive head-to-head payoff favours the listed arm; units are mbb/hand. Intervals are exploratory source-seed t intervals after averaging fitting replicates within source.", "",
        "| Arm | Budget | Opponent | Mean | 95% source interval |", "|---|---|---|---:|---|"]
    for r in direct:
        bounds = "not estimable" if r["ci_low"] is None else f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]"
        lines.append(f"| {r['arm']} | {r['endpoint']} | {r['opponent']} | {r['mean']:.2f} | {bounds} |")
    lines += ["", "## Supporting measurements", "",
        "| Arm | Budget | Rule panel (higher better) | LBR payoff (lower better) |", "|---|---|---:|---:|"]
    lbr_index = {(r["arm"], r["endpoint"]): r for r in summaries if r["kind"] == "lbr"}
    for r in result["rule_panel_summaries"]:
        lbr = lbr_index[(r["arm"], r["endpoint"])]
        lines.append(f"| {r['arm']} | {r['endpoint']} | {r['mean']:.2f} | {lbr['mean']:.2f} |")
    lines += ["", "## Rare-state diagnostic losses", "",
        "Previously examined positions only. Values are conditional BB losses, not ordinary-game loss rates.", "",
        "| Arm | Budget | Position group | Mean conditional loss (BB) |", "|---|---|---|---:|"]
    for r in result["rare_summaries"]:
        if r["kind"] == "mean_gap_bb" and r["opponent"].endswith("/all"):
            lines.append(f"| {r['arm']} | {r['endpoint']} | {r['opponent']} | {r['mean']:.4f} |")
    lines += ["", "Primary: rows versus grouped at 20,000 updates. All other contrasts are secondary, not independently selected winners. LBR is restricted exploiter payoff (lower better). Conditional deal uncertainty and per-fitting-replicate results are retained in summary.json; they do not replace source-seed uncertainty.",
        "", "The equal-time budget includes extraction/validation, arm-specific grouping, model/optimiser/sampler setup and SGD. Diagnostics, checkpoint I/O, staging and evaluation are reported separately. Grouping cost is charged per extraction, without amortising it across fitting replicates. Time-matched endpoints can overshoot by one optimiser update, or by setup if setup alone exceeds the budget; actual times and updates are retained.",
        "", "The original Experiment 38 policies are unchanged. The fresh grouped control is compared with its original archived policy; all candidates use matched fresh weights and empty optimiser states. No training trajectory is resumed."]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for i, r in enumerate(direct):
        ax.plot(r["mean"], i, "o", color="navy")
        if r["ci_low"] is not None:
            ax.hlines(i, r["ci_low"], r["ci_high"], color="navy")
    ax.axvline(0, color="grey", linestyle="--")
    ax.set(yticks=range(len(direct)), yticklabels=[f"{r['arm']} / {r['endpoint']} vs {r['opponent']}" for r in direct],
           xlabel="mbb/hand (positive favours listed arm)", title="Grouped-fitting ablation"+(" — SMOKE" if smoke else ""))
    fig.savefig(output/"head_to_head.png", dpi=180)
    plt.close(fig)
    write_json(output/"SUCCESS.json", dict(status=result["status"], experiment_id=44, summary_sha256=digest(result)))
    return result
