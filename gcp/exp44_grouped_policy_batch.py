#!/usr/bin/env python3
"""Dependency-free Batch transport/controller for the Experiment 44 ablation."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcp import exp1_grouped_wide_batch as base
from experiments.fhp.exp38_fhp_strength_critic2500_48h import contract as source
from experiments.fhp.exp44_fhp_grouped_policy_ablation.config import MODULE, SOURCE_RUN

PANEL_RUN = "exp37-critic-compare-20261019-222256"
PANEL_SHA = "092dcd1c88d40037df03afe0441cbc03d297cca9d4ed06e18bec6d7af642f2f4"


def cloud(*args):
    return subprocess.check_output(["gcloud", "storage", *args])


def preflight(args, read=cloud):
    receipts = []
    for seed in source.SEEDS:
        uri = f"{args.bucket_root}/{SOURCE_RUN}/workers/{source.worker_name(seed)}"
        raw = {name: read("cat", uri+"/"+name) for name in source.METADATA_FILES}
        data = source.validate_metadata(raw, seed=seed, hours=48)
        row = data["checkpoint_manifest.json"][-1]
        obj = json.loads(read("objects", "describe", uri+"/"+row["training_state_path"], "--format=json"))
        if int(obj.get("size", 0)) != row["training_state_size_bytes"]:
            raise ValueError("Source restart-state object missing or truncated")
        policy = json.loads(read("objects", "describe", uri+"/"+row["path"], "--format=json"))
        if int(policy.get("size", 0)) <= 0:
            raise ValueError("Missing source playable policy")
        receipts.append(dict(seed=seed, worker=uri, state_sha256=row["training_state_sha256"],
            state_size=int(obj["size"]), state_generation=obj.get("generation"),
            policy_sha256=row["sha256"], metadata_sha256={k: hashlib.sha256(v).hexdigest() for k, v in raw.items()}))
    panel = read("cat", f"{args.bucket_root}/{PANEL_RUN}/analysis/rare_panel.json")
    if hashlib.sha256(panel).hexdigest() != PANEL_SHA:
        raise ValueError("Previously published rare panel checksum mismatch")
    return dict(experiment_id=44, source_run=SOURCE_RUN, workflow_ref=args.repo_ref,
                sources=receipts, rare_panel_sha256=PANEL_SHA)


def arglist(args):
    return [item for key in ("run_id", "bucket_root", "service_account", "repo_ref", "project_id", "region", "repo_url", "parallelism")
            for item in ("--"+key.replace("_", "-"), str(getattr(args, key)))]


def script(args, kind):
    if kind == "controller":
        command = shlex.join(["python3", "gcp/exp44_grouped_policy_batch.py", "orchestrate", *arglist(args)])
        if args.resume:
            command += " --resume"
        return f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y git ca-certificates python3
git clone {shlex.quote(args.repo_url)} /workspace/exp44-controller
cd /workspace/exp44-controller
git checkout --detach {shlex.quote(args.repo_ref)}
exec {command}
'''
    bootstrap = base._bootstrap(args).replace("exp1-fhp", "exp44-fit").replace("git clone --filter=blob:none", "git clone")
    if kind in ("smoke", "train"):
        smoke = kind == "smoke"
        prefix = '$BUCKET_ROOT/$RUN_ID/smoke' if smoke else '$BUCKET_ROOT/$RUN_ID'
        seed = "0" if smoke else "${BATCH_TASK_INDEX:?Missing task index}"
        action = f'''
SEED="{seed}"
export EXP44_REMOTE_WORKER="{prefix}/workers/seed_$SEED"
mkdir -p "$OUTPUT_ROOT/workers/seed_$SEED"
if gcloud storage ls "$EXP44_REMOTE_WORKER/manifest.json" >/dev/null 2>&1; then
  gcloud storage rsync --recursive "$EXP44_REMOTE_WORKER" "$OUTPUT_ROOT/workers/seed_$SEED"
fi
python -m {MODULE} fetch-source --bucket "$BUCKET_ROOT" --seed "$SEED" --directory "$WORK_ROOT/source"
gcloud storage cp "$BUCKET_ROOT/{PANEL_RUN}/analysis/rare_panel.json" "$WORK_ROOT/rare_panel.json"
python -m {MODULE} worker --source-worker "$WORK_ROOT/source" --output-root "$OUTPUT_ROOT" \\
  --seed "$SEED" --rare-panel "$WORK_ROOT/rare_panel.json" --evaluation-workers 12 {"--smoke" if smoke else ""}
'''
        wrapped = base._diagnostic_wrapper(action, '$OUTPUT_ROOT/diagnostics/seed_${BATCH_TASK_INDEX:-0}',
            f'{prefix}/diagnostics/seed_${{BATCH_TASK_INDEX:-0}}', 60000)
        wrapped = wrapped.replace('  exit "$exit_code"',
            '  gcloud storage rsync --recursive --exclude=\'\\.tmp$\' "$OUTPUT_ROOT/workers/seed_${BATCH_TASK_INDEX:-0}" "$EXP44_REMOTE_WORKER" || true\n  exit "$exit_code"')
    else:
        wrapped = f'''
mkdir -p "$OUTPUT_ROOT/workers"
gcloud storage rsync --recursive --exclude='evaluation_tasks/|\\.(pt|pkl)$' \\
  "$BUCKET_ROOT/$RUN_ID/workers" "$OUTPUT_ROOT/workers"
python -m {MODULE} aggregate --output-root "$OUTPUT_ROOT"
gcloud storage rsync --recursive "$OUTPUT_ROOT/analysis" "$BUCKET_ROOT/$RUN_ID/analysis"
'''
    return "#!/usr/bin/env bash\nset -Eeuo pipefail\n"+bootstrap+"\nexport OMP_NUM_THREADS=8 MKL_NUM_THREADS=8\n"+wrapped+"\n"


def build_job(args, kind):
    count = 3 if kind == "train" else 1
    controller = kind == "controller"
    duration = {"smoke": 14400, "train": 259200, "aggregate": 7200,
                "controller": 259200*((3+args.parallelism-1)//args.parallelism)+21600}[kind]
    return dict(taskGroups=[dict(taskCount=count, parallelism=min(args.parallelism, count), taskCountPerNode=1,
        taskSpec=dict(runnables=[dict(script=dict(text=script(args, kind)))],
            computeResource=dict(cpuMilli=1000 if controller else 16000, memoryMib=1500 if controller else 60000),
            maxRunDuration=f"{duration}s", maxRetryCount=0))],
        allocationPolicy=dict(serviceAccount=dict(email=args.service_account),
            instances=[dict(policy=dict(machineType="e2-small" if controller else "n2-standard-16",
                provisioningModel="STANDARD", bootDisk=dict(sizeGb=30 if controller else 150, type="pd-balanced")))]),
        logsPolicy=dict(destination="CLOUD_LOGGING"), labels=dict(experiment="exp44-fhp-grouping", stage=kind))


def job_state(args, name):
    result = subprocess.run(["gcloud", "batch", "jobs", "describe", name, "--project", args.project_id,
        "--location", args.region, "--format=value(status.state)"], capture_output=True, text=True)
    if result.returncode:
        if "NOT_FOUND" in result.stderr or "not found" in result.stderr.lower():
            return None
        raise RuntimeError(result.stderr)  # Authentication/network failure is not absence.
    return result.stdout.strip()


def submit(args, name, kind):
    with tempfile.TemporaryDirectory(prefix="exp44-job-") as temporary:
        path = Path(temporary)/"job.json"
        path.write_text(json.dumps(build_job(args, kind), indent=2)+"\n")
        subprocess.run(["gcloud", "batch", "jobs", "submit", name, "--project", args.project_id,
            "--location", args.region, "--config", str(path)], check=True)


def stage_jobs(args, kind):
    result = subprocess.check_output(["gcloud", "batch", "jobs", "list", "--project", args.project_id,
        "--location", args.region, "--filter=name:"+args.run_id, "--format=json"], text=True)
    pattern = re.compile(re.escape(args.run_id+"-"+kind)+r"(?:-r[0-9]+)?$")
    return [(r["name"].rsplit("/", 1)[-1], r["status"]["state"])
            for r in json.loads(result) if pattern.fullmatch(r["name"].rsplit("/", 1)[-1])]


def orchestrate(args):
    """One controller waits for smoke, all source workers and final reporting."""
    for kind in ("smoke", "train", "aggregate"):
        base_name = args.run_id+"-"+kind
        prior = stage_jobs(args, kind)
        active = [(n, s) for n, s in prior if s not in ("SUCCEEDED", "FAILED", "DELETION_IN_PROGRESS")]
        succeeded = [(n, s) for n, s in prior if s == "SUCCEEDED"]
        if len(active) > 1:
            raise RuntimeError("Multiple active jobs for one stage; inspect before resuming")
        if active:
            name, status = active[0]
        elif succeeded:
            print(f"Reusing completed stage {succeeded[-1][0]}", flush=True)
            continue
        else:
            name, status = base_name, job_state(args, base_name)
        if status in ("FAILED", "DELETION_IN_PROGRESS"):
            if not args.resume:
                raise RuntimeError(f"{name} failed; inspect logs then use explicit resume")
            name += "-r"+time.strftime("%d%H%M%S", time.gmtime())
            status = job_state(args, name)
        if status is None:
            submit(args, name, kind)
        while True:
            status = job_state(args, name)
            print(f"{name}: {status}", flush=True)
            if status == "SUCCEEDED":
                break
            if status in (None, "FAILED", "DELETION_IN_PROGRESS"):
                raise RuntimeError(f"Stage {name} did not succeed; saved outputs are retained")
            time.sleep(30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "preflight", "orchestrate", "submit", "status"))
    for key in ("run-id", "bucket-root", "service-account", "repo-ref", "project-id", "region"):
        parser.add_argument("--"+key, required=True)
    parser.add_argument("--repo-url", default=base.REPO_URL)
    parser.add_argument("--parallelism", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--kind", choices=("smoke", "train", "aggregate", "controller"), default="controller")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z][a-z0-9-]{1,38}[a-z0-9]", args.run_id):
        parser.error("RUN_ID must be 3–40 lower-case letters, digits or hyphens")
    args.bucket_root = args.bucket_root.rstrip("/")
    if not re.fullmatch(r"gs://[a-z0-9][a-z0-9._-]+", args.bucket_root):
        parser.error("Expected a gs:// bucket without a prefix")
    if not re.fullmatch(r"[0-9a-f]{40}", args.repo_ref):
        parser.error("REPO_REF must be an immutable 40-character commit")
    if args.action == "build":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(build_job(args, args.kind), indent=2)+"\n")
    elif args.action == "preflight":
        result = preflight(args)
        print(json.dumps(result, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2)+"\n")
    elif args.action == "orchestrate":
        orchestrate(args)
    elif args.action == "status":
        subprocess.run(["gcloud", "batch", "jobs", "list", "--project", args.project_id,
            "--location", args.region, "--filter=name:"+args.run_id,
            "--format=table(name.basename(),status.state,createTime)"], check=True)
    else:
        name = args.run_id+"-"+args.kind
        active = [(n, s) for n, s in stage_jobs(args, args.kind)
                  if s not in ("SUCCEEDED", "FAILED", "DELETION_IN_PROGRESS")]
        if active:
            raise ValueError(f"A {args.kind} job is already active: {active[0][0]}")
        if args.resume:
            name += "-r"+time.strftime("%d%H%M%S", time.gmtime())
        if job_state(args, name) is not None:
            raise ValueError("Job already exists; inspect status or explicitly resume")
        submit(args, name, args.kind)


if __name__ == "__main__":
    main()
