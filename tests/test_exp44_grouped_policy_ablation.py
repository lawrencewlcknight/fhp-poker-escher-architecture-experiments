"""Scientific estimators, matched randomness, endpoint recovery and Batch wiring."""
from copy import deepcopy
import json
import pickle
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.fhp.exp44_fhp_grouped_policy_ablation import config, data, fitting, evaluation, report
from experiments.fhp.exp44_fhp_grouped_policy_ablation.run import synthetic_inputs
from gcp import exp44_grouped_policy_batch as batch


@pytest.fixture
def fixture():
    torch.set_num_threads(1)
    buffer, iteration, template, _ = synthetic_inputs()
    raw, groups, inverse, _ = data.prepare(buffer, iteration, template["input_size"], smoke=True)
    return raw, groups, inverse, template


def test_contract_has_three_sources_three_resets_and_no_new_learning():
    c = config.contract()
    assert c["seeds"] == [0, 1, 2] and c["fit_replicates"] == 3
    assert c["updates"] == 20_000 and c["direct_deals"] == 50_000
    assert c["source_hours"] == 48 and not c["warm_start"] and not c["learner_updates"]


def test_full_batch_loss_and_gradient_equivalence(fixture):
    raw, groups, inverse, template = fixture
    model = fitting.fresh_model(template, 5)
    # Nonuniform predictions make this sensitive to targets and historical weights.
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param)*.03)
    row_loss = fitting.loss_for(model, (raw.features, raw.targets, raw.masks, raw.weights))
    row_grad = torch.autograd.grad(row_loss, tuple(model.parameters()))
    group_loss = fitting.loss_for(model, (groups.features, groups.targets, groups.masks,
                                            groups.masses*len(groups.features)/groups.rows))
    group_grad = torch.autograd.grad(group_loss, tuple(model.parameters()))
    torch.testing.assert_close(row_loss, group_loss, atol=2e-6, rtol=2e-6)
    for a, b in zip(row_grad, group_grad):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    # Enumerate C's conditional expectation: q(i|g)=w_i/M_g and U*M_g/N.
    coefficients = raw.weights/groups.masses[inverse] * (
        groups.masses[inverse]*len(groups.features)/groups.rows) / len(groups.features)
    np.testing.assert_allclose(coefficients, raw.weights/len(raw.features), rtol=1e-14)


def test_matched_groups_share_minibatches_but_not_averaged_targets(fixture):
    raw, groups, inverse, _ = fixture
    a = fitting.Sampler(raw, groups, inverse, "grouped", 50, 8)
    c = fitting.Sampler(raw, groups, inverse, "matched_groups", 50, 8)
    changed = False
    for _ in range(20):
        ba, bc = a.sample(), c.sample()
        for k in (0, 2, 3):
            np.testing.assert_array_equal(ba[k], bc[k])
        changed |= not np.allclose(ba[1], bc[1])
    assert changed


def test_weighted_within_group_sampling_and_resume():
    raw = data.Replay(np.ones((2, 1), np.float32), np.array([[1, 0, 0], [0, 1, 0]], np.float32),
                      np.ones((2, 3), np.float32), np.array([1., 9.]))
    g, inv = data.group_replay(raw)
    sampler = fitting.Sampler(raw, g, inv, "matched_groups", 8, 1)
    draws = [sampler.sample()[1][0, 1] for _ in range(5000)]
    assert np.mean(draws) == pytest.approx(.9, abs=.02)
    state = sampler.state()
    expected = sampler.sample()
    sampler.restore(state)
    for a, b in zip(expected, sampler.sample()):
        np.testing.assert_array_equal(a, b)


def test_singletons_make_a_and_c_identical(fixture):
    _, groups, _, _ = fixture
    raw = data.Replay(groups.features, groups.targets, groups.masks, groups.masses)
    g, inverse = data.group_replay(raw)
    a = fitting.Sampler(raw, g, inverse, "grouped", 51, 8)
    c = fitting.Sampler(raw, g, inverse, "matched_groups", 51, 8)
    for _ in range(10):
        for x, y in zip(a.sample(), c.sample()):
            np.testing.assert_array_equal(x, y)


def test_reset_matched_initialisation_and_unchanged_source(fixture):
    *_, template = fixture
    old = {k: v.clone() for k, v in template["policy_state_dict"].items()}
    a, b, c = [fitting.fresh_model(template, 11) for _ in range(3)]
    assert fitting.state_hash(a) == fitting.state_hash(b) == fitting.state_hash(c)
    assert any(not torch.equal(a.state_dict()[k], v) for k, v in old.items())
    for k, v in old.items():
        assert torch.equal(template["policy_state_dict"][k], v)


def test_fitting_endpoints_and_resume(fixture, tmp_path):
    raw, g, inverse, template = fixture
    cfg = dict(config.contract(True), updates=4, resume_every_updates=2)
    arguments = dict(config=cfg, seed=0, replicate=0, arm="grouped", preprocessing_seconds=.2)
    uninterrupted = fitting.fit(raw, g, inverse, template, directory=tmp_path/"a", **arguments)
    def fail():
        raise RuntimeError("simulated interruption after durable optimiser save")
    with pytest.raises(RuntimeError, match="simulated"):
        fitting.fit(raw, g, inverse, template, directory=tmp_path/"b", on_progress=fail, **arguments)
    resumed = fitting.fit(raw, g, inverse, template, directory=tmp_path/"b", **arguments)
    from fhp_escher.checkpointing import load_checkpoint_payload
    p = load_checkpoint_payload(tmp_path/"a/updates.pkl")["policy_state_dict"]
    q = load_checkpoint_payload(tmp_path/"b/updates.pkl")["policy_state_dict"]
    assert all(torch.equal(p[k], q[k]) for k in p)
    assert resumed["updates"]["updates"] == 4
    assert resumed["time"]["fitting_seconds"] == resumed["updates"]["fitting_seconds"]
    assert fitting.fit(raw, g, inverse, template, directory=tmp_path/"b", **arguments) == resumed
    # Setup alone can exceed a tiny budget: save the unfitted time endpoint,
    # report the overshoot, but still complete the prespecified update endpoint.
    rows = fitting.fit(raw, g, inverse, template, config=cfg, seed=0, replicate=0,
        arm="rows", directory=tmp_path/"rows", preprocessing_seconds=.2, time_budget=.001)
    assert rows["time"]["updates"] == 0 and rows["updates"]["updates"] == 4
    assert rows["time"]["time_overshoot_seconds"] > 0
    assert rows["updates"]["initial_sha256"] == uninterrupted["updates"]["initial_sha256"]


def test_invalid_replay_masks_rejected(fixture):
    raw, _, _, _ = fixture
    raw.masks[1] = [1, 0, 0]
    with pytest.raises(ValueError, match="masks"):
        data.group_replay(raw)


def policy_records(cfg, seed=0):
    records = [dict(name="archived", arm="archived", replicate=-1, endpoint="archived", seed=seed,
                    path="/tmp/archived.pkl", sha256="a"*64)]
    for r in range(cfg["fit_replicates"]):
        for a in cfg["arms"]:
            for e in cfg["endpoints"]:
                if a == "grouped" and e == "time":
                    continue
                records.append(dict(name=f"{a}_r{r}_{e}", arm=a, replicate=r, endpoint=e,
                    seed=seed, path=f"/tmp/{a}_{r}_{e}.pkl", sha256="b"*64))
    return records


def test_tasks_cover_primary_and_supporting_endpoints():
    cfg = config.contract()
    tasks = evaluation.build_tasks(policy_records(cfg), cfg, 0)
    ids = [t["task_id"] for t in tasks]
    assert len(ids) == len(set(ids))
    for arm in ("rows", "matched_groups"):
        for rep in range(3):
            for endpoint in ("updates", "time"):
                selected = [t for t in tasks if t["kind"] == "direct_crossplay" and
                    (t["arm"], t["replicate"], t["endpoint"]) == (arm, rep, endpoint)]
                assert sum(t["num_deals"] for t in selected) == 50_000
                assert all(t["policy_b_name"] == f"grouped_r{rep}_updates" for t in selected)
    assert not any(t["arm"] == "grouped" and t["endpoint"] == "time" for t in tasks)


def test_source_seed_not_fit_is_inferential_unit():
    rows = [dict(seed=s, replicate=r, arm="rows", endpoint="updates", kind="direct_crossplay",
                 opponent="grouped", mean=float(s)) for s in range(3) for r in range(3)]
    result = report.summarise(rows)[0]
    assert result["source_seeds"] == 3 and result["mean"] == 1.
    assert result["se"] == pytest.approx(1/np.sqrt(3))


def args():
    return SimpleNamespace(run_id="exp44-test", bucket_root="gs://test-bucket", service_account="runner@test.iam.gserviceaccount.com",
        repo_ref="a"*40, project_id="test-project", region="europe-west1", repo_url=batch.base.REPO_URL,
        parallelism=3, resume=False)


@pytest.mark.parametrize("kind", ["smoke", "train", "aggregate", "controller"])
def test_batch_scripts_parse_and_have_zero_automatic_retries(kind, tmp_path):
    job = batch.build_job(args(), kind)
    group = job["taskGroups"][0]
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskCount"] == (3 if kind == "train" else 1)
    text = group["taskSpec"]["runnables"][0]["script"]["text"]
    file = tmp_path/"job.sh"
    file.write_text(text)
    subprocess.run(["bash", "-n", str(file)], check=True)
    assert "git clone --filter" not in text
    if kind in ("smoke", "train"):
        assert "fetch-source" in text and "EXP44_REMOTE_WORKER" in text and "batch_diagnostics" in text
        assert "--exclude='\\.pt$'" not in text  # Optimiser recovery must be uploaded.


def test_controller_stage_order_and_failed_stage_stops(monkeypatch):
    calls, states = [], {}
    def status(a, name):
        calls.append(("state", name))
        return states.get(name)
    def submit(a, name, kind):
        calls.append(("submit", kind))
        states[name] = "SUCCEEDED"
    monkeypatch.setattr(batch, "job_state", status)
    monkeypatch.setattr(batch, "stage_jobs", lambda a, k: [])
    monkeypatch.setattr(batch, "submit", submit)
    batch.orchestrate(args())
    assert [v for k, v in calls if k == "submit"] == ["smoke", "train", "aggregate"]
    states["exp44-test-train"] = "FAILED"
    with pytest.raises(RuntimeError, match="failed"):
        batch.orchestrate(args())


def test_controller_reuses_successful_retry_without_duplicate_compute(monkeypatch):
    monkeypatch.setattr(batch, "stage_jobs", lambda a, k: [(a.run_id+"-"+k+"-r123", "SUCCEEDED")])
    monkeypatch.setattr(batch, "submit", lambda *a: pytest.fail("must not repeat successful retry"))
    batch.orchestrate(args())


def test_auth_failure_not_treated_as_absent_job(monkeypatch):
    monkeypatch.setattr(batch.subprocess, "run", lambda *a, **k:
        SimpleNamespace(returncode=1, stdout="", stderr="PERMISSION_DENIED"))
    with pytest.raises(RuntimeError, match="PERMISSION"):
        batch.job_state(args(), "example")


def native_sources(tmp_path, monkeypatch):
    from tests.test_exp39_48h_evaluation import fixture_sources
    roots = fixture_sources(tmp_path, monkeypatch)
    buffer, _, template, _ = synthetic_inputs()
    root = roots["exp38"]
    for seed in range(3):
        worker = root/"workers"/data.source.worker_name(seed)
        rows = json.loads((worker/"checkpoint_manifest.json").read_text())
        row = rows[-1]
        manifest = json.loads((worker/"run_manifest.json").read_text())
        payload = dict(template, seed=seed, outer_iteration=48)
        payload.pop("audit_synthetic_fixture")
        policy = worker/row["path"]
        policy.write_bytes(pickle.dumps(payload))
        state = dict(type=data.source.LEARNER_NAME+"_full_training_state", schema_version=1,
            checkpoint_id="time_48h", seed=seed, config=manifest["training_config"],
            strategic_feature_contract=payload["feature_encoder"],
            solver=dict(num_iteration=48, training_elapsed_seconds=48*3600+1),
            average_policy_trainer=dict(model=payload["policy_state_dict"], buffer=buffer))
        path = worker/row["training_state_path"]
        path.parent.mkdir(exist_ok=True)
        torch.save(state, path)
        row.update(sha256=data.sha256_file(policy), training_state_sha256=data.sha256_file(path),
                   training_state_size_bytes=path.stat().st_size)
        (worker/"checkpoint_manifest.json").write_text(json.dumps(rows))
    return root


def test_real_schema_source_extraction_and_readonly_integrity(tmp_path, monkeypatch):
    root = native_sources(tmp_path, monkeypatch)
    worker = root/"workers"/data.source.worker_name(0)
    before = {str(p): data.sha256_file(p) for p in worker.rglob("*") if p.is_file()}
    buffer, iteration, payload, receipt = data.load_source(worker, 0)
    assert iteration == 48 and payload["input_size"] == 231
    assert buffer["size"] > 0 and receipt["checkpoint"] == "time_48h"
    assert before == {str(p): data.sha256_file(p) for p in worker.rglob("*") if p.is_file()}
    path = worker/"training_states/time_48h.pt"
    path.write_bytes(path.read_bytes()+b"corruption")
    with pytest.raises(ValueError, match="Corrupt"):
        data.load_source(worker, 0)


def test_cloud_preflight_reads_metadata_not_large_payloads(tmp_path, monkeypatch):
    root = native_sources(tmp_path, monkeypatch)
    panel = b'{"panel":"fixture"}'
    monkeypatch.setattr(batch, "PANEL_SHA", batch.hashlib.sha256(panel).hexdigest())
    calls = []
    def read(*arguments):
        calls.append(arguments)
        if arguments[0] == "cat" and arguments[1].endswith("rare_panel.json"):
            return panel
        uri = arguments[2] if arguments[0] == "objects" else arguments[1]
        relative = uri.split("/"+config.SOURCE_RUN+"/", 1)[1]
        path = root/relative
        if arguments[0] == "objects":
            return json.dumps(dict(size=path.stat().st_size, generation="123")).encode()
        assert path.suffix == ".json"
        return path.read_bytes()
    result = batch.preflight(args(), read)
    assert len(result["sources"]) == 3
    assert all(a[0] == "objects" or a[1].endswith(".json") for a in calls)


def test_rare_results_keep_source_and_fit_identities(tmp_path, monkeypatch):
    from experiments.fhp.exp44_fhp_grouped_policy_ablation import run
    monkeypatch.setattr(run.known_rare, "load_panel", lambda path: {})
    (tmp_path/"panel.json").write_text("{}")
    monkeypatch.setattr(run.known_rare.base, "assess", lambda record, panel:
        dict(seed=record["seed"], experiment=record["experiment"], metrics={}, positions=[]))
    records = policy_records(config.contract(True))
    result = run.rare_results(records, tmp_path, tmp_path/"panel.json", "fingerprint")
    assert len(result) == 6 and {r["seed"] for r in result} == {0}
    assert run.rare_results(records, tmp_path, tmp_path/"panel.json", "fingerprint") == result
