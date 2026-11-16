# Experiment 44 — grouped policy fitting on the best FHP reference

An offline policy-extraction ablation on the three Experiment 38 **48-hour**
states from `exp38-rich48-20261019-230016`: rich AE strength/betting features,
2,500 critic updates per member, eight traversal workers. No regret/critic
learning or new replay collection is performed. Original policies and full
training states remain read-only. The source metadata, full-state and policy
checksums are verified before fitting.

## Scientific comparison

| Arm | Minibatch sampling | Target |
|---|---|---|
| `grouped` (A) | Uniform distinct encoded-state groups, without replacement within a batch | Historical-weighted average of all retained targets in that group |
| `rows` (B) | Uniform original replay rows, without replacement within a batch | Original row target and historical row weight |
| `matched_groups` (C) | Exactly the same group minibatch stream as A | One original row per group, sampled proportional to its historical weight |

The source average-policy weights and optimiser are **never** used to initialise
these fits. For each source seed, three fitting replicates begin from identical
fresh weights across A/B/C, with new Adam states. Both NumPy/SciPy and Torch
initialisation streams are controlled. Group draws and within-group target draws
have separate generators: drawing C's targets cannot perturb its group stream.
There are 27 fitting paths, but only **three independent source trajectories**.

All arms retain the original 231-dimensional AE policy input, 64-unit card and
context branches, shared `192 x 192` layers, legal-action masking, Adam learning
rate 0.003, batch size 2,048 and historical exponent gamma=2. The principal
endpoint is 20,000 updates. A source's retained million-row reservoir is the
same across all methods; it is not claimed to be the exact CFR average strategy.

### Estimator algebra

Let row i have weight `w_i=(2*t_i/T)^2`, target `y_i`, and group g. Write
`M_g=sum_i_in_g w_i`, `ybar_g=sum_i_in_g w_i*y_i/M_g`, N rows and U groups.
The objective is `L=(1/N)*sum_i w_i*CE(y_i,p(x_i))`.

* B uses uniform rows and multiplier `w_i`.
* A uses uniform groups and multiplier `U*M_g/N` on `CE(ybar_g,p(x_g))`.
* C uses A's groups and multiplier, drawing row i with probability `w_i/M_g`.

Cross-entropy is linear in the target, so all three have the same expected
loss and gradient, including scale. A conditionally averages C's target noise;
it does not erase genuinely different states. A versus B tests the combined
grouping/sampling package; A versus C isolates target averaging conditional on
the group sampling scheme. Tests check full-batch loss/gradient equivalence,
within-group weight probabilities and identical A/C minibatch streams.

### Equal-time comparison

For each source/initialisation, A's 20,000-update fit sets the secondary time
budget. B and C save both their 20,000-update and time-matched policies along
one fitting path. A's two endpoints contain the same weights and are evaluated
only once. B/C execution order alternates across sources/replicates.

Time includes common replay extraction/validation, incremental grouping for
A/C, model/optimiser/sampler setup and SGD. Grouping is conservatively charged
per extraction, not amortised across replicates. Source download/read, reporting,
checkpoint writing/uploads, evaluation and VM setup are additional costs, recorded
separately. Diagnostics never consume the fitting allowance. Crossing a time
target saves the current valid model rather than failing: overshoot (one update,
or setup alone for a very small budget) and actual updates are reported.

## Evaluation and inference

For each source and fitting replicate:

* B versus freshly fitted A and C versus freshly fitted A, at both endpoints:
  **50,000 duplicated deal pairs** per contrast (both seats per deal).
* Fresh A versus the original archived Experiment 38 policy: 50,000 pairs.
* Each distinct candidate and archived policy: five published rule opponents,
  10,000 pairs each; restricted LBR, 1,000 pairs and 4,096 preflop rollouts.
* The exact published Experiment 37 terminal-call diagnostic panel, also used
  in Experiment 39. Its historical assessment labels do not make it a fresh
  holdout. Report conditional losses, fold probabilities and tails, including
  unbeatable-hand errors, without a whole-game exploitability interpretation.
* Descriptive retained-replay CE/KL/probability errors by round and repetition
  frequency, grouping statistics, fitting and operational costs. These replay
  errors are **in-sample**, not held-out generalisation estimates.

Full evaluation comprises 48 distinct policy records (including three archived
references), 4,698,000 duplicated deal pairs / 9,396,000 hands, plus rare-state
inference. Shards are 1,000 pairs for direct/rule play and 10 for LBR. This is
substantially larger than a single head-to-head matchup; smoke does not predict
production runtime.

The prespecified primary comparison is B versus A at equal updates. C and
equal-time comparisons are secondary mechanism/cost evidence. Aggregate fitting
replicates within each source before computing exploratory three-source t
intervals. Keep per-fit results and fixed-model deal uncertainty separate; neither
hands nor fitting restarts are independent training replications. Shared-opponent
differences use matched fitting/source identities. No automatic winner is selected;
absence of significance is not equivalence. No exact exploitability is calculated.

## GCP workflow

One small controller runs smoke, three source-seed workers and aggregation.
Workers use `n2-standard-16` CPU VMs (one source per VM), eight fitting threads
and twelve single-thread evaluation processes. Default parallelism is three;
`EXP44_PARALLELISM=1` or `2` reduces simultaneous VMs. The 72-hour worker ceiling
is failure protection, not a training request or runtime estimate. No automatic
paid retries or new training runs are launched.

After committing and pushing the implementation:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/fhp_ucv_escher/fhp-ucv-escher-experiments
export PROJECT_ID="clever-overview-399515"
export REGION="europe-west1"
export BUCKET="gs://clever-overview-399515-fhp-escher-results"
export SA_EMAIL="fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com"
export REPO_REF="$(git rev-parse HEAD)"
export RUN_ID="exp44-grouping-$(date -u +%Y%m%d-%H%M%S)"
export EXP44_PARALLELISM=3

# Optional local inspection; no cloud submission.
bash gcp/run_exp44_grouped_policy_ablation.sh dry-run

# Real-source cloud smoke. Wait for SUCCEEDED, retaining these variables.
bash gcp/run_exp44_grouped_policy_ablation.sh smoke-cloud
bash gcp/run_exp44_grouped_policy_ablation.sh status

# One launch runs all remaining stages. You can disconnect the laptop.
bash gcp/run_exp44_grouped_policy_ablation.sh run
```

`run` also runs smoke automatically if it has not already succeeded. Launchers
use an immutable commit and build cloud scripts from that same Git revision;
uncommitted changes cannot silently change the deployed implementation. Source
preflight reads small manifests/object metadata, not the three ~6 GB states.
Each worker stages only its final state and policy; no old training-state tree
is downloaded. Cloud smoke exercises the full real-source read/grouping path,
then bounded fitting, gameplay and rare-state inference.

### Recovery and outputs

Fitting saves model, optimiser, sampler RNG and completed-step/time counters
every 1,000 updates. Policies and results are atomic; completed evaluation
shards are checksum-validated and reused. A background uploader publishes
progress approximately every minute; transient upload errors warn and retry.
Final publication must succeed before the worker completion marker is written.
VM memory/CPU snapshots and failure diagnostics are retained. Changes to source,
scientific contract or implementation require a new run rather than silently
mixing incompatible outputs.

After inspecting an interruption, use the **same RUN_ID and REPO_REF**:

```bash
bash gcp/run_exp44_grouped_policy_ablation.sh resume
```

This reuses successful stages and saved progress; it does not resume or change
the underlying UCV training trajectory. A hard VM loss can lose progress since
the last cloud upload. The input 48-hour full training states stay untouched.

Final `analysis/` contains `report.md`, `summary.json`, `head_to_head.png` and
`SUCCESS.json`. The summary includes all endpoints, per-fit/source matches,
common-opponent comparisons, rare positions and resource accounting. Worker
folders retain fitted `.pkl` policies, compact fitting `resume.pt` states and
individual match shards. Fitting resume states are **not** complete UCV learner
states; the original Experiment 38 states remain the continuation source.

```bash
mkdir -p "cloud_outputs/$RUN_ID/analysis"
gcloud storage rsync --recursive \
  "$BUCKET/$RUN_ID/analysis" "cloud_outputs/$RUN_ID/analysis"
```

## Local checks

```bash
python3 -m pytest tests/test_exp44_grouped_policy_ablation.py -q
bash gcp/run_exp44_grouped_policy_ablation.sh smoke-local
```

Local smoke uses artificial targets with the real AE encoder/model and real FHP
gameplay; it requires the downloaded Experiment 37 `rare_panel.json` (override
`EXP44_RARE_PANEL`). It is explicitly labelled non-scientific and cannot stand
in for production checkpoint validation.
