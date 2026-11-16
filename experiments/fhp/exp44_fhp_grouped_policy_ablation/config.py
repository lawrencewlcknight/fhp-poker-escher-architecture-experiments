"""Prespecified scientific contract; importing this module needs no ML runtime."""
SOURCE_RUN = "exp38-rich48-20261019-230016"
ARMS = ("grouped", "rows", "matched_groups")
ENDPOINTS = ("updates", "time")
MODULE = "experiments.fhp.exp44_fhp_grouped_policy_ablation.run"


def contract(smoke=False):
    return dict(experiment_id=44, source_run=SOURCE_RUN, source_hours=48,
        smoke=bool(smoke), seeds=[0] if smoke else [0, 1, 2],
        fit_replicates=1 if smoke else 3, arms=list(ARMS), endpoints=list(ENDPOINTS),
        updates=3 if smoke else 20_000, batch_size=8 if smoke else 2048,
        learning_rate=.003, gamma=2., fitting_threads=8,
        initialisation_seed_base=202611160, sampling_seed_base=202611170,
        evaluation_seed_base=202611180, direct_deals=2 if smoke else 50_000,
        direct_shard_deals=2 if smoke else 1000,
        rule_deals=2 if smoke else 10_000, rule_shard_deals=2 if smoke else 1000,
        lbr_deals=2 if smoke else 1000, lbr_shard_deals=2 if smoke else 10,
        lbr_rollouts=16 if smoke else 4096, resume_every_updates=1000,
        primary="rows versus freshly reset grouped, equal updates",
        secondary="matched_groups versus grouped; equal fitting time; archived-policy references",
        equal_time="Per source/initialisation, grouped 20000-update preprocessing + model/optimiser setup + SGD time. Excludes source I/O, reporting, saving and evaluation; all are reported separately.",
        inference="Three independent source trajectories; fitting replicates nested within source. Exploratory source-seed intervals, not nine independent training seeds.",
        exact_exploitability=False, warm_start=False, learner_updates=False)
