"""Define record actions, evidence types and CARVEPrep settings."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum


class Action(IntEnum):
    """Record action codes in CSV order."""
    RETAIN = 0        # keep the record, sample weight 1
    DOWNWEIGHT = 1    # keep the record, sample weight in (0, 1)
    REPAIR = 2        # Write validated candidate values.
    DELETE = 3        # remove the record, sample weight 0


class EvidenceTier(IntEnum):
    """Evidence tiers used for record ranking."""
    PRIOR_ONLY = 0            # Model prior without a structural witness.
    UNDIRECTED_WITNESS = 1    # Violation with no unique repair direction.
    DIRECTED_WITNESS = 2      # Witness with a proposed repair direction.


class ErrorType(IntEnum):
    """Error channel assigned to a cell."""
    NONE = 0
    FD_VIOLATION = 1
    MISSING = 2
    FORMAT = 3
    OUTLIER = 4
    SPIKE = 5      # sequential sensor spike (timeseries operator)
    TYPO = 6       # Rare string with a frequent spelling variant.
    DUPLICATE = 7  # Near-duplicate of a preceding instruction record.
    TRUNCATION = 8  # response cut inside a sentence (instruction-text operator)
    ANSWER = 9      # Reference answer differs from the majority of sampled answers.


class AdoptionRule(str, Enum):
    BOOTSTRAP = "bootstrap"    # Test the paired gain and bootstrap win probability.
    CERTIFIED = "certified"    # Test the paired scores with a betting e-process.


class ConsumerEnd(str, Enum):
    SUPPORT_SET = "support_set"   # inference side: in-context support set
    TRAIN_SET = "train_set"       # training side: post-training set with sample weights


class Router(str, Enum):
    FUSED = "fused"   # scalar-fusion ranking (ablation only)
    TYPED = "typed"   # Typed channels and lexicographic ranking.


class PriorBackend(str, Enum):
    TABPFN_V2 = "tabpfn_v2"   # Cross-fitted TabPFN-v2 negative log likelihood.
    LIGHTGBM = "lightgbm"     # cross-fit LightGBM proxy (CPU, tests, smoke)
    LOGREG = "logreg"         # Cross-fitted logistic regression.


@dataclass
class CARVEPrepConfig:
    """Settings for evidence collection, allocation, adoption and post-training."""
    # Evidence collection
    prior_backend: PriorBackend = PriorBackend.LIGHTGBM
    prior_k_folds: int = 5                 # Number of folds used to score the prior.
    prior_max_rows: int = 2000             # rows scored by the prior backend
    cell_prior: bool = False               # Fit a conditional model for each column and fold.
    mine_dependencies: bool = False        # Add dependencies mined from the reference frame.
    mine_purity: float = 0.95              # Minimum share of pure groups in the dependent column among groups of sufficient size.
    mine_min_groups: int = 5               # Minimum number of witness groups for a mined dependency.
    mine_max_dependencies: int = 10        # mined pairs kept, largest coverage first
    model_repair: bool = False             # Propose model repairs for suspect cells without a validated replacement.
    model_repair_confidence: float = 0.9   # Minimum proposal confidence without reference calibration.
    min_fd_support: float = 0.6            # validation gate r_min
    min_fd_margin: float = 0.15            # validation gate m_min
    dominant_share: float = 0.6            # format channel column-level gate
    min_witness_group: int = 3             # minimum group size for a directed witness
    min_survivor_fraction: float = 0.2     # Minimum fraction of records retained for scoring.
    entropy_tau: float = 1.0               # Unused field.
    typo_min_count: int = 3                # typo channel: target value must be this frequent in the column
    typo_max_edit_distance: int = 1        # typo channel: unique neighbour within this edit distance
    typo_max_cardinality: float = 0.2      # Maximum distinct-value fraction for spelling correction.
    typo_count_ratio: float = 4.0          # Minimum frequency ratio of replacement to observed value.
    robust_z: float = 4.0                  # spike/outlier robust-z threshold
    mad_scale: float = 1.4826
    min_ts_points: int = 20

    # Ranking and allocation
    router: Router = Router.TYPED
    lex_tier_weight: float = 10.0          # lexicographic implementation constant
    suspect_threshold: float = 0.5         # StructuralOnly score threshold for unresolved cells.
    delete_min_unresolved: int = 2         # delete when >= this many unresolved structural cells
    label_contradiction_ratio: float = 1.0  # flag p(y|x) <= ratio * p(y) on the reference frame
    label_contradiction_prob: float = 0.5   # probability threshold for label rejection
    label_contradiction_z2: float = 4.0     # Threshold for the squared standardized regression residual.
    label_after_repair: bool = False       # Test labels using features with validated repairs.
    downweight_slope: float = 0.75         # w_i = clip(1 - slope * s_i, min_weight, 1)
    min_weight: float = 0.25
    repair_downweight: bool = True         # Downweight repaired rows with unresolved suspect cells.
    repair_free_budget: bool = False      # Count only weight changes against the record budget.
    cleaning_fractions: tuple[float, ...] = (0.3, 0.6, 1.0)   # f grid
    action_menu: str = "full"              # Available menus: full, delete_only, no_downweight and no_repair.

    # Adoption
    adoption_rule: AdoptionRule = AdoptionRule.BOOTSTRAP
    adopt_eps: float = 0.02                # certified rule epsilon
    adopt_delta: float = 0.05              # certified rule delta
    bootstrap_n: int = 200
    bootstrap_p_beat: float = 0.9  # minimum bootstrap win probability
    switch_margin: float = 0.01
    validation_seeds: tuple[int, ...] = (96, 97, 98, 99)
    select_keep_fractions: tuple[float, ...] = (0.7, 0.85)  # selection candidates
    kcenter_keep_fraction: float = 0.7
    action_rule: str = "value"          # Select actions by learned values or evidence rules.
    state_influence: bool = False          # Include the reference-model likelihood deficit in the record features.
    value_episodes: int = 12               # Number of error injection episodes for action-value training.
    value_inject_rate: float = 0.35        # Injection rate for each error family.
    prior_reducible: bool = True           # For classification, normalize the clipped log ratio of marginal to conditional label probability.
    candidate_spectrum: str = "anchors"    # Select the anchor policies or the full candidate set.
    ts_candidates: bool = False            # Include smoothing candidates for sequential classification.
    probe_seeds: int = 3                   # Number of post-training runs to average per finalist.
    probe_context_sampling: bool = False   # Sample the second-stage context by record weight.
    bo_candidates: bool = False            # Add allocations from GP-UCB search over the fraction and weight parameters.
    bo_evaluations: int = 16               # Total probe evaluations including the initial design.
    bo_top: int = 2                        # Number of distinct search results to include.
    adoption_min_runs: int = 2             # Minimum number of runs per finalist before elimination.
    adoption_multiplicity: bool = False    # use the union-bound threshold 1 - (1 - p) / K_c for K_c candidates
    adoption_racing: bool = False          # Eliminate finalists using paired comparisons after the minimum run count.
    adoption_probe: str = "icl"            # "proxy" logistic surrogate, "icl" the model in context, "finetune" two-stage
    adoption_topk: int = 3                 # Top scores before adding NoFix and mandatory policies.
    adoption_order_only: bool = False      # Use the probe to order the post-training runs.
    adoption_finetune_budget: int = 8      # Number of post-training candidates in order-only mode.
    acceptance_fraction: float = 0.0       # Fraction of reference records reserved for the adoption test.
    weighted_probe: bool = False           # Use weights as base probabilities before filling each class.
    probe_draws: int = 3                   # support-set draws averaged by the weighted probes
    prior_downweight_candidate: bool = False  # Add prior-based downweighting at the largest fraction.
    # Candidate sets and scoring
    candidate_pool: str = "main"           # Select the policy pool used in the adoption comparison.
    adoption_finalists: int = 0            # Target shortlist size including NoFix, or zero for the top-k rule.
    adoption_stage: str = "two_stage"      # Set to icl_only for adoption by in-context scores.
    value_inject_families: str = ""        # Error families for action-value training, separated by '+'.
    external_repair_sources: str = ""      # External repair table names, separated by '+'.
    external_repair_capped: bool = False   # Count deletions and external repairs against one record budget.

    # Repair risk
    ltt_alpha: float = 0.05
    ltt_delta: float = 0.05
    cost_ratio: float = 3.0                # C^mis = 3 G+

    # Post-training
    finetune_lr: float = 1e-5
    finetune_epochs: int = 10
    finetune_query_fraction: float = 0.3   # rows used as query per step
    finetune_steps_per_epoch: int = 8      # resampled context/query splits per epoch
    finetune_n_estimators: int = 1
    context_sampling: bool = True          # Use weights as base probabilities before filling context classes.
    early_stop_patience: int = 3
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_regex: str = r".*mlp\.linear[12]$"   # Match the linear layers in each feed-forward block.
    train_seed: int = -1                   # Use the data seed when the training seed is negative.

    # Closed-loop feedback
    reward_per_cost: bool = True         # Divide the gain per slice by elapsed time.
    ucb_xi: float = 0.6                    # Exploration coefficient for discounted UCB.
    closed_loop_rounds: int = 3
    feedback_loss_quantile: float = 0.8    # Flag records at or above this quantile of the merged prior.
    feedback_prior_boost: float = 0.5      # prior_score <- max(prior_score, boost * normalized loss)
    feedback_merge: str = "max"            # Combine the prior and normalized loss by maximum or convex combination.
    feedback_eligibility: bool = False     # Include merged-prior flags in the label rejection mask.
    feedback_mode: str = "real"            # Pass the updated, initial or shuffled prior to the next round.
    feedback_union: bool = False           # Include the retained table in each subsequent round.

    # Runtime settings
    seed: int = 0
    device: str = "cpu"
    extra: dict = field(default_factory=dict)

    def with_updates(self, **kw) -> "CARVEPrepConfig":
        from dataclasses import replace
        return replace(self, **kw)
