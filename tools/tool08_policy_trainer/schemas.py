"""Mode-specific inputs for imitation and reinforcement fine-tuning."""
from typing import Annotated, Literal, Any
from pydantic import Field, model_validator
from tools.contracts import InputModel, OutputModel, NonEmptyStr
PositiveInt = Annotated[int, Field(gt=0)]

class TrainingData(InputModel):
    manifest_path: NonEmptyStr | None = Field(default=None, description="RL annotation package manifest returned by tool06; verifies frame/image/plan/reward lineage before training.")
    ann_file: NonEmptyStr | None = Field(default=None, description='ILFT converted annotation file; expert trajectory CSV alone is not this file.')
    token_file: NonEmptyStr = Field(description='Token-selection file matching the training scenes.')
    rollout_dir: NonEmptyStr | None = Field(default=None, description='RLFT openscene_format directory with meta_datas/, sensor_blobs/, pdms_pkl/, plan_idx.csv and official all_scenes_pdm_averages_*.csv.')
    vocab_path: NonEmptyStr | None = Field(default=None, description='RLFT (8192,40,3) trajectory vocabulary used to generate the supplied candidate rewards.')
    normal_token_file: NonEmptyStr | None = Field(default=None, description='Optional RLFT normal-scene token/log_name file (YAML tokens list or one per line) whose frames receive fail_mask=0 and expert-trajectory imitation loss (loss.imi).')

class Input(InputModel):
    training_mode: Literal['ilft', 'rlft'] = Field(default='ilft', description='Post-training objective; required data depends on this mode.')
    training_data: TrainingData = Field(description='Converted ILFT annotations or complete RLFT rollout data, as specified by TrainingData.')
    base_checkpoint: NonEmptyStr | None = Field(default=None, description='Policy checkpoint to update; the adapter resolves the same fixed artifact policy_runner uses when omitted.')
    config_path: NonEmptyStr | None = Field(default=None, description='Optional mode-appropriate native model/training configuration.')
    epochs: PositiveInt = Field(default=1, description='Number of training epochs.')
    worldengine_root: NonEmptyStr | None = Field(default=None, description='Optional WorldEngine source root.')
    python: NonEmptyStr | None = Field(default=None, description='Optional AlgEngine training interpreter.')
    work_dir: NonEmptyStr | None = Field(default=None, description='Optional export parent; execution uses an isolated runtime task.')
    timeout: PositiveInt = Field(default=86400, description='Training process timeout in seconds.')
    seed: Annotated[int, Field(ge=0)] = Field(default=0, description='Random seed for this training run.')
    max_pdm_score: float | None = Field(default=None, description='Optional upper bound for RLFT failure scene selection (score < max_pdm_score); None keeps default <= 0.0.')
    kl_weight: Annotated[float, Field(ge=0.0)] | None = Field(default=None, description='Optional Reverse KL anchor weight D_KL(pi_theta || pi_ref) in TrajScoringHeadRL.')
    samples_per_gpu: PositiveInt | None = Field(default=None, description='Optional batch size per GPU override.')
    workers_per_gpu: Annotated[int, Field(ge=0)] | None = Field(default=None, description='Optional dataloader workers per GPU override.')
    warmup_iters: Annotated[int, Field(ge=0)] | None = Field(default=None, description='Optional LR warmup iterations override.')


    @model_validator(mode="before")
    @classmethod
    def _infer_training_mode(cls, value):
        if isinstance(value, dict) and "training_mode" not in value:
            td = value.get("training_data")
            if isinstance(td, dict) and td.get("rollout_dir") and not td.get("ann_file"):
                return {**value, "training_mode": "rlft"}
        return value

    @model_validator(mode="after")
    def validate_mode(self):
        t = self.training_data
        if self.training_mode == "ilft":
            if not t.ann_file:
                raise ValueError("ilft requires training_data.ann_file")
            if t.rollout_dir or t.vocab_path or t.manifest_path or t.normal_token_file:
                raise ValueError("rollout_dir/vocab_path/normal_token_file belong to rlft, not ilft")
        else:
            if not t.rollout_dir or not t.vocab_path:
                raise ValueError("rlft requires training_data.rollout_dir and vocab_path")
            if t.ann_file:
                raise ValueError("rlft uses rollout data; ann_file is for ilft")
        return self

class Output(OutputModel):
    checkpoint: NonEmptyStr = Field(description='Checkpoint produced by training.')
    training_mode: Literal['ilft', 'rlft'] = Field(description='Actual executed mode.')
    log_path: NonEmptyStr = Field(description='Training log path.')
    training_audit: dict[str, Any] | None = Field(default=None, description='Recorded losses, finite-value checks and parameter-update audit.')
    data_preparation: dict[str, Any] | None = Field(default=None, description='Mode-specific training input preparation summary.')
