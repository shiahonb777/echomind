"""EchoMind: sample-efficient language model training framework.

Public API:
  EchoMind                    - main model class
  EchoOutput                  - forward output dataclass
  TransformerBaseline         - in-tree max baseline for benchmarking
  Config / ModelConfig / DataConfig / TrainConfig
  default_config              - returns a baseline-validated Config
  build_datasets              - WikiText-2 + tokenizer + PackedDataset
  PackedDataset
  train_or_load_tokenizer
  evaluate                    - bpb evaluation on a PackedDataset
  load_checkpoint / save_checkpoint
  load_model_for_generation
  sample                      - top-k/top-p sampling
"""
__version__ = "0.1.0"

from .baseline import TransformerBaseline, TransformerBaselineConfig
from .checkpoint import load_checkpoint, save_checkpoint
from .config import Config, DataConfig, ModelConfig, TrainConfig, default_config
from .data import PackedDataset, build_datasets, train_or_load_tokenizer
from .eval import EvalResult, evaluate
from .generate import load_model_for_generation, sample
from .icl_eval import ICLConfig, ICLResult, evaluate_icl
from .induction import InductionResult, induction_score
from .model import EchoLayer, EchoMind, EchoOutput
from .mqar import MQARConfig, MQARDataset, mqar_accuracy, mqar_loss
from .recall_loss import RecallPressureConfig, RecallPressureLoss

__all__ = [
    "__version__",
    "EchoMind",
    "EchoLayer",
    "EchoOutput",
    "TransformerBaseline",
    "TransformerBaselineConfig",
    "Config",
    "DataConfig",
    "ModelConfig",
    "TrainConfig",
    "default_config",
    "build_datasets",
    "PackedDataset",
    "train_or_load_tokenizer",
    "evaluate",
    "EvalResult",
    "load_checkpoint",
    "save_checkpoint",
    "load_model_for_generation",
    "sample",
    "MQARConfig",
    "MQARDataset",
    "mqar_accuracy",
    "mqar_loss",
    "InductionResult",
    "induction_score",
    "ICLConfig",
    "ICLResult",
    "evaluate_icl",
    "RecallPressureConfig",
    "RecallPressureLoss",
]
