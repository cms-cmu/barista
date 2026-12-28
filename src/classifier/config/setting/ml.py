from __future__ import annotations

from typing import Any

from src.classifier.task import GlobalSetting


class DataLoader(GlobalSetting):
    "DataLoader configuration"

    optimize_sliceable_dataset: bool = True
    "optimize for SliceableDataset. (best for small datasets that can be fully loaded into memory)"
    gpu_resident: bool = True
    "stage training NamedTensorDataset on the training CUDA device to eliminate CPU-GPU transfer overhead"
    batch_skim: int = 2**17
    "batch size for skimming"
    batch_eval: int = 2**15
    "batch size for evaluation"

    pin_memory: bool = True
    "only for torch.DataLoader"
    num_workers: int = 0
    "only for torch.DataLoader"
    persistent_workers: bool = True
    "only for torch.DataLoader"

    @classmethod
    def get__persistent_workers(cls, value: bool) -> bool:
        if cls.num_workers == 0:
            return False
        return value


class KFold(GlobalSetting):
    "KFolding dataset splitter"

    offset: str = "offset"
    "key of the offset in the input batch"
    offset_dtype: str = "uint64"
    "dtype of the offset tensor"


class Training(GlobalSetting):
    "Multistage training"

    disable_benchmark: bool = False
    "disable unnecessary benchmark steps"

    precision: str = ""
    "mixed-precision mode on CUDA: '' (off, exact fp32), 'fp16', or 'bf16'. "
    "Both halve activation memory (fit wider nets / larger batches in the 24 GB MPS "
    "cap) and use tensor cores. fp16 needs a GradScaler and OVERFLOWS for very wide "
    "nets (n_features>~60 diverges to nan); bf16 has the fp32 exponent range so it "
    "does NOT overflow (use it for big nets) at the cost of a little mantissa "
    "precision. NOTE: changes numerics at the ~1e-4 level, so do not mix precisions "
    "in a comparison finer than that."

    seed: int | None = 666
    "random seed for model weight initialization and batch shuffling reproducibility (default: 666)"

    cuda_graph_max_bs: int = 16384
    "enable automatic CUDA Graph capture for training epochs with batch_size <= this threshold (0 disables)"

    max_grad_norm: float = 10.0
    "global L2 gradient norm clipping threshold before optimizer.step() (<= 0 disables)"

    compile: str = ""
    "opt-in torch.compile mode for CoReNet training/evaluation: '' (off), 'default', 'reduce-overhead', 'max-autotune', or 'max-autotune-no-cudagraphs'"

    export_onnx: bool = True
    "export CoReNet models to .onnx + .json alongside .pkl at the end of training (skipped with a warning if onnx is not installed)"
    onnx_opset: int = 17
    "ONNX opset version for CoReNet export"
    onnx_atol: float = 1e-4
    "maximum allowed |ONNX - PyTorch| probability difference when verifying exported CoReNet"

    @classmethod
    def set__precision(cls, value: str):
        v = (value or "").lower()
        if v in ("", "fp32", "none", "off"):
            return ""
        assert v in ("fp16", "bf16"), f"unknown precision {value!r} (use fp16/bf16)"
        return v

    @classmethod
    def set__seed(cls, value: Any):
        if value is ... or value is None or str(value).lower() in ("none", "null", "off", "false", ""):
            return None
        return int(value)

    @classmethod
    def set__compile(cls, value: Any):
        v = "" if value is None or value is ... else str(value).strip().lower()
        if v in ("", "none", "null", "off", "false", "0"):
            return ""
        if v in ("true", "on", "1"):
            return "default"
        allowed = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
        assert v in allowed, f"unknown compile mode {value!r} (use one of {allowed})"
        return v


class SplitterKeys(GlobalSetting):
    "keys in the splitter output"

    training: str = "training"
    validation: str = "validation"


class MultiClass(GlobalSetting):
    "Multiclass classification label manager"

    nontrainable_labels: set[str] = []

    @classmethod
    def set__nontrainable_labels(cls, value: list[str]):
        return set(value)
