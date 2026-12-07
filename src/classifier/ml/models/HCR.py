from __future__ import annotations

import logging
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterable

import fsspec
import torch
import torch.nn.functional as F
import torch.types as tt
from src.classifier.config.scheduler import SkimStep
from src.classifier.config.setting.HCR import Input, InputBranch, Output
from src.classifier.config.setting.ml import SplitterKeys, Training
from src.classifier.config.state.label import MultiClass
from torch import Tensor

from ...algorithm.utils import Selector, map_batch, to_num
from ...nn.blocks.HCR import HCR
from ...nn.schedule import MilestoneStep, Schedule
from ...utils import MemoryViewIO
from .. import BatchType
from ..benchmarks.multiclass import ROC
from ..evaluation import Evaluation, EvaluationStage
from ..skimmer import Skimmer, Splitter
from ..training import (
    BenchmarkStage,
    Model,
    MultiStageTraining,
    OutputStage,
    TrainingStage,
)

if TYPE_CHECKING:
    from src.storage.eos import PathLike


def _amp_autocast(device):
    """Mixed-precision autocast context, set by cfg.Training.precision on CUDA only.

    '' (default) returns a nullcontext -> exact fp32 behaviour. 'fp16'/'bf16' wrap the
    forward passes (train/validate/evaluate) to ~halve activation memory; the GBN
    running-stats update (updateMeanStd) is intentionally left outside. bf16 keeps the
    fp32 exponent range (no overflow) and is the choice for very wide nets.
    """
    p = Training.precision
    if p in ("fp16", "bf16") and getattr(device, "type", str(device)) == "cuda":
        dtype = torch.bfloat16 if p == "bf16" else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return nullcontext()


@dataclass
class HCRArch:
    __skip_save = frozenset(("loss",))

    loss: Callable[[BatchType], Tensor] = None
    n_features: int = 8
    attention: bool = True
    use_attention_gate: bool = False
    use_kv_proj: bool = False

    @classmethod
    def load(cls, saved: dict[str]):
        obj = cls()
        for k, v in saved.items():
            if k in cls.__annotations__:
                setattr(obj, k, v)
        return obj

    def save(self):
        return {
            k: getattr(self, k)
            for k in self.__annotations__
            if k not in self.__skip_save
        }


@dataclass
class GBNSchedule(MilestoneStep):
    n_batches: int = 64
    milestones: list[int] = (1, 3, 6, 10, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)
    gamma: float = 0.25

    def __post_init__(self):
        self.milestones = sorted(self.milestones)
        self._last_bs = self.n_batches
        self.reset()

    def get_bs(self):
        self._last_bs = int(self.n_batches * (self.gamma**self.milestone))
        return self._last_bs

    def get_last_bs(self):
        return self._last_bs


@dataclass
class HCRBenchmarks:
    rocs: Iterable[ROC] = ()
    scalars: Iterable[Callable[[BatchType], dict[str, Tensor]]] = None
    fit_quality: Iterable = ()


def _HCRInput(batch: BatchType, device: tt.Device, selection: Tensor = None):
    for k, v in batch.items():
        batch[k] = v.to(device, non_blocking=True)
    inputs = [batch[k] for k in (Input.CanJet, Input.NotCanJet, Input.ancillary)]
    if selection is not None:
        selection = selection.to(device, non_blocking=True)
        inputs = [i[selection] for i in inputs]
    return inputs


class _HCRSkim(Skimmer):
    def __init__(
        self,
        nn: HCR,
        device: tt.Device,
        splitter: Splitter,
    ):
        self._nn = nn
        self._device = device
        self._splitter = splitter

    @torch.no_grad()
    def train(self, batch: BatchType):
        selections = self._splitter.step(batch)
        if self._nn is not None and selections[SplitterKeys.training].sum() > 0:
            self._nn.updateMeanStd(
                *_HCRInput(batch, self._device, selections[SplitterKeys.training])
            )
        return super().train(batch)


class HCRModel(Model):
    def __init__(
        self,
        device: tt.Device,
        arch: HCRArch,
        benchmarks: HCRBenchmarks,
    ):
        self._loss = arch.loss
        self._device = device
        self._gbn = None
        self._arch = arch
        self._nn = HCR(
            dijetFeatures=arch.n_features,
            quadjetFeatures=arch.n_features,
            ancillaryFeatures=InputBranch.feature_ancillary,
            canJetFeatures=InputBranch.feature_CanJet,
            useOthJets=("attention" if arch.attention else ""),
            device=device,
            nClasses=MultiClass.n_trainable(),
            use_attention_gate=arch.use_attention_gate,
            use_kv_proj=arch.use_kv_proj,
        )
        self._benchmarks = benchmarks

    @property
    def ghost_batch(self):
        return self._gbn

    @ghost_batch.setter
    def ghost_batch(self, gbn: GBNSchedule):
        self._gbn = gbn
        if gbn is None:
            self._nn.setGhostBatches(0, False)
        else:
            self._gbn.reset()
            self._nn.setGhostBatches(self._gbn.n_batches, False)

    @property
    def hyperparameters(self) -> dict[str]:
        return {
            "n ghost batch": (
                self.ghost_batch.get_last_bs() if self.ghost_batch is not None else 0
            )
        }

    @property
    def nn(self):
        return self._nn

    def train(self, batch: BatchType) -> Tensor:
        with _amp_autocast(self._device):
            c, q = self._nn(*_HCRInput(batch, self._device))
            batch[Output.quadjet_raw] = q
            batch[Output.class_raw] = c
            return self._loss(batch)

    def validate(self, batches: Iterable[BatchType]) -> dict[str]:
        weight = 0.0
        scalars = defaultdict(float)
        scalar_funcs = self._benchmarks.scalars
        rocs = [r.copy() for r in (self._benchmarks.rocs or [])]
        fit_qualities = [f.copy() for f in (self._benchmarks.fit_quality or [])]
        for batch in batches:
            inputs = _HCRInput(batch, self._device)
            if fit_qualities:
                # HCR.dataPrep rewrites the jet tensors in place (log(1+pt), eta sign); the
                # fit-quality benchmark reads the original kinematics from the batch
                inputs = [i.clone() for i in inputs]
            with _amp_autocast(self._device):
                c, q = self._nn(*inputs)
            c, q = c.float(), q.float()
            batch |= {
                Output.quadjet_raw: q,
                Output.class_raw: c,
                Output.class_prob: F.softmax(c, dim=1),
            }
            sumw = to_num(batch[Input.weight].sum())
            if scalar_funcs is None:
                if MultiClass.n_nontrainable() == 0:
                    scalars["loss"] += to_num(self._loss(batch)) * sumw
            else:
                for func in scalar_funcs:
                    measured = func(batch)
                    for name, value in measured.items():
                        scalars[name] += to_num(value) * sumw
            weight += sumw
            for roc in rocs:
                roc.update(batch)
            for fq in fit_qualities:
                fq.update(batch)
        for k in scalars:
            scalars[k] /= weight
        res = {"scalars": scalars, "roc": [r.to_json() for r in rocs]}
        if fit_qualities:
            res["fit_quality"] = [fq.to_json() for fq in fit_qualities]
        return res

    def step(self, epoch: int = None):
        if self.ghost_batch is not None and self.ghost_batch.step(epoch):
            self._nn.setGhostBatches(self.ghost_batch.get_bs(), False)


class HCRTraining(MultiStageTraining):
    def __init__(
        self,
        arch: HCRArch,
        ghost_batch: GBNSchedule,
        cross_validation: Splitter,
        training_schedule: Schedule,
        finetuning_schedule: Schedule = None,
        benchmarks: HCRBenchmarks = None,
        pretrained_weights: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._arch = arch
        self._ghost_batch = ghost_batch
        self._splitter = cross_validation
        self._training = training_schedule
        self._finetuning = finetuning_schedule
        self._benchmarks = benchmarks or HCRBenchmarks()
        self._pretrained_weights = pretrained_weights
        self._HCR: HCRModel = None

    def stages(self):
        self._HCR = HCRModel(
            device=self.device,
            arch=self._arch,
            benchmarks=self._benchmarks,
        )
        self._HCR.ghost_batch = self._ghost_batch
        self._HCR.to(self.device)
        if self._pretrained_weights is not None:
            if self._pretrained_weights.endswith(".pkl"):
                path = self._pretrained_weights
            else:
                offset = self.metadata.get("offset", 0)
                # saved models are named model_<...>__offset_{N}__<...>.pkl (filename(metadata));
                # also accept the compact _offset{N}_ form. Resolved through fsspec, so the
                # directory can be remote (root://, e.g. an earlier roast's classifier/<label>)
                # as well as local; matches (files directly in the directory) are returned as
                # URLs under the given directory, whatever path form the filesystem's glob uses.
                url = self._pretrained_weights.rstrip("/")
                fs, root = fsspec.core.url_to_fs(url)
                root = root.rstrip("/")
                names = [f"*__offset_{offset}__*.pkl", f"*_offset{offset}_*.pkl"]
                pattern = " | ".join(f"{url}/{n}" for n in names)
                matches = sorted(
                    {f"{url}/{m.rstrip('/').rsplit('/', 1)[-1]}" for n in names for m in fs.glob(f"{root}/{n}")}
                )
                if not matches:
                    raise FileNotFoundError(
                        f"No pretrained weights found for offset {offset} in "
                        f"{self._pretrained_weights}. Pattern: {pattern}"
                    )
                if len(matches) > 1:
                    raise FileNotFoundError(
                        f"Ambiguous pretrained weights for offset {offset} in "
                        f"{self._pretrained_weights}: {matches}. "
                        f"Use a more specific directory or pass a direct .pkl path."
                    )
                path = matches[0]
            logging.info(f"Warm-starting from {path}")
            with fsspec.open(path, "rb") as f:
                saved = torch.load(f, map_location=self.device, weights_only=False)
            self._HCR.nn.load_state_dict(saved["model"])
        self._splitter.setup(self.dataset)
        skim = _HCRSkim(self._HCR._nn, self.device, self._splitter)
        yield TrainingStage(
            name="Initialization",
            model=skim,
            schedule=SkimStep(),
            training=self.dataset,
            # the skim accumulates the input mean/std (not in any state dict): never resume it
            checkpoint=False,
        )
        self._HCR.nn.initMeanStd()
        validation_sets = self._splitter.get()
        training_set = validation_sets[SplitterKeys.training]
        yield BenchmarkStage(
            name="Baseline",
            model=self._HCR,
            validation=validation_sets,
        )
        yield TrainingStage(
            name="Training",
            model=self._HCR,
            schedule=self._training,
            training=training_set,
            validation=validation_sets,
        )
        self._HCR.ghost_batch = None
        if self._finetuning is not None:
            layers = self._HCR._nn.layers
            layers.setLayerRequiresGrad(
                requires_grad=False, index=self._HCR._nn.embedding_layers()
            )
            yield TrainingStage(
                name="Finetuning",
                model=self._HCR,
                schedule=self._finetuning,
                training=training_set,
                validation=validation_sets,
            )
            self._HCR.ghost_batch = self._ghost_batch
            layers.setLayerRequiresGrad(requires_grad=True)
        output_stage = OutputStage(name="Final", path=f"{self.name}__{self.uuid}.pkl")
        output_path = output_stage.absolute_path
        if not output_path.is_null:
            logging.info(f"Saving model to {output_path}")
            with fsspec.open(output_path, "wb") as f:
                torch.save(
                    {
                        "model": self._HCR.nn.state_dict(),
                        "metadata": self.metadata,
                        "uuid": self.uuid,
                        "label": MultiClass.trainable_labels,
                        "arch": self._arch.save(),
                        "input": {
                            k: getattr(InputBranch, k)
                            for k in (
                                "feature_ancillary",
                                "feature_CanJet",
                                "feature_NotCanJet",
                                "n_NotCanJet",
                            )
                        },
                    },
                    MemoryViewIO(f),
                )
            yield output_stage


class HCRModelEval(Model):
    def __init__(
        self,
        device: tt.Device,
        saved: dict[str],
        splitter: Splitter,
        mapping: Callable[[BatchType], BatchType],
    ):
        self._device = device
        self._splitter = splitter
        self._mapping = mapping
        self._classes = saved["label"]
        for k in saved["input"].keys():
            if getattr(InputBranch, k) != saved["input"][k]:
                raise ValueError(
                    f'Input features "{k}" mismatch: training={saved["input"][k]}, evaluation={getattr(InputBranch, k)}'
                )
        self._arch = HCRArch.load(saved["arch"])
        self._nn = HCR(
            dijetFeatures=self._arch.n_features,
            quadjetFeatures=self._arch.n_features,
            ancillaryFeatures=InputBranch.feature_ancillary,
            canJetFeatures=InputBranch.feature_CanJet,
            useOthJets=("attention" if self._arch.attention else ""),
            device=device,
            nClasses=len(self._classes),
            use_attention_gate=self._arch.use_attention_gate,
            use_kv_proj=self._arch.use_kv_proj,
        )
        self._nn.load_state_dict(saved["model"])

    @property
    def nn(self):
        return self._nn

    def evaluate(self, batch: BatchType) -> BatchType:
        selection = self._splitter.split(batch)[SplitterKeys.validation]
        selector = Selector(selection)
        with _amp_autocast(self._device):
            c, q = self._nn(*_HCRInput(batch, self._device, selection))
        c, q = c.float(), q.float()
        c_prob = F.softmax(c, dim=1).cpu()
        q_prob = F.softmax(q, dim=1).cpu()
        output = {
            "q_1234": q_prob[:, 0],
            "q_1324": q_prob[:, 1],
            "q_1423": q_prob[:, 2],
        }
        for i, label in enumerate(self._classes):
            output[f"p_{label}"] = c_prob[:, i]
        return selector.pad(map_batch(self._mapping, output))


class HCREvaluation(Evaluation):
    def __init__(
        self,
        saved_model: PathLike,
        cross_validation: Splitter,
        output_definition: Callable[[BatchType], BatchType],
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._model = saved_model
        self._splitter = cross_validation
        self._mapping = output_definition

    def stages(self):
        with fsspec.open(self._model, "rb") as f:
            load_kw = {}
            if self.device.type == "cpu":
                load_kw["map_location"] = torch.device("cpu")
            saved = torch.load(f, weights_only=False, **load_kw)
        self._HCR = HCRModelEval(
            device=self.device,
            saved=saved,
            splitter=self._splitter,
            mapping=self._mapping,
        )
        self._HCR.to(self.device)
        yield EvaluationStage(
            name="Evaluation",
            model=self._HCR,
            dataset=self.dataset,
            dumper_kwargs={"name": self.name},
        )


class HCRMultiModelEval(Model):
    """Single-pass evaluator that runs all k-fold models on one EOS read per batch."""

    def __init__(self, device: tt.Device, models: list[HCRModelEval]):
        self._device = device
        self._models = models
        self._nn = torch.nn.ModuleList([m.nn for m in models])

    @property
    def nn(self):
        return self._nn

    def evaluate(self, batch: BatchType) -> BatchType:
        n = len(next(iter(batch.values())))
        # Move inputs to device once per batch, shared read-only across folds
        gpu_inputs = [
            batch[k].to(self._device, non_blocking=True)
            for k in (Input.CanJet, Input.NotCanJet, Input.ancillary)
        ]
        accum: dict[str, torch.Tensor] = {}
        counts = torch.zeros(n, dtype=torch.int32)

        for model_eval in self._models:
            selection = model_eval._splitter.split(batch)[SplitterKeys.validation]
            if not torch.any(selection):
                continue
            sel_gpu = selection.to(self._device, non_blocking=True)
            # Clone sliced inputs because HCR.dataPrep mutates CanJet/NotCanJet in-place
            sub_inputs = [t[sel_gpu].clone() for t in gpu_inputs]
            with _amp_autocast(self._device):
                c, q = model_eval._nn(*sub_inputs)
            c, q = c.float(), q.float()
            c_prob = F.softmax(c, dim=1).cpu()
            q_prob = F.softmax(q, dim=1).cpu()
            output = {
                "q_1234": q_prob[:, 0],
                "q_1324": q_prob[:, 1],
                "q_1423": q_prob[:, 2],
            }
            for i, label in enumerate(model_eval._classes):
                output[f"p_{label}"] = c_prob[:, i]
            mapped = map_batch(model_eval._mapping, output)
            sel_cpu = selection.cpu()
            for k, v in mapped.items():
                if k not in accum:
                    accum[k] = torch.zeros((n, *v.shape[1:]), dtype=v.dtype)
                accum[k][sel_cpu] += v
            counts[sel_cpu] += 1

        # Average overlapping predictions (exact MergeMean); NaN where count == 0
        zero_mask = counts == 0
        denom = counts.clamp(min=1).to(torch.float32)
        for k, v in accum.items():
            if v.is_floating_point():
                v = v / denom.view(-1, *([1] * (v.ndim - 1)))
                if torch.any(zero_mask):
                    v[zero_mask] = float("nan")
                accum[k] = v
        return accum


class HCRMultiEvaluation(Evaluation):
    """Evaluate a group of k-fold HCR models in a single pass over the dataset."""

    def __init__(
        self,
        models: list[tuple[PathLike, Splitter]],
        output_definition: Callable[[BatchType], BatchType],
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._models = models
        self._mapping = output_definition

    def stages(self):
        load_kw = {}
        if self.device.type == "cpu":
            load_kw["map_location"] = torch.device("cpu")
        eval_models = []
        for saved_model, splitter in self._models:
            with fsspec.open(saved_model, "rb") as f:
                saved = torch.load(f, weights_only=False, **load_kw)
            m = HCRModelEval(
                device=self.device,
                saved=saved,
                splitter=splitter,
                mapping=self._mapping,
            )
            m.to(self.device)
            eval_models.append(m)
        self._HCR = HCRMultiModelEval(device=self.device, models=eval_models)
        yield EvaluationStage(
            name="Evaluation",
            model=self._HCR,
            dataset=self.dataset,
            dumper_kwargs={"name": self.name},
        )
