from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import fsspec
import torch
import torch.types as tt
from src.classifier.config.setting import IO as cfg_IO
from src.classifier.config.setting import ml as cfg
from rich.pretty import pretty_repr
from torch import Tensor, nn
from torch.utils.data import Dataset

from ..monitor.progress import MessageType, Progress
from ..monitor.usage import Usage
from ..nn.dataset import simple_loader
from ..nn.schedule import Schedule
from ..process.device import Device
from ..task.special import interface
from ..typetools import WithUUID, filename
from ..utils import MemoryViewIO
from . import BatchType, clear_cache

if TYPE_CHECKING:
    from src.storage.eos import PathLike


def _path_exists(p) -> bool:
    if p is None:
        return False
    try:
        if hasattr(p, "exists"):
            return p.exists() if callable(p.exists) else bool(p.exists)
        elif hasattr(p, "is_file"):
            return p.is_file()
    except Exception:
        pass
    return False


def _path_rm(p) -> None:
    if p is None:
        return
    try:
        if hasattr(p, "unlink"):
            p.unlink(missing_ok=True)
        elif hasattr(p, "rm"):
            p.rm()
    except Exception:
        pass


class _WeightAverage:
    """Average of the model weights over a window of epochs, swapped into the model at the end.

    Configured by the training schedule (see FixedStep):
      average        "swa": uniform mean of the weights at the end of each epoch in the window;
                     "ema": exponential moving average updated after every optimizer step
      average_start  first epoch of the window (1-based)
      average_end    epoch after which the average replaces the live weights (default: the
                     schedule's last epoch). Training continues from the average afterwards, so
                     e.g. averaging the constant-LR plateau and swapping before the LR decay
                     starts the decay from the averaged weights.
      ema_decay      EMA decay per optimizer step
    Only parameters are averaged; buffers (e.g. the frozen input mean/std) are left as they are.
    """

    def __init__(self, mode: str, start: int, end: int, decay: float, params: list):
        self.mode, self.start, self.end, self.decay = mode, start, end, decay
        self.params = params
        self.avg: list[Tensor] = None
        self.n = 0
        self.swapped = False

    @classmethod
    def from_schedule(cls, schedule: Schedule, module: nn.Module):
        mode = getattr(schedule, "average", None)
        if not mode:
            return None
        mode = str(mode).lower()
        if mode not in ("swa", "ema"):
            raise ValueError(f"schedule average={mode!r}: expected 'swa' or 'ema'")
        start = int(getattr(schedule, "average_start", None) or 1)
        end = getattr(schedule, "average_end", None)
        end = int(end) if end else int(schedule.epoch)
        if end < start:
            raise ValueError(f"schedule average window [{start}, {end}] is empty")
        decay = float(getattr(schedule, "ema_decay", None) or 0.999)
        return cls(mode, start, end, decay, list(module.parameters()))

    def __repr__(self):
        extra = f", decay {self.decay}" if self.mode == "ema" else ""
        return f"{self.mode} over epochs {self.start}-{self.end}{extra}"

    @torch.no_grad()
    def _take(self):
        self.avg = [p.detach().clone() for p in self.params]
        self.n = 1

    @torch.no_grad()
    def on_step(self, epoch: int):
        """After every optimizer step of `epoch` (EMA)."""
        if self.mode != "ema" or self.swapped or not (self.start <= epoch <= self.end):
            return
        if self.avg is None:
            self._take()
            return
        for a, p in zip(self.avg, self.params):
            a.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        self.n += 1

    @torch.no_grad()
    def on_epoch_end(self, epoch: int) -> bool:
        """After the optimization of `epoch`, before its benchmark. Returns True when the average
        was just swapped into the model (so the epoch's benchmark is that of the average)."""
        if self.swapped:
            return False
        if self.mode == "swa" and self.start <= epoch <= self.end:
            if self.avg is None:
                self._take()
            else:
                self.n += 1
                for a, p in zip(self.avg, self.params):
                    a.add_(p.detach() - a, alpha=1.0 / self.n)
        if epoch >= self.end and self.avg is not None:
            for a, p in zip(self.avg, self.params):
                p.copy_(a)
            self.swapped = True
            return True
        return False

    def state_dict(self) -> dict:
        return {
            "avg": None if self.avg is None else [a.detach().cpu() for a in self.avg],
            "n": self.n,
            "swapped": self.swapped,
        }

    def load_state_dict(self, state: dict):
        if not state:
            return
        avg = state.get("avg")
        self.avg = None if avg is None else [a.to(p.device) for a, p in zip(avg, self.params)]
        self.n = int(state.get("n", 0))
        self.swapped = bool(state.get("swapped", False))


@dataclass(kw_only=True)
class Stage(ABC):
    name: str

    @abstractmethod
    def run(self, trainer: MultiStageTraining) -> dict[str]: ...

    @property
    def stage(self):
        return self.__class__.__name__.removesuffix("Stage")


@dataclass(kw_only=True)
class BenchmarkStage(Stage):
    model: Model
    validation: dict[str, Dataset]

    @staticmethod
    def _loader_benchmark(dataset: Dataset, msg: MessageType = None):
        return simple_loader(
            dataset,
            report_progress=msg,
            batch_size=cfg.DataLoader.batch_eval,
            shuffle=False,
            drop_last=False,
        )

    def _init_benchmark(self):
        return {
            k: self._loader_benchmark(v, ("batch", "benchmark", k))
            for k, v in self.validation.items()
        }

    def _iter_benchmark(
        self, trainer: MultiStageTraining, loaders: dict[str, Iterable[BatchType]]
    ):
        benchmark = {}
        self.model.nn.eval()
        with torch.no_grad():
            for k, v in loaders.items():
                if len(v) == 0:
                    continue
                trainer.cleanup()
                Usage.checkpoint(self.name, "benchmark", k, "start")
                benchmark[k] = self.model.validate(v)
                Usage.checkpoint(self.name, "benchmark", k, "finish")
        return benchmark

    @property
    def _skip_benchmark(self):
        return cfg.Training.disable_benchmark

    def run(self, trainer: MultiStageTraining):
        return {
            "stage": self.stage,
            "name": self.name,
            "benchmarks": (
                self._iter_benchmark(trainer, self._init_benchmark())
                if not self._skip_benchmark
                else {}
            ),
        }


def _non_finite_state_dict_keys(state_dict: dict) -> list[str]:
    return [
        k
        for k, v in state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()
    ]


@dataclass(kw_only=True)
class TrainingStage(BenchmarkStage):
    schedule: Schedule
    training: Dataset
    validation: dict[str, Dataset] = None
    # per-epoch checkpoint / resume; off for stages whose effect is not in the model, optimizer and
    # schedule state (e.g. the HCR Initialization skim, which accumulates the input mean/std)
    checkpoint: bool = True

    @property
    def _skip_benchmark(self):
        return (not self.schedule.require_benchmark) and (
            super()._skip_benchmark
            or (self.validation is None)
            or (self.model.validate is NotImplemented)
        )

    def run(self, trainer: MultiStageTraining):
        history = {
            "stage": self.stage,
            "name": self.name,
            "parameters": self.model.n_parameters,
        }
        opt = self.schedule.optimizer(self.model.parameters())
        # GradScaler only for fp16 (bf16 has fp32 range, needs no loss scaling; off ->
        # disabled). When disabled, the loop below takes the exact original fp32 path.
        scaler = torch.amp.GradScaler("cuda", enabled=cfg.Training.precision == "fp16")
        lr = self.schedule.lr_scheduler(opt)
        bs_kwargs = {"shuffle": True, "drop_last": True}
        seed_batches = trainer.metadata.get("seed_batches", trainer.metadata.get("seed_train"))
        if seed_batches is not None:
            bs_kwargs.setdefault("seed", seed_batches)
        bs = self.schedule.bs_scheduler(
            self.training,
            **bs_kwargs,
        )
        if not self._skip_benchmark:
            benchmarks = []
            validation = self._init_benchmark()
        else:
            benchmarks = None
        # training
        p_epoch = Progress.new(self.schedule.epoch, ("epoch", self.name))
        logging.info(f"Start {self.name}")
        start = datetime.now()

        # Checkpoint path for intermediate state recovery.
        # Prefer local CLASSIFIER_CHECKPOINT_DIR if set, otherwise cfg_IO.output.
        ckpt_dir = None
        if "CLASSIFIER_CHECKPOINT_DIR" in os.environ and os.environ["CLASSIFIER_CHECKPOINT_DIR"]:
            ckpt_dir = Path(os.environ["CLASSIFIER_CHECKPOINT_DIR"])
            try:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

        if not self.checkpoint:
            ckpt_path = None
        elif ckpt_dir is not None:
            ckpt_path = ckpt_dir / f"checkpoint_{trainer.name}_{self.name}.pt"
        elif not cfg_IO.output.is_null:
            ckpt_path = cfg_IO.output / f"checkpoint_{trainer.name}_{self.name}.pt"
        else:
            ckpt_path = None

        average = _WeightAverage.from_schedule(self.schedule, self.model.nn)
        if average is not None:
            logging.info(f"{self.name}: weight averaging, {average}")

        start_epoch = 0
        ckpt_to_load = None
        candidates = []
        if not self.checkpoint:
            pass
        elif ckpt_path is not None:
            candidates.append(ckpt_path)
        if self.checkpoint and ckpt_dir is not None:
            candidates.append(ckpt_dir / f"checkpoint_{trainer.name}_{self.name}.pt")
        if self.checkpoint and not cfg_IO.output.is_null:
            remote_ckpt = cfg_IO.output / f"checkpoint_{trainer.name}_{self.name}.pt"
            if str(remote_ckpt) != str(ckpt_path):
                candidates.append(remote_ckpt)

        for cp in candidates:
            if _path_exists(cp):
                ckpt_to_load = cp
                break

        if ckpt_to_load is not None:
            try:
                logging.info(f"Loading checkpoint from {ckpt_to_load} to resume training...")
                with fsspec.open(ckpt_to_load, "rb") as f:
                    ckpt = torch.load(f, map_location=trainer.device, weights_only=False)
                ckpt_state = ckpt["model_state_dict"]
                non_finite = _non_finite_state_dict_keys(ckpt_state)
                if non_finite:
                    logging.warning(
                        f"Checkpoint {ckpt_to_load} contains non-finite (NaN/Inf) tensors "
                        f"in {non_finite[:10]}. Discarding poisoned checkpoint and starting fresh."
                    )
                    start_epoch = 0
                else:
                    self.model.nn.load_state_dict(ckpt_state)
                    opt.load_state_dict(ckpt["opt_state_dict"])
                    if "lr_state_dict" in ckpt:
                        lr.load_state_dict(ckpt["lr_state_dict"])
                    if scaler.is_enabled() and "scaler_state_dict" in ckpt:
                        scaler.load_state_dict(ckpt["scaler_state_dict"])
                    start_epoch = ckpt.get("epoch", 0)
                    if benchmarks is not None and "benchmarks" in ckpt:
                        benchmarks = ckpt["benchmarks"]
                    if average is not None:
                        average.load_state_dict(ckpt.get("average_state"))
                    if hasattr(self.schedule, "load_state_dict") and ckpt.get("schedule_state") is not None:
                        self.schedule.load_state_dict(ckpt["schedule_state"])
                    if 0 < start_epoch < self.schedule.epoch:
                        # the batch-size and ghost-batch schedules are set from the epoch number at the
                        # end of each epoch: put them where the uninterrupted training would be
                        self.schedule.bs_step(bs, {"hyperparameters": {"epoch": start_epoch}})
                        if self.model.step is not NotImplemented:
                            self.model.step(start_epoch)
                    logging.info(
                        f"Successfully resumed {self.name} from epoch {start_epoch} "
                        f"(batch size {bs.dataloader.batch_size})"
                    )
            except Exception as e:
                logging.warning(f"Could not load checkpoint from {ckpt_to_load}: {e}. Starting fresh.")
                start_epoch = 0

        if start_epoch >= self.schedule.epoch:
            logging.info(
                f"Stage {self.name} already completed all {self.schedule.epoch} epochs. Skipping."
            )
            if benchmarks is not None:
                history["training"] = benchmarks
            return history

        for epoch in range(start_epoch, self.schedule.epoch):
            epoch = epoch + 1
            epoch_start = datetime.now()
            trainer.cleanup()
            Usage.checkpoint(self.name, f"epoch{epoch}", "optimize")
            self.model.nn.train()
            n_batches = len(bs.dataloader)
            if n_batches > 0:
                p_batch = Progress.new(n_batches, "batch")
            cur_bs = getattr(bs.dataloader, "batch_size", None)
            use_cg = (
                self.checkpoint
                and getattr(trainer.device, "type", str(trainer.device)) == "cuda"
                and cfg.Training.cuda_graph_max_bs > 0
                and cfg.Training.compile not in ("reduce-overhead", "max-autotune")
                and cur_bs is not None
                and cur_bs <= cfg.Training.cuda_graph_max_bs
                and n_batches > 5
                and not scaler.is_enabled()
                and (average is None or average.mode != "ema")
            )
            cg_graph = None
            cg_stream = None
            static_batch = None
            static_loss = None
            cg_warmup = 3
            log_every = 50
            if use_cg:
                cg_stream = torch.cuda.Stream(device=trainer.device)
                cg_stream.wait_stream(torch.cuda.current_stream(device=trainer.device))

            for i, batch in enumerate(bs.dataloader):
                if use_cg and i < cg_warmup:
                    try:
                        with torch.cuda.stream(cg_stream):
                            opt.zero_grad(set_to_none=True)
                            loss = self.model.train(batch)
                            if not isinstance(loss, torch.Tensor):
                                use_cg = False
                                torch.cuda.current_stream(device=trainer.device).wait_stream(cg_stream)
                                p_batch.update(i + 1, ("batch", "training", "skim"))
                                continue
                            loss.backward()
                            if cfg.Training.max_grad_norm > 0:
                                torch.nn.utils.clip_grad_norm_(
                                    self.model.parameters(), cfg.Training.max_grad_norm
                                )
                            opt.step()
                            del loss
                        if i == cg_warmup - 1:
                            torch.cuda.current_stream(device=trainer.device).wait_stream(cg_stream)
                    except Exception as e:
                        logging.warning(f"CUDA Graph warmup failed ({e}); falling back to eager.")
                        torch.cuda.current_stream(device=trainer.device).wait_stream(cg_stream)
                        use_cg = False
                    continue

                if use_cg and i == cg_warmup:
                    try:
                        static_batch = {
                            k: (v.to(trainer.device, non_blocking=True).clone() if isinstance(v, torch.Tensor) else v)
                            for k, v in batch.items()
                        }
                        cg_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg_graph):
                            opt.zero_grad(set_to_none=True)
                            cg_in = {
                                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                                for k, v in static_batch.items()
                            }
                            static_loss = self.model.train(cg_in)
                            static_loss.backward()
                            if cfg.Training.max_grad_norm > 0:
                                torch.nn.utils.clip_grad_norm_(
                                    self.model.parameters(), cfg.Training.max_grad_norm
                                )
                            opt.step()
                        cg_graph.replay()
                        logging.info(
                            f"{self.name}: epoch {epoch} using CUDA Graph (bs={cur_bs})"
                        )
                        continue
                    except Exception as e:
                        logging.warning(f"CUDA Graph capture failed ({e}); falling back to eager.")
                        use_cg = False
                        cg_graph = None
                        static_batch = None
                        static_loss = None
                        # fall through to eager for this batch

                if use_cg and cg_graph is not None:
                    for k, v in batch.items():
                        if isinstance(v, torch.Tensor):
                            static_batch[k].copy_(v, non_blocking=True)
                    cg_graph.replay()
                    if (i + 1) % log_every == 0 or (i + 1) == n_batches:
                        loss_val = static_loss.item()
                        p_batch.update(i + 1, ("batch", "training", f"loss={loss_val:.4g}"))
                    continue

                opt.zero_grad(set_to_none=True)
                loss = self.model.train(batch)
                if scaler.is_enabled() and isinstance(loss, torch.Tensor):
                    scaler.scale(loss).backward()
                    if cfg.Training.max_grad_norm > 0:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), cfg.Training.max_grad_norm
                        )
                    scaler.step(opt)
                    scaler.update()
                else:
                    if isinstance(loss, torch.Tensor):
                        loss.backward()
                        if cfg.Training.max_grad_norm > 0:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), cfg.Training.max_grad_norm
                            )
                        opt.step()
                if average is not None:
                    average.on_step(epoch)
                if isinstance(loss, torch.Tensor):
                    if (i + 1) % log_every == 0 or (i + 1) == n_batches:
                        loss_val = loss.item()
                        p_batch.update(i + 1, ("batch", "training", f"loss={loss_val:.4g}"))
                else:
                    p_batch.update(i + 1, ("batch", "training", "skim"))

            used_cg = cg_graph is not None
            if cg_graph is not None:
                torch.cuda.synchronize(device=trainer.device)
                del cg_graph, static_batch, static_loss, cg_stream
            if average is not None and average.on_epoch_end(epoch):
                logging.info(
                    f"{self.name}: epoch {epoch}: averaged weights ({average}, {average.n} "
                    f"{'snapshots' if average.mode == 'swa' else 'steps'}) swapped into the model"
                )
            benchmark = {
                "hyperparameters": {
                    "epoch": epoch,
                    "learning rate": lr.get_last_lr(),
                    "batch size": bs.dataloader.batch_size,
                }
                | self.model.hyperparameters,
            }
            if not self._skip_benchmark:
                benchmark["benchmarks"] = self._iter_benchmark(trainer, validation)
                benchmarks.append(benchmark)
            if epoch != self.schedule.epoch:
                self.schedule.step(bs, lr, benchmark)
                if self.model.step is not NotImplemented:
                    self.model.step()
            p_epoch.update(epoch)
            logging.info(
                f"{self.name}: epoch {epoch}/{self.schedule.epoch} "
                f"(bs={cur_bs}, cg={used_cg}) finished in {datetime.now() - epoch_start}"
            )
            Usage.checkpoint(self.name, f"epoch{epoch}", "finish")

            # Fail fast on non-finite weights before overwriting the last good checkpoint
            state_dict = self.model.nn.state_dict()
            if self.checkpoint:
                non_finite = _non_finite_state_dict_keys(state_dict)
                if non_finite:
                    raise RuntimeError(
                        f"{self.name}: non-finite (NaN/Inf) values detected at epoch {epoch} "
                        f"in state_dict keys: {non_finite[:10]}. "
                        "Refusing to overwrite the last good checkpoint."
                    )

            # Save intermediate training checkpoint at end of each epoch
            if ckpt_path is not None:
                try:
                    ckpt_data = {
                        "epoch": epoch,
                        "model_state_dict": state_dict,
                        "opt_state_dict": opt.state_dict(),
                        "lr_state_dict": lr.state_dict(),
                        "benchmarks": benchmarks,
                    }
                    if scaler.is_enabled():
                        ckpt_data["scaler_state_dict"] = scaler.state_dict()
                    if average is not None:
                        ckpt_data["average_state"] = average.state_dict()
                    if hasattr(self.schedule, "state_dict"):
                        ckpt_data["schedule_state"] = self.schedule.state_dict()
                    with fsspec.open(ckpt_path, "wb") as f:
                        torch.save(ckpt_data, MemoryViewIO(f))
                except Exception as e:
                    logging.warning(f"Failed to save intermediate checkpoint: {e}")

            if self.schedule.should_stop(benchmark):
                break

        if average is not None and not average.swapped:
            logging.warning(
                f"{self.name}: stage ended at epoch {epoch} before the averaging window ({average}) "
                "closed; the model keeps its last weights"
            )
        logging.info(
            f"{self.name}: run {epoch} epochs in {datetime.now() - start}"
        )
        if benchmarks is not None:
            history["training"] = benchmarks
        return history


@dataclass(kw_only=True)
class OutputStage(Stage):
    path: PathLike
    relative: bool = True

    def run(self, _):
        return {
            "stage": self.stage,
            "name": self.name,
            "path": str(self.path),
            "relative": self.relative,
        }

    @property
    def absolute_path(self) -> PathLike:
        if self.relative:
            return cfg_IO.output / str(self.path)
        return self.path


class Model(ABC):
    def parameters(self):
        return self.nn.parameters()

    def to(self, device: tt.Device):
        self.nn.to(device)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.nn.parameters())

    @property
    def hyperparameters(self) -> dict[str]:
        return {}

    @property
    @abstractmethod
    def nn(self) -> nn.Module: ...

    @interface
    def train(self, batch: BatchType) -> Tensor: ...

    @interface(optional=True)
    def validate(self, batches: Iterable[BatchType]) -> dict: ...

    @interface
    def evaluate(self, batch: BatchType) -> BatchType: ...

    @interface(optional=True)
    def step(self, epoch: int = None): ...


class MultiStageTraining(WithUUID, ABC):
    def __init__(self, **kwargs):
        super().__init__()
        self.metadata = kwargs
        self.name = filename(kwargs)
        self.device: torch.device = None
        self.dataset: Dataset = None

    def cleanup(self):
        clear_cache(self.device)

    @property
    def min_memory(self):
        return 0

    @abstractmethod
    def stages(self) -> Iterable[Stage]: ...

    def find_existing_model(self):
        """Check if this model offset was already completely trained and saved."""
        if os.environ.get("CLASSIFIER_FORCE_RETRAIN"):
            return None
        if cfg_IO.output.is_null:
            return None
        try:
            if hasattr(cfg_IO.output, "ls"):
                files = cfg_IO.output.ls()
                for f in files:
                    fname = getattr(f, "name", str(f)).rsplit("/", 1)[-1]
                    if fname.startswith(f"{self.name}__") and fname.endswith(".pkl"):
                        try:
                            with fsspec.open(f, "rb") as fp:
                                meta = torch.load(fp, map_location="cpu", weights_only=False)
                                if "model" in meta and "uuid" in meta:
                                    return f
                        except Exception:
                            continue
        except Exception as e:
            logging.debug(f"Could not check existing model for {self.name}: {e}")
        return None

    def cleanup_checkpoints(self):
        """Remove intermediate stage checkpoints once the final model is safely saved."""
        dirs_to_clean = []
        if "CLASSIFIER_CHECKPOINT_DIR" in os.environ and os.environ["CLASSIFIER_CHECKPOINT_DIR"]:
            dirs_to_clean.append(Path(os.environ["CLASSIFIER_CHECKPOINT_DIR"]))
        if not cfg_IO.output.is_null:
            dirs_to_clean.append(cfg_IO.output)

        for d in dirs_to_clean:
            for stage_name in ("Initialization", "Training", "Finetuning", "Baseline"):
                cp = d / f"checkpoint_{self.name}_{stage_name}.pt"
                _path_rm(cp)

    def _set_deterministic_seed(self):
        seed = self.metadata.get("seed_weights", self.metadata.get("seed_train", None))
        if seed is not None:
            import random
            import numpy as np
            import torch

            random.seed(seed)
            np.random.seed(seed % (2**32 - 1))
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            logging.info(f"Initialized deterministic weights seed {seed} for {self.name}")

    def train(self, device: Device, dataset: Dataset):
        existing_model = self.find_existing_model()
        if existing_model is not None:
            logging.info(
                f"Model {self.name} already completed and saved at {existing_model}. Skipping training."
            )
            self.cleanup_checkpoints()
            return {
                "uuid": str(self.uuid),
                "name": self.name,
                "metadata": self.metadata,
                "history": [
                    {
                        "stage": "Output",
                        "name": "Final",
                        "path": str(existing_model),
                        "relative": False,
                    }
                ],
            }

        self._set_deterministic_seed()
        self.device = device.get(self.min_memory)
        self.dataset = dataset
        result = {
            "uuid": str(self.uuid),
            "name": self.name,
            "metadata": self.metadata,
            "history": [],
        }
        logging.info(
            f"Start training classifier {self.name}",
            pretty_repr(self.metadata),
        )
        history: list[dict] = result["history"]
        for stage in self.stages():
            Usage.checkpoint("stage", stage.name, "start")
            history.append(stage.run(self))
            Usage.checkpoint("stage", stage.name, "finish")
        self.cleanup_checkpoints()
        return result
