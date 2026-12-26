"""Training and evaluation of the HCR classifier.

The network is ``src.classifier.nn.blocks.HCR`` by default. With ``HCRArch.network`` set to a CoReNet
event description, the network is a ``CoReNet`` from the ``corenet`` package
(https://github.com/cms-cmu/CoReNet) and everything else (stages, schedules, ghost batches, benchmarks,
checkpoint layout, output columns) is unchanged. ``corenet`` is imported only in that case.
"""

from __future__ import annotations

import copy
import json
import logging
import shutil
import tempfile
import types
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable

import fsspec
import torch
import torch.nn.functional as F
import torch.types as tt
from src.classifier.config.scheduler import SkimStep
from src.classifier.config.setting.HCR import Input, InputBranch, MassRegion, Output
from src.classifier.config.setting.ml import DataLoader as DataLoaderCfg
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
    # CoReNet instead of HCR: used only when ``network`` is set (see ``_CoReNetNetwork``)
    network: dict = None  # CoReNet event description (objects, hypotheses, outputs, ...)
    inputs: dict = None  # role -> batch key; default {"b": Input.CanJet, "other": Input.NotCanJet}
    architecture: dict = None  # overrides of the event description, keys of _CORENET_ARCH_KEYS
    resolved: dict = None  # the completed event description, filled by the training
    layer_norm: bool = False  # CoReNet LAYERNORM-FAST: SB-only frozen input GBN, dim=1 ChannelLayerNorm hidden layers, frozen identity F<=2

    @classmethod
    def load(cls, saved: dict[str]):
        obj = cls()
        for k, v in saved.items():
            if k in cls.__annotations__:
                setattr(obj, k, v)
        return obj

    def save(self):
        corenet = self.network is not None
        return {
            k: getattr(self, k)
            for k in self.__annotations__
            if k not in self.__skip_save and (k in _CORENET_ARCH_FIELDS) == corenet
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


_CORENET_ARCH_FIELDS = frozenset(("network", "inputs", "architecture", "resolved", "layer_norm"))
_CORENET_ARCH_KEYS = ("n_features", "attention", "use_attention_gate", "use_kv_proj")


def _sync_role_features(
    objects: dict,
    inputs: dict[str, str],
    batch_key: str,
    features: Iterable[str] | None,
    *,
    prefix: str = "",
    drop_trailing_flag: bool = False,
):
    """Propagate extra per-jet features from InputBranch into the CoReNet collection spec."""
    if not features:
        return
    feat_list = [
        f.removeprefix(prefix) if prefix and isinstance(f, str) else f
        for f in features
    ]
    if drop_trailing_flag and len(feat_list) > 4:
        feat_list = feat_list[:-1]
    if len(feat_list) <= 4:
        return
    for role, key in inputs.items():
        if key != batch_key:
            continue
        role_decl = objects.get(role)
        if not isinstance(role_decl, str):
            continue
        coll_name = role_decl.split()[0]
        coll = objects.get(coll_name)
        if isinstance(coll, dict) and len(feat_list) > len(coll.get("features") or ()):
            coll["features"] = list(feat_list)


def resolve_corenet_spec(
    arch: HCRArch,
    labels: Iterable[str],
    event: Iterable[str],
    *,
    canjet_features: Iterable[str] | None = None,
    notcanjet_features: Iterable[str] | None = None,
):
    """The CoReNet event description of ``arch`` completed by barista. Returns
    ``(corenet NetworkSpec, completed mapping)``.

    ``event:`` and ``labels:`` must not be set in ``arch.network``: they are filled with ``event``
    (InputBranch.feature_ancillary, in order) and ``labels`` (MultiClass.trainable_labels). ``outputs``
    is rewritten to the single entry ``{labels[0]: <hypothesis of the first output>}``.
    ``arch.architecture`` overrides: ``n_features`` -> ``training.features``, ``use_attention_gate`` ->
    ``training.attention_gate``, ``use_kv_proj`` -> ``training.kv_projection``, ``attention: false``
    removes every ``context`` of the hypotheses. The first role of the event description must be the
    first key of ``arch.inputs``: its leading slot fixes the eta reflection, as the leading candidate
    jet does in HCR.
    """
    from corenet.models.config import parse_config

    if not isinstance(arch.network, dict):
        raise ValueError(f"CoReNet: the event description must be a mapping, got {arch.network!r}")
    spec = copy.deepcopy(arch.network)
    labels, event = list(labels), list(event)
    for key in ("event", "labels"):
        if key in spec:
            raise ValueError(
                f"CoReNet: the event description sets '{key}:'; it is filled by barista "
                "(event = InputBranch.feature_ancillary, labels = MultiClass.trainable_labels)"
            )
    if not labels:
        raise ValueError("CoReNet: no trainable labels")
    if arch.inputs is None:
        arch.inputs = {"b": Input.CanJet, "other": Input.NotCanJet}
    inputs = dict(arch.inputs)
    if not inputs:
        raise ValueError("CoReNet: 'inputs' (role -> batch key) is empty")
    objects = spec.get("objects") or {}
    _sync_role_features(
        objects, inputs, Input.CanJet, canjet_features, prefix="CanJet_"
    )
    _sync_role_features(
        objects,
        inputs,
        Input.NotCanJet,
        notcanjet_features,
        prefix="NotCanJet_",
        drop_trailing_flag=True,
    )
    roles = [name for name, body in objects.items() if isinstance(body, str)]
    first_input = next(iter(inputs))
    if not roles or roles[0] != first_input:
        raise ValueError(
            f"CoReNet: the first role of the event description ({roles[0] if roles else None!r}) must be "
            f"the first key of inputs ({first_input!r}): its leading slot fixes the eta reflection, as the "
            "leading candidate jet does in HCR"
        )
    outputs = spec.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError("CoReNet: the event description needs an 'outputs' mapping")
    spec["outputs"] = {labels[0]: next(iter(outputs.values()))}
    spec["event"] = event
    spec["labels"] = labels
    overrides = dict(arch.architecture or {})
    unknown = sorted(set(overrides) - set(_CORENET_ARCH_KEYS))
    if unknown:
        raise ValueError(
            f"CoReNet: unknown architecture keys {unknown} (allowed: {list(_CORENET_ARCH_KEYS)})"
        )
    training = dict(spec.get("training") or {})
    if "n_features" in overrides:
        training["features"] = overrides["n_features"]
    if "use_attention_gate" in overrides:
        training["attention_gate"] = overrides["use_attention_gate"]
    if "use_kv_proj" in overrides:
        training["kv_projection"] = overrides["use_kv_proj"]
    spec["training"] = training
    if overrides.get("attention", True) is False:
        for body in (spec.get("hypotheses") or {}).values():
            if isinstance(body, dict):
                body.pop("context", None)
    parsed = parse_config(spec)
    missing = [r for r in parsed.roles if r not in inputs]
    unknown = [r for r in inputs if r not in parsed.leaves()]
    if missing or unknown:
        raise ValueError(
            f"CoReNet: inputs {inputs} do not match the roles {list(parsed.roles)} "
            f"(missing: {missing}, not a role: {unknown})"
        )
    return parsed, spec


def _corenet_channel_layer_norm_forward(self, x: Tensor, mask=None) -> Tensor:
    # Direct dim=1 normalization: zero transposes, zero GPU->CPU sync (CUDA-Graph safe).
    mean = x.mean(dim=1, keepdim=True)
    diff = x - mean
    var = diff.square().mean(dim=1, keepdim=True)
    x = diff * torch.rsqrt(var + self.eps)
    if self.conv:
        return self.conv(x)
    x = x * self.gamma.view(1, self.features, 1)
    if self.bias is not None:
        x = x + self.bias.view(1, self.features, 1)
    return x


def _corenet_frozen_set_ghost_batches(self, nGhostBatches: int):
    self.nGhostBatches.zero_()
    self._n_ghost = 0


def _apply_corenet_layer_norm(nn) -> tuple[int, int, int]:
    """Convert CoReNet GhostBatchNorm1d layers to LAYERNORM-FAST mode.

    1. Input embedders (``nn._input_embedders()``): permanently lock ``_n_ghost = 0``
       so frozen SB-only ``(m, s)`` stats are never overwritten by mini-batches.
    2. Hidden GBN layers (``features > 2``): replace forward with direct ``dim=1``
       per-event, per-slot ChannelLayerNorm (zero transposes, CUDA-Graph safe).
    3. Low-dimensional GBN layers (``features <= 2``, e.g. 2-head attention ``score_GBN``):
       keep as frozen identity (``m=0, s=1, _n_ghost=0``).
    """
    from corenet.models.blocks import GhostBatchNorm1d

    input_ids = {id(m) for m in nn._input_embedders()}
    n_input, n_ln, n_skip = 0, 0, 0
    for m in nn.modules():
        if not isinstance(m, GhostBatchNorm1d):
            continue
        m.setGhostBatches = types.MethodType(_corenet_frozen_set_ghost_batches, m)
        m._n_ghost = 0
        m.nGhostBatches.zero_()
        if id(m) in input_ids:
            n_input += 1
        elif m.features <= 2:
            n_skip += 1
        else:
            m.forward = types.MethodType(_corenet_channel_layer_norm_forward, m)
            n_ln += 1
    logging.info(
        f"CoReNet LAYERNORM-FAST: {n_input} input-frozen, "
        f"{n_ln} direct-dim1 ChannelLayerNorm, {n_skip} F<=2 identity"
    )
    return n_input, n_ln, n_skip


class _CoReNetNetwork:
    """A ``CoReNet`` network and how barista batches go in and its outputs come out.

    Batch layout: for each (role, key) of ``inputs`` the tensor ``batch[key]`` is viewed as
    ``(n, channels, slots)`` with ``slots = spec.roles[role].n`` (the layout HCR uses: CanJet ->
    (n, n_features, 4), NotCanJet -> (n, 5, 8)). With as many channels as the role's collection has
    features a presence channel of +1 is appended; with one more, the last one is the flag as given;
    any other count is an error. The event scalars are ``batch[Input.ancillary]``.
    """

    def __init__(self, device: tt.Device, inputs: dict[str, str], spec, *, layer_norm: bool = False):
        from corenet.models.network import CoReNet

        self.spec = spec
        self.roles = dict(inputs)
        self.layer_norm = bool(layer_norm)
        self.nn = CoReNet(spec, device=device)
        if self.layer_norm:
            _apply_corenet_layer_norm(self.nn)
        self._forward_nn = self.nn
        self.main = spec.outputs[0].hypothesis

    def compile(self, mode: str, backend: str = "inductor"):
        """Opt-in ``torch.compile`` wrapping only the forward callable (keeping ``self.nn`` clean for state_dict/ONNX)."""
        if not mode:
            self._forward_nn = self.nn
            return
        dev_type = next((p.device.type for p in self.nn.parameters()), "cpu")
        if backend == "inductor" and dev_type == "cpu" and shutil.which("g++") is None:
            logging.warning(
                "CoReNet: skipping torch.compile on CPU because 'g++' is not installed in this container"
            )
            self._forward_nn = self.nn
            return
        logging.info(f"CoReNet: enabling torch.compile(mode={mode!r}, backend={backend!r})")
        self._forward_nn = torch.compile(self.nn, mode=mode, backend=backend)

    def inputs(self, batch: BatchType, device: tt.Device, selection: Tensor = None):
        for k, v in batch.items():
            batch[k] = v.to(device, non_blocking=True)
        ancillary = batch[Input.ancillary]
        n = ancillary.shape[0]
        out: dict[str, Tensor] = {}
        for role, key in self.roles.items():
            n_slots = self.spec.roles[role].n
            n_feat = len(self.spec.collection_of(role).features)
            x = batch[key].view(n, -1, n_slots)
            if x.shape[1] == n_feat:
                x = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)
            elif x.shape[1] != n_feat + 1:
                raise ValueError(
                    f'CoReNet input "{role}" from batch key "{key}": shape {tuple(batch[key].shape)} viewed as '
                    f"{tuple(x.shape)}; expected {n_feat} or {n_feat + 1} channels of {n_slots} slots"
                )
            out[role] = x
        out["event"] = ancillary.view(n, -1)
        if selection is not None:
            selection = selection.to(device, non_blocking=True)
            out = {k: v[selection] for k, v in out.items()}
        return out

    def forward(self, inputs: dict[str, Tensor]):
        """(class logits, view logits of the main hypothesis or None when it has a single view)"""
        out = self._forward_nn(inputs)
        return out["logits"], out["views"].get(self.main)

    def view_names(self) -> list[str] | None:
        """Column names of the view probabilities in view-logit order, or None for a single view.
        One role over all views: ``q_`` + the 1-based slots of the view in order (HH -> 4b: q_1234,
        q_1324, q_1423, as HCR); otherwise ``q_<hypothesis>_<v>``."""
        if self.main not in self.nn.selector:
            return None
        T = self.nn.tables[self.main]
        raw = self.nn.view_names(self.main)
        if len(raw) <= 1:
            return None
        roles = {role for view in T.views for assignment in view for role, _ in assignment}
        single_role = len(roles) == 1 and all(
            slot < 9 for view in T.views for assignment in view for _, slot in assignment
        )
        names: list[str] = [None] * len(raw)
        for v, label in enumerate(raw):
            column = int(T.view_index[v])
            if single_role:
                names[column] = "q_" + "".join(
                    str(int(ch) + 1) for ch in label if ch.isdigit()
                )
            else:
                names[column] = f"q_{self.main}_{v}"
        return names

    def freeze_for_finetuning(self) -> dict[str, bool]:
        """Freeze everything except the output layers; returns the previous state for ``unfreeze``."""
        head_ids = {id(p) for p in self.nn.head_parameters()}
        previous = {name: p.requires_grad for name, p in self.nn.named_parameters()}
        for p in self.nn.parameters():
            if id(p) not in head_ids:
                p.requires_grad = False
        return previous

    def unfreeze(self, previous: dict[str, bool]):
        for name, p in self.nn.named_parameters():
            p.requires_grad = previous[name]


def _corenet_example_inputs(corenet: _CoReNetNetwork, n: int, seed: int = 0) -> tuple[Tensor, ...]:
    """Build deterministic, physically valid CPU example tensors in ``ExportWrapper.input_names`` order."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tensors: list[Tensor] = []
    for role in corenet.nn.leaf_order:
        n_slots = corenet.spec.roles[role].n
        feats = list(corenet.spec.collection_of(role).features)
        x = torch.randn((n, len(feats), n_slots), generator=gen, dtype=torch.float32) * 0.5
        for i, feat in enumerate(feats):
            if feat in ("pt", "mass", "m", "e", "energy"):
                x[:, i, :] = x[:, i, :].abs() * 20.0 + 10.0
        # Presence channel: +1 for leading role, mixed +1 / -1 for optional/context roles
        presence = torch.ones((n, 1, n_slots), dtype=torch.float32)
        if role != corenet.nn.leaf_order[0] and n_slots > 1:
            presence[:, :, n_slots // 2 :] = -1.0
        tensors.append(torch.cat([x, presence], dim=1).contiguous())
    if corenet.nn.dA:
        a = torch.zeros((n, corenet.nn.dA), dtype=torch.float32)
        for j, feat in enumerate(corenet.spec.event):
            if feat.startswith("year_"):
                a[:, j] = (torch.arange(n) % 2 == (j % 2)).float()
            elif feat == "year":
                a[:, j] = 18.0
            elif "nSelJets" in feat or "nJet" in feat:
                floor = float(corenet.spec.min_jets_for(feat))
                a[:, j] = floor + torch.randint(0, 5, (n,), generator=gen).float()
            else:
                a[:, j] = torch.randn((n,), generator=gen, dtype=torch.float32) * 0.5 + 1.0
        tensors.append(a.contiguous())
    return tuple(tensors)


def export_corenet_onnx(
    corenet: _CoReNetNetwork,
    input_meta: dict,
    onnx_path: PathLike,
    json_path: PathLike | None = None,
    *,
    opset: int = 17,
    atol: float = 1e-4,
    require_onnx: bool = False,
) -> dict | None:
    """Export a trained ``_CoReNetNetwork`` to ONNX + JSON metadata (reusing ``corenet.export``).

    Returns the written metadata dict, or ``None`` when ``onnx`` is not installed and
    ``require_onnx=False``. Supports both local and remote (``root://``) output paths via ``fsspec``.
    """
    try:
        import onnx
    except ImportError:
        if require_onnx:
            raise
        logging.warning(
            "CoReNet ONNX export skipped: 'onnx' package is not installed in this environment."
        )
        return None

    from corenet.export import ExportWrapper, export_onnx

    model_cpu = copy.deepcopy(corenet.nn).to("cpu").eval()
    wrapper = ExportWrapper(model_cpu).eval()
    batch1 = _corenet_example_inputs(corenet, n=16, seed=0)
    batch2 = _corenet_example_inputs(corenet, n=7, seed=1)

    with torch.no_grad():
        ref1 = wrapper(*batch1)
        ref2 = wrapper(*batch2)

    max_abs_diff: float | None = None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_onnx = Path(tmpdir) / "model.onnx"
        export_onnx(wrapper, batch1, tmp_onnx, opset=opset)
        onnx.checker.check_model(onnx.load(str(tmp_onnx)))

        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError:
            logging.info(
                "CoReNet ONNX exported (opset %d); skipping onnxruntime parity check "
                "(onnxruntime not installed in this environment).",
                opset,
            )
        else:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            sess = ort.InferenceSession(
                str(tmp_onnx), options, providers=["CPUExecutionProvider"]
            )
            feed_names = {i.name for i in sess.get_inputs()}
            diffs = []
            for ref, batch in ((ref1, batch1), (ref2, batch2)):
                feeds = {
                    k: v.numpy()
                    for k, v in zip(wrapper.input_names, batch)
                    if k in feed_names
                }
                got = sess.run(wrapper.output_names, feeds)
                diffs.append(
                    max(
                        float((torch.as_tensor(np.asarray(g)) - r).abs().max())
                        for r, g in zip(ref, got)
                    )
                )
            max_abs_diff = max(diffs)
            if max_abs_diff > atol:
                raise RuntimeError(
                    f"CoReNet ONNX export parity check failed: max |diff| = {max_abs_diff:.3e} > atol={atol}"
                )
            logging.info(
                "CoReNet ONNX exported (opset %d): max |diff| to PyTorch = %.3e",
                opset,
                max_abs_diff,
            )

        onnx_bytes = tmp_onnx.read_bytes()

    with fsspec.open(onnx_path, "wb") as f:
        f.write(onnx_bytes)

    onnx_str = str(onnx_path)
    if json_path is None:
        json_path = (
            onnx_str.removesuffix(".onnx") + ".json"
            if onnx_str.endswith(".onnx")
            else f"{onnx_str}.json"
        )
    meta = {
        "format": "corenet_onnx",
        "onnx_file": onnx_str.rsplit("/", 1)[-1],
        "onnx_opset": opset,
        "classes": list(corenet.spec.classes),
        "views": corenet.view_names(),
        "roles": dict(corenet.roles),
        "inputs": {
            k: [None, *t.shape[1:]] for k, t in zip(wrapper.input_names, batch1)
        },
        "outputs": list(wrapper.output_names),
        "input": dict(input_meta),
        "max_abs_diff": max_abs_diff,
    }
    with fsspec.open(json_path, "wt") as f:
        json.dump(meta, f, indent=2)
    logging.info(f"Saved CoReNet ONNX model to {onnx_path} and metadata to {json_path}")
    return meta


def export_corenet_checkpoint(
    pkl_path: PathLike,
    onnx_path: PathLike | None = None,
    json_path: PathLike | None = None,
    *,
    opset: int = 17,
    atol: float = 1e-4,
) -> dict:
    """Export an already-saved barista CoReNet ``.pkl`` checkpoint to ``.onnx`` + ``.json``."""
    from corenet.models.config import parse_config

    with fsspec.open(pkl_path, "rb") as f:
        saved = torch.load(f, map_location="cpu", weights_only=False)
    arch = HCRArch.load(saved["arch"])
    if arch.network is None:
        raise ValueError(f"Checkpoint {pkl_path} is a legacy HCR model, not a CoReNet model")
    spec = parse_config(copy.deepcopy(arch.resolved))
    corenet = _CoReNetNetwork(torch.device("cpu"), arch.inputs, spec, layer_norm=arch.layer_norm)
    corenet.nn.load_state_dict(saved["model"])
    if onnx_path is None:
        pkl_str = str(pkl_path)
        onnx_path = (
            pkl_str.removesuffix(".pkl") + ".onnx"
            if pkl_str.endswith(".pkl")
            else f"{pkl_str}.onnx"
        )
    return export_corenet_onnx(
        corenet=corenet,
        input_meta=saved["input"],
        onnx_path=onnx_path,
        json_path=json_path,
        opset=opset,
        atol=atol,
        require_onnx=True,
    )


class _HCRSkim(Skimmer):
    def __init__(
        self,
        nn: HCR,
        device: tt.Device,
        splitter: Splitter,
        corenet: _CoReNetNetwork = None,
        sb_only: bool = False,
    ):
        self._nn = nn
        self._device = device
        self._splitter = splitter
        self._corenet = corenet
        self._sb_only = bool(sb_only)

    @torch.no_grad()
    def train(self, batch: BatchType):
        selections = self._splitter.step(batch)
        sel = selections[SplitterKeys.training]
        if self._sb_only and Input.region in batch:
            sel = sel & ((batch[Input.region] & MassRegion.SB) != 0)
        if self._nn is not None and sel.sum() > 0:
            if self._corenet is None:
                self._nn.updateMeanStd(*_HCRInput(batch, self._device, sel))
            else:
                self._nn.updateMeanStd(self._corenet.inputs(batch, self._device, sel))
        return super().train(batch)


class HCRModel(Model):
    def __init__(
        self,
        device: tt.Device,
        arch: HCRArch,
        benchmarks: HCRBenchmarks,
        corenet_spec=None,
    ):
        self._loss = arch.loss
        self._device = device
        self._gbn = None
        self._arch = arch
        self._corenet: _CoReNetNetwork = None
        if arch.network is None:
            if arch.layer_norm:
                raise ValueError("layer_norm is only supported for CoReNet networks (--network)")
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
        else:
            self._corenet = _CoReNetNetwork(
                device, arch.inputs, corenet_spec, layer_norm=arch.layer_norm
            )
            self._nn = self._corenet.nn
        self._benchmarks = benchmarks

    def _set_ghost_batches(self, n: int):
        if self._corenet is None:
            self._nn.setGhostBatches(n, False)
        else:
            self._nn.setGhostBatches(n)

    def _inputs(self, batch: BatchType):
        if self._corenet is None:
            return _HCRInput(batch, self._device)
        return self._corenet.inputs(batch, self._device)

    def _forward(self, inputs):
        """(class logits, quadjet/view logits); the second is None for a CoReNet with a single view"""
        if self._corenet is None:
            return self._nn(*inputs)
        return self._corenet.forward(inputs)

    @property
    def ghost_batch(self):
        return self._gbn

    @ghost_batch.setter
    def ghost_batch(self, gbn: GBNSchedule):
        self._gbn = gbn
        if gbn is None:
            self._set_ghost_batches(0)
        else:
            self._gbn.reset()
            self._set_ghost_batches(self._gbn.n_batches)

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
            c, q = self._forward(self._inputs(batch))
            if q is not None:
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
            inputs = self._inputs(batch)
            if fit_qualities:
                # HCR.dataPrep rewrites the jet tensors in place (log(1+pt), eta sign); the
                # fit-quality benchmark reads the original kinematics from the batch
                if self._corenet is None:
                    inputs = [i.clone() for i in inputs]
                else:
                    inputs = {k: v.clone() for k, v in inputs.items()}
            with _amp_autocast(self._device):
                c, q = self._forward(inputs)
            c = c.float()
            if q is not None:
                batch[Output.quadjet_raw] = q.float()
            batch |= {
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
            self._set_ghost_batches(self.ghost_batch.get_bs())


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
        corenet_spec = None
        if self._arch.network is not None:
            corenet_spec, self._arch.resolved = resolve_corenet_spec(
                self._arch,
                MultiClass.trainable_labels,
                InputBranch.feature_ancillary,
                canjet_features=InputBranch.feature_CanJet,
                notcanjet_features=InputBranch.feature_NotCanJet,
            )
        self._HCR = HCRModel(
            device=self.device,
            arch=self._arch,
            benchmarks=self._benchmarks,
            corenet_spec=corenet_spec,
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
        corenet = self._HCR._corenet
        skim = _HCRSkim(
            self._HCR._nn,
            self.device,
            self._splitter,
            corenet=corenet,
            sb_only=self._arch.layer_norm,
        )
        yield TrainingStage(
            name="Initialization",
            model=skim,
            schedule=SkimStep(),
            training=self.dataset,
            # the skim accumulates the input mean/std (not in any state dict): never resume it
            checkpoint=False,
        )
        self._HCR.nn.initMeanStd()
        if corenet is not None and Training.compile:
            corenet.compile(Training.compile)
        validation_sets = self._splitter.get()
        if DataLoaderCfg.gpu_resident and getattr(self.device, "type", str(self.device)) == "cuda":
            from src.classifier.nn.dataset.sliceable import NamedTensorDataset

            staged: dict[int, NamedTensorDataset] = {}
            total_bytes = 0
            try:
                new_sets = {}
                for split_name, ds in validation_sets.items():
                    if isinstance(ds, NamedTensorDataset):
                        key = id(ds)
                        if key not in staged:
                            gpu_ds = ds.to(self.device)
                            staged[key] = gpu_ds
                            total_bytes += sum(
                                t.numel() * t.element_size() for t in gpu_ds.datasets.values()
                            )
                        new_sets[split_name] = staged[key]
                    else:
                        new_sets[split_name] = ds
                if staged:
                    validation_sets = new_sets
                    logging.info(
                        f"{self.name}: staged {len(staged)} NamedTensorDataset(s) on "
                        f"{self.device} ({total_bytes / (1024**2):.1f} MiB VRAM)"
                    )
            except torch.cuda.OutOfMemoryError:
                logging.warning(
                    f"{self.name}: OOM staging dataset on {self.device}; falling back to CPU-resident tensors."
                )
                staged.clear()
                torch.cuda.empty_cache()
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
            if corenet is None:
                layers = self._HCR._nn.layers
                layers.setLayerRequiresGrad(
                    requires_grad=False, index=self._HCR._nn.embedding_layers()
                )
            else:
                requires_grad = corenet.freeze_for_finetuning()
            yield TrainingStage(
                name="Finetuning",
                model=self._HCR,
                schedule=self._finetuning,
                training=training_set,
                validation=validation_sets,
            )
            self._HCR.ghost_batch = self._ghost_batch
            if corenet is None:
                layers.setLayerRequiresGrad(requires_grad=True)
            else:
                corenet.unfreeze(requires_grad)
        output_stage = OutputStage(name="Final", path=f"{self.name}__{self.uuid}.pkl")
        output_path = output_stage.absolute_path
        if not output_path.is_null:
            input_meta = {
                k: getattr(InputBranch, k)
                for k in (
                    "feature_ancillary",
                    "feature_CanJet",
                    "feature_NotCanJet",
                    "n_NotCanJet",
                )
            }
            state_dict = self._HCR.nn.state_dict()
            non_finite = [
                k for k, v in state_dict.items()
                if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()
            ]
            if non_finite:
                raise RuntimeError(
                    f"Refusing to save model {output_path}: non-finite (NaN/Inf) "
                    f"values in state_dict keys: {non_finite[:10]}"
                )
            logging.info(f"Saving model to {output_path}")
            with fsspec.open(output_path, "wb") as f:
                torch.save(
                    {
                        "model": state_dict,
                        "metadata": self.metadata,
                        "uuid": self.uuid,
                        "label": MultiClass.trainable_labels,
                        "arch": self._arch.save(),
                        "input": input_meta,
                    },
                    MemoryViewIO(f),
                )
            yield output_stage
            if corenet is not None and Training.export_onnx:
                onnx_stage = OutputStage(
                    name="Final_onnx", path=f"{self.name}__{self.uuid}.onnx"
                )
                onnx_abs = onnx_stage.absolute_path
                json_abs = str(onnx_abs).removesuffix(".onnx") + ".json"
                exported = export_corenet_onnx(
                    corenet=corenet,
                    input_meta=input_meta,
                    onnx_path=onnx_abs,
                    json_path=json_abs,
                    opset=Training.onnx_opset,
                    atol=Training.onnx_atol,
                    require_onnx=False,
                )
                if exported is not None:
                    yield onnx_stage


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
        self._corenet: _CoReNetNetwork = None
        if self._arch.network is None:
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
        else:
            from corenet.models.config import parse_config

            # the checkpoint carries the completed event description: no file is read here
            spec = parse_config(copy.deepcopy(self._arch.resolved))
            if list(spec.classes) != list(self._classes):
                raise ValueError(
                    f"CoReNet checkpoint: spec classes {spec.classes} differ from labels {self._classes}"
                )
            self._corenet = _CoReNetNetwork(
                device, self._arch.inputs, spec, layer_norm=self._arch.layer_norm
            )
            self._nn = self._corenet.nn
        self._nn.load_state_dict(saved["model"])
        if self._corenet is not None and Training.compile:
            self._corenet.compile(Training.compile)
        self._views = None if self._corenet is None else self._corenet.view_names()

    @property
    def nn(self):
        return self._nn

    def evaluate(self, batch: BatchType) -> BatchType:
        selection = self._splitter.split(batch)[SplitterKeys.validation]
        selector = Selector(selection)
        if self._corenet is not None:
            return selector.pad(self._evaluate_corenet(batch, selection))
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

    def _evaluate_corenet(self, batch: BatchType, selection: Tensor) -> BatchType:
        with _amp_autocast(self._device):
            c, q = self._corenet.forward(
                self._corenet.inputs(batch, self._device, selection)
            )
        c_prob = F.softmax(c.float(), dim=1).cpu()
        output = {}
        if self._views is not None:
            q_prob = F.softmax(q.float(), dim=1).cpu()
            for i, name in enumerate(self._views):
                output[name] = q_prob[:, i]
        for i, label in enumerate(self._classes):
            output[f"p_{label}"] = c_prob[:, i]
        return map_batch(self._mapping, output)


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


def kfold_std(values: Tensor) -> Tensor:
    """Per-event spread of k network outputs: sample std (ddof=1) over dim 0 of ``values`` [k, n].

    NaN outputs of a network are ignored; the result is NaN where fewer than two values are finite.
    """
    values = values.to(torch.float64)
    finite = torch.isfinite(values)
    n = finite.sum(dim=0)
    zeros = torch.zeros_like(values)
    mean = torch.where(finite, values, zeros).sum(dim=0) / n.clamp(min=1)
    sq = torch.where(finite, (values - mean) ** 2, zeros).sum(dim=0)
    std = torch.sqrt(sq / (n - 1).clamp(min=1))
    std[n < 2] = float("nan")
    return std.to(torch.float32)


class HCRMultiModelEval(Model):
    """Single-pass evaluator that runs all k-fold models on one EOS read per batch.

    Each event gets the outputs of the model(s) whose validation fold contains it (averaged if
    several). With ``std_outputs`` ({output: name}), every model is also evaluated on every event and
    ``name`` holds the per-event spread (``kfold_std``) of ``output`` over the k models.
    """

    def __init__(
        self,
        device: tt.Device,
        models: list[HCRModelEval],
        std_outputs: dict[str, str] = None,
    ):
        self._device = device
        self._models = models
        self._nn = torch.nn.ModuleList([m.nn for m in models])
        self._std_outputs = dict(std_outputs or {})

    @property
    def nn(self):
        return self._nn

    def _forward(
        self,
        model_eval: HCRModelEval,
        batch: BatchType,
        selection: Tensor,
        gpu_inputs: list[Tensor] | None,
    ) -> BatchType:
        if model_eval._corenet is not None:
            return model_eval._evaluate_corenet(batch, selection)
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
        return map_batch(model_eval._mapping, output)

    def evaluate(self, batch: BatchType) -> BatchType:
        n = len(next(iter(batch.values())))
        # Move HCR inputs to device once per batch, shared read-only across HCR folds
        gpu_inputs = (
            [
                batch[k].to(self._device, non_blocking=True)
                for k in (Input.CanJet, Input.NotCanJet, Input.ancillary)
            ]
            if any(m._corenet is None for m in self._models)
            else None
        )
        accum: dict[str, torch.Tensor] = {}
        counts = torch.zeros(n, dtype=torch.int32)
        spread: dict[str, list[Tensor]] = {name: [] for name in self._std_outputs.values()}
        every_event = torch.ones(n, dtype=torch.bool)

        for model_eval in self._models:
            selection = model_eval._splitter.split(batch)[SplitterKeys.validation]
            if self._std_outputs:
                mapped_all = self._forward(model_eval, batch, every_event, gpu_inputs)
                for output, name in self._std_outputs.items():
                    spread[name].append(mapped_all[output].float())
                if not torch.any(selection):
                    continue
                sel_cpu = selection.cpu()
                mapped = {k: v[sel_cpu] for k, v in mapped_all.items()}
            else:
                if not torch.any(selection):
                    continue
                mapped = self._forward(model_eval, batch, selection, gpu_inputs)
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
        for name, values in spread.items():
            accum[name] = kfold_std(torch.stack(values))
        return accum


class HCRMultiEvaluation(Evaluation):
    """Evaluate a group of k-fold HCR models in a single pass over the dataset."""

    def __init__(
        self,
        models: list[tuple[PathLike, Splitter]],
        output_definition: Callable[[BatchType], BatchType],
        std_outputs: dict[str, str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._models = models
        self._mapping = output_definition
        self._std_outputs = std_outputs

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
        self._HCR = HCRMultiModelEval(
            device=self.device, models=eval_models, std_outputs=self._std_outputs
        )
        yield EvaluationStage(
            name="Evaluation",
            model=self._HCR,
            dataset=self.dataset,
            dumper_kwargs={"name": self.name},
        )
