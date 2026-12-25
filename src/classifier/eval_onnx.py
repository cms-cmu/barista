#!/usr/bin/env python3
"""Standalone zero-PyTorch ONNX Runtime CPU friend-tree evaluator for CoReNet models.

Designed to run inside ``barista:latest`` (which ships ``onnxruntime``, ``uproot``,
``awkward``, and ``numpy`` without PyTorch). Produces ROOT friend chunks and a
``result.json`` (``analysis.0.merged``) in the exact schema expected by downstream
``coffea4bees`` / ``barista`` workflows.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
import uuid as _uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import awkward as ak
import fsspec
import numpy as np
import numpy.typing as npt
import uproot
import yaml

from src.data_formats.root import Chunk, Friend
from src.math_tools.random import Squares
from src.storage.eos import EOS

log = logging.getLogger(__name__)

_YEAR_PATTERN = re.compile(r"\w*(?P<year>\d{2}).*")


def detect_cpu_threads(requested: int | None = None) -> int:
    """Return a safe CPU thread count respecting container/cgroup quotas."""
    if requested is not None and requested > 0:
        return int(requested)
    for env_key in ("OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        val = os.environ.get(env_key, "").strip()
        if val.isdigit() and int(val) > 0:
            return int(val)
    # Check cgroup v2 quota (/sys/fs/cgroup/cpu.max) or v1 quota
    try:
        cg2 = Path("/sys/fs/cgroup/cpu.max")
        if cg2.is_file():
            parts = cg2.read_text().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if period > 0 and quota > 0:
                    return max(1, (quota + period - 1) // period)
    except Exception:
        pass
    return min(os.cpu_count() or 4, 4)


def _sidecar_json(onnx_path: str) -> str:
    if onnx_path.endswith(".onnx"):
        return onnx_path.removesuffix(".onnx") + ".json"
    return f"{onnx_path}.json"


def _fsspec_exists(path: str) -> bool:
    try:
        fs, rpath = fsspec.core.url_to_fs(path)
        return fs.exists(rpath)
    except Exception:
        return False


def resolve_onnx_entries(result_json: str, name: str = "Final") -> list[dict[str, Any]]:
    """Resolve k-fold ``.onnx`` + ``.json`` sidecars from a barista classifier ``result.json``."""
    with fsspec.open(result_json, "rt") as f:
        data = json.load(f)
    results = data.get("models", [])
    if not results:
        raise ValueError(f"No models found in {result_json}")

    parent = EOS(result_json).parent
    resolved: list[dict[str, Any]] = []
    for result in results:
        metadata = result.get("metadata", {})
        if ("kfolds" not in metadata) or ("offset" not in metadata):
            continue
        m_path: str | None = None
        onnx_stage_path: str | None = None
        for stage in reversed(result.get("history", [])):
            if stage.get("stage") != "Output":
                continue
            sname = stage.get("name")
            spath = stage.get("path")
            if not spath:
                continue
            full = str(parent / spath) if stage.get("relative", False) else str(spath)
            if sname == name and m_path is None:
                m_path = full
            if sname == "Final_onnx" and onnx_stage_path is None:
                onnx_stage_path = full

        onnx_path: str | None = None
        if m_path and m_path.endswith(".onnx"):
            onnx_path = m_path
        elif onnx_stage_path and onnx_stage_path.endswith(".onnx"):
            onnx_path = onnx_stage_path
        elif m_path and m_path.endswith(".pkl"):
            cand = m_path.removesuffix(".pkl") + ".onnx"
            if _fsspec_exists(cand):
                onnx_path = cand

        if not onnx_path:
            raise FileNotFoundError(
                f"No ONNX model found for offset={metadata['offset']} in {result_json}"
            )
        jpath = _sidecar_json(onnx_path)
        if not (_fsspec_exists(onnx_path) and _fsspec_exists(jpath)):
            raise FileNotFoundError(f"Missing ONNX or sidecar JSON: {onnx_path} / {jpath}")

        item: dict[str, Any] = {
            "onnx": onnx_path,
            "json": jpath,
            "kfolds": int(metadata["kfolds"]),
            "offset": int(metadata["offset"]),
        }
        if metadata.get("seed") is not None:
            item["seed"] = metadata["seed"]
        resolved.append(item)

    if not resolved:
        raise ValueError(f"No k-fold ONNX entries resolved from {result_json}")
    return resolved


class _FoldMask:
    """Pure-NumPy validation fold mask matching ``src.classifier.ml.skimmer.{KFold, RandomKFold}``."""

    def __init__(self, kfolds: int, offset: int, seed: Any = None):
        self.kfolds = int(kfolds)
        self.offset = int(offset)
        self.seed = seed

    def __call__(self, event_ids: npt.NDArray[np.uint64]) -> npt.NDArray[np.bool_]:
        if self.kfolds <= 1:
            return np.ones(len(event_ids), dtype=bool)
        if self.seed is None:
            return (event_ids % self.kfolds) == self.offset
        rng = Squares(self.seed)
        hashed = rng.uint64(event_ids.reshape(-1, 1))
        return (hashed % self.kfolds) == self.offset


def compute_fvt_outputs(
    c_prob: npt.NDArray[np.float32],
    q_prob: npt.NDArray[np.float32] | None,
    classes: list[str],
    views: list[str] | None,
    model_type: str = "FvT",
) -> dict[str, npt.NDArray[np.float32]]:
    """Compute derived classifier friend-tree branches matching ``HCR.FvT.baseline.Eval``."""
    out: dict[str, npt.NDArray[np.float32]] = {}
    if q_prob is not None and views:
        for i, name in enumerate(views):
            out[name] = q_prob[:, i].astype(np.float32, copy=False)
    for i, label in enumerate(classes):
        out[f"p_{label}"] = c_prob[:, i].astype(np.float32, copy=False)

    if model_type == "FvT" and "p_d4" in out and "p_d3" in out:
        p_d4 = out["p_d4"]
        p_d3 = out["p_d3"]
        out["p_data"] = p_d4 + p_d3
        if "p_t4" in out:
            p_t4 = out["p_t4"]
            p_m4 = p_d4 - p_t4
            out["p_m4"] = p_m4
            out["p_4b"] = p_d4 + p_t4
            with np.errstate(divide="ignore", invalid="ignore"):
                out["FvT"] = (p_m4 / p_d3).astype(np.float32)
            if "p_t3" in out:
                p_t3 = out["p_t3"]
                out["p_m3"] = p_d3 - p_t3
                out["p_ttbar"] = p_t4 + p_t3
                out["p_3b"] = p_d3 + p_t3
            else:
                out["p_ttbar"] = p_t4
                out["p_3b"] = p_d3
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                out["FvT"] = (p_d4 / p_d3).astype(np.float32)
    return out


def kfold_std(values: npt.NDArray) -> npt.NDArray[np.float32]:
    """Per-event spread of k network outputs: sample std (ddof=1) over axis 0 of ``values`` [k, n].

    NumPy twin of ``src.classifier.ml.models.HCR.kfold_std``: NaN outputs of a network are ignored and
    the result is NaN where fewer than two values are finite.
    """
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    n = finite.sum(axis=0)
    mean = np.where(finite, values, 0.0).sum(axis=0) / np.maximum(n, 1)
    sq = np.where(finite, (values - mean) ** 2, 0.0).sum(axis=0)
    std = np.sqrt(sq / np.maximum(n - 1, 1))
    std[n < 2] = np.nan
    return std.astype(np.float32)


class CoReNetOnnxEvaluator:
    """K-fold CoReNet ONNX Runtime CPU evaluator for flat ROOT/friend-tree batches."""

    def __init__(self, entries: list[dict[str, Any]], threads: int | None = None):
        import onnxruntime as ort

        self.entries = entries
        self.threads = detect_cpu_threads(threads)
        self.metas: list[dict[str, Any]] = []
        self.folds: list[_FoldMask] = []
        self.sessions: list[ort.InferenceSession] = []

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        for entry in entries:
            with fsspec.open(entry["json"], "rt") as f:
                self.metas.append(json.load(f))
            self.folds.append(_FoldMask(entry["kfolds"], entry["offset"], entry.get("seed")))
            with fsspec.open(entry["onnx"], "rb") as f:
                onnx_bytes = f.read()
            self.sessions.append(
                ort.InferenceSession(onnx_bytes, options, providers=["CPUExecutionProvider"])
            )

        ref = self.metas[0]
        self.classes: list[str] = list(ref["classes"])
        self.views: list[str] | None = ref.get("views")
        self.roles: dict[str, str] = dict(ref.get("roles") or {"b": "CanJet", "other": "NotCanJet"})
        self.expected_shapes: dict[str, Any] = dict(ref.get("inputs") or {})
        self.input_meta: dict[str, Any] = dict(ref.get("input") or {})
        self.ancillary: list[str] = list(self.input_meta.get("feature_ancillary", []))
        self.feature_canjet: list[str] = [
            f.removeprefix("CanJet_")
            for f in self.input_meta.get("feature_CanJet", ["pt", "eta", "phi", "mass"])
        ]
        self.feature_notcanjet: list[str] = [
            f.removeprefix("NotCanJet_")
            for f in self.input_meta.get(
                "feature_NotCanJet", ["pt", "eta", "phi", "mass", "isSelJet"]
            )
        ]
        self.n_othjets: int = int(self.input_meta.get("n_NotCanJet", 8))

        self.reindexes: list[list[int] | None] = []
        for meta in self.metas:
            m_classes = list(meta["classes"])
            if m_classes == self.classes:
                self.reindexes.append(None)
            elif set(self.classes) <= set(m_classes):
                self.reindexes.append([m_classes.index(c) for c in self.classes])
            else:
                raise ValueError(
                    f"Classes mismatch across folds: expected {self.classes}, got {m_classes}"
                )

    def _build_feeds_from_hcr_arrays(
        self,
        arrays: dict[str, np.ndarray],
        year: str,
    ) -> dict[str, npt.NDArray[np.float32]]:
        """Build ONNX input dict from flat ``HCR_input`` friend-tree branches."""
        # Infer event count from first ancillary or jet branch
        n = len(next(iter(arrays.values())))
        feeds: dict[str, npt.NDArray[np.float32]] = {}

        for role, batch_key in self.roles.items():
            shape = self.expected_shapes.get(role)
            if batch_key == "CanJet":
                n_feat = len(self.feature_canjet)
                n_slots = int(shape[2]) if shape and len(shape) == 3 else 4
                n_ch = int(shape[1]) if shape and len(shape) == 3 else (n_feat + 1)
                arr = np.zeros((n, n_ch, n_slots), dtype=np.float32)
                for i, feat in enumerate(self.feature_canjet):
                    col = f"CanJet_{feat}"
                    vals = arrays[col] if col in arrays else arrays[feat]
                    if isinstance(vals, ak.Array):
                        padded = ak.fill_none(
                            ak.to_regular(ak.pad_none(vals, target=n_slots, clip=True)), 0.0
                        )
                        arr[:, i, :] = np.asarray(ak.to_numpy(padded), dtype=np.float32)
                    else:
                        v = np.asarray(vals, dtype=np.float32)
                        k = min(v.shape[1], n_slots)
                        arr[:, i, :k] = v[:, :k]
                if n_ch == n_feat + 1:
                    arr[:, n_feat, :] = 1.0
                feeds[role] = arr
            elif batch_key == "NotCanJet":
                n_feat = len(self.feature_notcanjet)
                n_slots = int(shape[2]) if shape and len(shape) == 3 else self.n_othjets
                arr = np.full((n, n_feat, n_slots), -1.0, dtype=np.float32)
                for i, feat in enumerate(self.feature_notcanjet):
                    col = f"NotCanJet_{feat}"
                    vals = arrays[col] if col in arrays else arrays[feat]
                    if isinstance(vals, ak.Array):
                        padded = ak.fill_none(
                            ak.to_regular(ak.pad_none(vals, target=n_slots, clip=True)), -1.0
                        )
                        arr[:, i, :] = np.asarray(ak.to_numpy(padded), dtype=np.float32)
                    else:
                        v = np.asarray(vals, dtype=np.float32)
                        k = min(v.shape[1], n_slots)
                        arr[:, i, :k] = v[:, :k]
                feeds[role] = arr
            else:
                raise ValueError(f"Unsupported role mapping {role!r} -> {batch_key!r}")

        if "event" in self.expected_shapes and self.ancillary:
            a = np.zeros((n, len(self.ancillary)), dtype=np.float32)
            for i, feat in enumerate(self.ancillary):
                if feat.startswith("year_"):
                    a[:, i] = 1.0 if year == feat[len("year_") :] else 0.0
                elif feat == "year":
                    m = _YEAR_PATTERN.fullmatch(year)
                    if not m:
                        raise ValueError(f"Invalid year: {year!r}")
                    a[:, i] = float(m.group("year"))
                else:
                    a[:, i] = np.asarray(arrays[feat], dtype=np.float32)
            feeds["event"] = a
        return feeds

    def evaluate_arrays(
        self,
        arrays: dict[str, Any],
        event_ids: npt.NDArray[np.uint64],
        year: str,
        model_type: str = "FvT",
        fvt_std: bool = True,
    ) -> dict[str, npt.NDArray[np.float32]]:
        """Outputs of the validation-fold model(s) of each event. For FvT with ``fvt_std`` and >= 2
        folds, every fold model is also run on every event and ``std`` is the per-event spread
        (``kfold_std``) of FvT over the folds, as ``HCR.FvT.baseline.Eval`` (``std_outputs``)."""
        n = len(event_ids)
        with_std = fvt_std and model_type == "FvT" and len(self.sessions) > 1
        n_classes = len(self.classes)
        n_views = len(self.views) if self.views else 0
        if n == 0:
            c_empty = np.zeros((0, n_classes), dtype=np.float32)
            q_empty = np.zeros((0, n_views), dtype=np.float32) if n_views else None
            out = compute_fvt_outputs(c_empty, q_empty, self.classes, self.views, model_type)
            if with_std:
                out["std"] = np.zeros(0, dtype=np.float32)
            return out

        feeds = self._build_feeds_from_hcr_arrays(arrays, year)
        c_accum = np.zeros((n, n_classes), dtype=np.float32)
        q_accum = np.zeros((n, n_views), dtype=np.float32) if n_views else None
        counts = np.zeros(n, dtype=np.int32)
        fvt_per_fold: list[npt.NDArray[np.float32]] = []
        every_event = np.ones(n, dtype=bool)

        for sess, meta, fold_mask_fn, reindex in zip(
            self.sessions, self.metas, self.folds, self.reindexes
        ):
            mask = fold_mask_fn(event_ids)
            rows = every_event if with_std else mask
            if not np.any(rows):
                continue
            feed_names = [i.name for i in sess.get_inputs()]
            ort_feeds = {
                k: np.ascontiguousarray(feeds[k][rows]) for k in feed_names if k in feeds
            }
            out_names = meta["outputs"]
            raw_outputs = sess.run(out_names, ort_feeds)
            out_map = dict(zip(out_names, raw_outputs))

            c_prob = np.asarray(out_map["class_probabilities"], dtype=np.float32)
            if reindex is not None:
                c_prob = c_prob[:, reindex]
            q_prob = None
            if q_accum is not None:
                view_key = next((k for k in out_names if k.startswith("views_")), None)
                if view_key is not None:
                    q_prob = np.asarray(out_map[view_key], dtype=np.float32)
            if with_std:
                fvt_per_fold.append(
                    compute_fvt_outputs(c_prob, None, self.classes, None, model_type)["FvT"]
                )
                c_prob = c_prob[mask]
                q_prob = None if q_prob is None else q_prob[mask]

            c_accum[mask] += c_prob
            if q_prob is not None:
                q_accum[mask] += q_prob

            counts[mask] += 1

        zero_mask = counts == 0
        denom = np.maximum(counts, 1).astype(np.float32)[:, np.newaxis]
        c_score = c_accum / denom
        if np.any(zero_mask):
            c_score[zero_mask] = np.nan
        q_score = None
        if q_accum is not None:
            q_score = q_accum / denom
            if np.any(zero_mask):
                q_score[zero_mask] = np.nan
        out = compute_fvt_outputs(c_score, q_score, self.classes, self.views, model_type)
        if with_std:
            out["std"] = kfold_std(np.stack(fvt_per_fold))
        return out


def _list_data_files(
    metadata_dir: str,
    years: list[str] | None = None,
    eras: dict[str, list[str]] | None = None,
    test_files: int | None = None,
) -> list[tuple[str, str]]:
    """Return ``[(year, root_path), ...]`` for collision data from dataset YAMLs."""
    meta_path = Path(metadata_dir)
    if meta_path.is_file():
        yaml_files = [meta_path]
    else:
        yaml_files = sorted(meta_path.glob("*.yml")) + sorted(meta_path.glob("*.yaml"))

    wanted_years = set(years) if years else None
    found: list[tuple[str, str]] = []
    for yf in yaml_files:
        with open(yf, "rt") as f:
            doc = yaml.safe_load(f) or {}
        data_block = doc.get("data")
        if not isinstance(data_block, dict):
            continue
        for yr, era_map in data_block.items():
            if wanted_years and str(yr) not in wanted_years:
                continue
            if not isinstance(era_map, dict):
                continue
            allowed_eras = set(eras.get(str(yr), [])) if eras else None
            for era, spec in era_map.items():
                if allowed_eras and str(era) not in allowed_eras:
                    continue
                if not isinstance(spec, dict):
                    continue
                picos = spec.get("picoAOD", {})
                files = picos.get("files", []) if isinstance(picos, dict) else []
                if isinstance(files, str):
                    files = [files]
                for fp in files:
                    found.append((str(yr), str(fp)))
    if test_files is not None:
        found = found[:test_files]
    return found


def _required_hcr_branches(evaluator: CoReNetOnnxEvaluator) -> list[str]:
    branches: set[str] = set()
    for role, batch_key in evaluator.roles.items():
        if batch_key == "CanJet":
            for feat in evaluator.feature_canjet:
                branches.add(f"CanJet_{feat}")
        elif batch_key == "NotCanJet":
            for feat in evaluator.feature_notcanjet:
                branches.add(f"NotCanJet_{feat}")
    for feat in evaluator.ancillary:
        if not feat.startswith("year_") and feat != "year":
            branches.add(feat)
    return sorted(branches)


def eval_corenet_onnx_friends(
    model_result: str,
    metadata: str,
    friends_spec: str,
    output: str,
    *,
    model_name: str = "Final",
    friend_name: str = "FvT",
    model_type: str = "FvT",
    batch_size: int = 65536,
    threads: int | None = None,
    test_files: int | None = None,
    years: list[str] | None = None,
    eras: dict[str, list[str]] | None = None,
    files_override: list[tuple[str, str]] | None = None,
    io_workers: int = 1,
    fvt_std: bool = True,
) -> dict[str, Any]:
    """Evaluate a CoReNet ONNX k-fold ensemble over collision data and write Friend trees."""
    t0 = time.perf_counter()
    entries = resolve_onnx_entries(model_result, name=model_name)
    evaluator = CoReNetOnnxEvaluator(entries, threads=threads)
    log.info(
        "Loaded %d CoReNet ONNX fold(s) (intra_op_num_threads=%d, classes=%s, views=%s)",
        len(entries),
        evaluator.threads,
        evaluator.classes,
        evaluator.views,
    )

    friend_json, _, friend_key = friends_spec.partition("@@")
    hcr_friend = Friend.from_json(friend_json)
    if friend_key:
        for k in friend_key.split("."):
            hcr_friend = hcr_friend[k] if isinstance(hcr_friend, dict) else getattr(hcr_friend, k)
    if isinstance(hcr_friend, dict):
        raise ValueError(f"Friend spec {friends_spec!r} resolved to dict keys {list(hcr_friend)}")

    if files_override is not None:
        data_files = files_override
    else:
        data_files = _list_data_files(metadata, years=years, eras=eras, test_files=test_files)
    if not data_files:
        raise RuntimeError(f"No data files matched in {metadata}")

    req_branches = _required_hcr_branches(evaluator)
    out_eos = EOS(output)
    chunks_base = out_eos / "chunks"
    is_local = not str(chunks_base).startswith("root://")
    if is_local:
        Path(str(chunks_base)).mkdir(parents=True, exist_ok=True)

    # Index HCR_input friend entries by source UUID
    friend_by_uuid: dict[str, list[dict[str, Any]]] = {}
    for src_info, fchunks in hcr_friend._data:
        friend_by_uuid[src_info["uuid"]] = fchunks

    merged_data = []
    branch_names: list[str] | None = None
    total_events = 0
    total_read_s = 0.0
    total_infer_s = 0.0
    total_write_s = 0.0

    def _process_file(item: tuple[str, str]):
        yr, src_path = item
        t_r = time.perf_counter()
        with uproot.open(src_path) as f:
            tree = f["Events"]
            src_uuid = str(f.file.uuid)
            num_entries = int(tree.num_entries)
            event_ids = np.asarray(tree["event"].array(library="np"), dtype=np.uint64)
        src_chunk = Chunk(source=src_path, name="Events", uuid=src_uuid, num_entries=num_entries)
        fchunks = friend_by_uuid.get(src_uuid)
        if not fchunks:
            raise KeyError(f"No HCR_input friend found for {src_path} (uuid={src_uuid})")

        out_entries = []
        file_branches = None
        read_s = time.perf_counter() - t_r
        infer_s = 0.0
        write_s = 0.0

        for fc in fchunks:
            start = int(fc["start"])
            stop = int(fc["stop"])
            fchunk_info = fc["chunk"]
            f_path = fchunk_info["path"]
            t_r = time.perf_counter()
            with uproot.open(f_path) as ff:
                ft = ff[fchunk_info.get("name", "Events")]
                arrays = {}
                for br in req_branches:
                    arr = ft[br].array(library="ak")
                    arrays[br] = arr
            read_s += time.perf_counter() - t_r

            sub_event_ids = event_ids[start:stop]
            n_sub = len(sub_event_ids)
            t_i = time.perf_counter()
            if n_sub <= batch_size:
                preds = evaluator.evaluate_arrays(
                    arrays, sub_event_ids, yr, model_type=model_type, fvt_std=fvt_std
                )
            else:
                parts: list[dict[str, np.ndarray]] = []
                for b0 in range(0, n_sub, batch_size):
                    b1 = min(b0 + batch_size, n_sub)
                    sub_arr = {k: v[b0:b1] for k, v in arrays.items()}
                    parts.append(
                        evaluator.evaluate_arrays(
                            sub_arr, sub_event_ids[b0:b1], yr, model_type=model_type, fvt_std=fvt_std
                        )
                    )
                preds = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            infer_s += time.perf_counter() - t_i

            if file_branches is None:
                file_branches = list(preds.keys())

            out_fname = f"onnx_{friend_name}_{src_uuid}_{start}_{stop}.root"
            out_path = str(chunks_base / out_fname)
            t_w = time.perf_counter()
            if out_path.startswith("root://"):
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=".root", delete=False) as tmp:
                    tmp_path = tmp.name
                try:
                    with uproot.recreate(tmp_path) as fout:
                        fout["Events"] = preds
                    with uproot.open(tmp_path) as fin:
                        out_uuid = str(fin.file.uuid)
                    fs_out, r_out = fsspec.core.url_to_fs(out_path)
                    fs_out.put(tmp_path, r_out)
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
            else:
                with uproot.recreate(out_path) as fout:
                    fout["Events"] = preds
                with uproot.open(out_path) as fin:
                    out_uuid = str(fin.file.uuid)
            write_s += time.perf_counter() - t_w

            out_entries.append(
                {
                    "start": start,
                    "stop": stop,
                    "chunk": {
                        "path": out_path,
                        "name": "Events",
                        "uuid": out_uuid,
                        "num_entries": n_sub,
                        "entry_start": None,
                        "entry_stop": None,
                    },
                }
            )

        return (
            {
                "path": src_chunk.path,
                "name": "Events",
                "uuid": src_uuid,
            },
            out_entries,
            file_branches,
            num_entries,
            read_s,
            infer_s,
            write_s,
        )

    if io_workers > 1 and len(data_files) > 1:
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            file_results = list(pool.map(_process_file, data_files))
    else:
        file_results = [_process_file(item) for item in data_files]

    for src_info, out_entries, fbr, n_ev, rs, ins, ws in file_results:
        merged_data.append([src_info, out_entries])
        if branch_names is None:
            branch_names = fbr
        total_events += n_ev
        total_read_s += rs
        total_infer_s += ins
        total_write_s += ws

    elapsed = time.perf_counter() - t0
    result_doc = {
        "predictions": [],
        "analysis": [
            {
                "merged": {
                    "name": friend_name,
                    "branches": branch_names or [],
                    "data": merged_data,
                }
            }
        ],
        "uuid": str(_uuid.uuid4()),
        "command": ["src.classifier.eval_onnx", "--model-result", model_result],
        "benchmark": {
            "events": total_events,
            "files": len(data_files),
            "threads": evaluator.threads,
            "wall_s": round(elapsed, 3),
            "read_s": round(total_read_s, 3),
            "infer_s": round(total_infer_s, 3),
            "write_s": round(total_write_s, 3),
            "events_per_s": round(total_events / elapsed, 1) if elapsed > 0 else 0.0,
        },
    }

    rj_path = str(out_eos / "result.json")
    with fsspec.open(rj_path, "wt") as f:
        json.dump(result_doc, f, indent=2)
    log.info(
        "Wrote %s (%d events, %d files in %.2fs = %.0f ev/s; read=%.2fs infer=%.2fs write=%.2fs)",
        rj_path,
        total_events,
        len(data_files),
        elapsed,
        result_doc["benchmark"]["events_per_s"],
        total_read_s,
        total_infer_s,
        total_write_s,
    )
    return result_doc


def _parse_template_str(template_str: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for part in str(template_str or "").split(","):
        if ":" in part:
            k, v = part.split(":", 1)
            mapping[k.strip()] = v.strip()
    return mapping


def _subst(val: Any, mapping: dict[str, str]) -> Any:
    if isinstance(val, str):
        for k, v in mapping.items():
            val = val.replace("{" + k + "}", v)
        return val
    if isinstance(val, list):
        return [_subst(x, mapping) for x in val]
    if isinstance(val, dict):
        return {k: _subst(v, mapping) for k, v in val.items()}
    return val


def _opts_from_wf(
    eval_wf_path: str,
    common_path: str | None,
    template_str: str,
) -> dict[str, Any]:
    """Extract eval_corenet_onnx_friends arguments from Snakemake's evaluate.yml + common.yml."""
    with open(eval_wf_path, "rt") as f:
        wf = yaml.safe_load(f) or {}
    mapping = _parse_template_str(template_str)
    wf = _subst(wf, mapping)

    common = {}
    if common_path and os.path.exists(common_path):
        with open(common_path, "rt") as f:
            common = yaml.safe_load(f) or {}

    # Parse dataset options
    metadata = None
    friends_spec = None
    data_source = "detector"
    for ds in wf.get("dataset") or []:
        for opt in ds.get("option") or []:
            s = str(opt).strip()
            if s.startswith("--metadata "):
                metadata = s.split(None, 1)[1].strip()
            elif s.startswith("--friends "):
                # e.g. --friends "" root://...@@HCR_input
                toks = s.split()
                friends_spec = toks[-1]
            elif s.startswith("--data-source "):
                data_source = s.split(None, 1)[1].strip()

    # Parse model result.json
    model_result = None
    model_name = "Final"
    mod_name_hint = ""
    fvt_std = True
    for mod in wf.get("model") or []:
        mod_name_hint = str(mod.get("module", ""))
        opts = mod.get("option") or []
        for idx, opt in enumerate(opts):
            s = str(opt).strip()
            if s == "--no-std":
                fvt_std = False
            if s.startswith("--models"):
                # Either "--models Final path" or ["--models", "Final", "path"]
                parts = s.split()
                if len(parts) >= 3:
                    model_name, model_result = parts[1], parts[2]
                elif idx + 2 < len(opts):
                    model_name = str(opts[idx + 1]).strip()
                    model_result = str(opts[idx + 2]).strip()

    # Parse friend name from analysis
    friend_name = "FvT" if "FvT" in mod_name_hint else "SvB"
    for an in wf.get("analysis") or []:
        for opt in an.get("option") or []:
            s = str(opt).strip()
            if s.startswith("--name "):
                friend_name = s.split(None, 1)[1].strip()

    # Parse IO output
    output = None
    for st in wf.get("setting") or []:
        if st.get("module") == "IO":
            for opt in st.get("option") or []:
                if isinstance(opt, dict) and "output" in opt:
                    output = str(opt["output"])
                elif isinstance(opt, str) and opt.startswith("output:"):
                    output = opt.split(":", 1)[1].strip().strip("\"'")

    # Parse years/eras from common.yml
    years = None
    eras = None
    for st in common.get("setting") or []:
        if st.get("module") == "cms.CollisionData":
            for opt in st.get("option") or []:
                if isinstance(opt, dict):
                    if "years" in opt:
                        years = [str(y) for y in opt["years"]]
                    if "eras" in opt:
                        eras = {str(k): [str(e) for e in v] for k, v in opt["eras"].items()}

    model_type = "FvT" if "FvT" in friend_name or "FvT" in mod_name_hint else "SvB"
    return {
        "model_result": model_result,
        "metadata": metadata,
        "friends_spec": friends_spec,
        "output": output,
        "model_name": model_name,
        "friend_name": friend_name,
        "model_type": model_type,
        "years": years,
        "eras": eras,
        "data_source": data_source,
        "fvt_std": fvt_std,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-PyTorch CoReNet ONNX CPU friend-tree evaluator")
    parser.add_argument("--eval-wf", default=None, help="Snakemake evaluate.yml (alternative to explicit flags)")
    parser.add_argument("--common", default=None, help="Snakemake common.yml")
    parser.add_argument("--template", default="", help="Template mapping string, e.g. 'model: ..., FvT: ...'")
    parser.add_argument("--model-result", default=None, help="Path/URL to model result.json")
    parser.add_argument("--metadata", default=None, help="Dataset metadata YAML file or directory")
    parser.add_argument("--friends", default=None, help="HCR_input friend spec (path@@key)")
    parser.add_argument("--output", default=None, help="Output directory/URL for chunks & result.json")
    parser.add_argument("--model-name", default="Final", help="Output stage name in model result.json")
    parser.add_argument("--friend-name", default="FvT", help="Merged friend name")
    parser.add_argument("--model-type", default="FvT", choices=("FvT", "SvB"))
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--threads", type=int, default=None, help="ORT intra_op_num_threads (default: auto)")
    parser.add_argument("--io-workers", type=int, default=1, help="Concurrent file workers")
    parser.add_argument("--test-files", type=int, default=None)
    parser.add_argument("--years", nargs="*", default=None)
    parser.add_argument(
        "--no-std", action="store_true", help="FvT: do not compute the k-fold spread branch 'std'"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.eval_wf:
        wf_opts = _opts_from_wf(args.eval_wf, args.common, args.template)
        if wf_opts.get("data_source") != "detector":
            raise ValueError(f"eval_onnx only supports --data-source detector (got {wf_opts.get('data_source')!r})")
        eval_corenet_onnx_friends(
            model_result=args.model_result or wf_opts["model_result"],
            metadata=args.metadata or wf_opts["metadata"],
            friends_spec=args.friends or wf_opts["friends_spec"],
            output=args.output or wf_opts["output"],
            model_name=wf_opts["model_name"],
            friend_name=wf_opts["friend_name"],
            model_type=wf_opts["model_type"],
            batch_size=args.batch_size,
            threads=args.threads,
            test_files=args.test_files,
            years=args.years or wf_opts["years"],
            eras=wf_opts["eras"],
            io_workers=args.io_workers,
            fvt_std=wf_opts["fvt_std"] and not args.no_std,
        )
        return 0

    if not all((args.model_result, args.metadata, args.friends, args.output)):
        parser.error("--model-result, --metadata, --friends, and --output are required when --eval-wf is not given")

    eval_corenet_onnx_friends(
        model_result=args.model_result,
        metadata=args.metadata,
        friends_spec=args.friends,
        output=args.output,
        model_name=args.model_name,
        friend_name=args.friend_name,
        model_type=args.model_type,
        batch_size=args.batch_size,
        threads=args.threads,
        test_files=args.test_files,
        years=args.years,
        io_workers=args.io_workers,
        fvt_std=not args.no_std,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
