from __future__ import annotations

import gc
import json
import logging
import re
import time
import uuid
from abc import abstractmethod
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from itertools import chain
from typing import Iterable

import awkward as ak
import numpy as np
import numpy.typing as npt
import uproot
from src.skimmer.cutflow import cutflow
from src.data_formats.awkward.zip import NanoAOD
from src.data_formats.root import Chunk, TreeReader, TreeWriter, merge
from src.storage.eos import EOS, PathLike
from src.utils.wrapper import retry
from coffea.processor import ProcessorABC

_PICOAOD = "picoAOD"
_ROOT = ".root"


class SkimmingError(Exception):
    __module__ = Exception.__module__


# A read through XRootD/fsspec that fails transiently surfaces as an OSError, or as a bare
# ValueError from the XRootD client ("I/O operation on closed file", fsspec_xrootd vector_read).
_TRANSIENT_IO_MESSAGES = ("I/O operation on closed file",)


def _is_transient_io(e: Exception) -> bool:
    return isinstance(e, OSError) or (
        isinstance(e, ValueError) and any(m in str(e) for m in _TRANSIENT_IO_MESSAGES)
    )


def _log_exception(e, *_):
    if _is_transient_io(e):
        # Re-raise, so the dask executor retries the task (DaskExecutor retries) with a fresh file
        # handle. Returned empty here, the chunk silently went missing and the whole skim failed its
        # integrity check (mixeddata_run3_2024: 1-2 of ~2300 chunks per run, out of ~14 such errors).
        raise e
    logging.error("The following exception occurred during skimming:", exc_info=e)
    return {}


_decompression_executor = uproot.ThreadPoolExecutor()

# Chunk-metadata key holding the per-chunk result entries that are not flat scalars (the cutflow
# from addOutputSkim, lumis_processed, ...). Without it a chunk reused from its output file (a dask
# retry after the first attempt already wrote it) came back without them, so the registry cutflow
# and lumis_processed undercounted while total_events/saved_events were complete (2025 G01:
# cutflow 'all' 1.39 M short; 2026 A0 test: 518 short).
_EXTRAS_KEY = "_extras_json"


def _to_jsonable(x):
    """JSON form that keeps dict key types (lumis_processed uses int run numbers)."""
    if isinstance(x, dict):
        return {"__items__": [[_to_jsonable(k), _to_jsonable(v)] for k, v in x.items()]}
    if isinstance(x, (list, tuple, set, np.ndarray)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def _from_jsonable(x):
    if isinstance(x, dict) and "__items__" in x:
        return {_from_jsonable(k): _from_jsonable(v) for k, v in x["__items__"]}
    if isinstance(x, list):
        return [_from_jsonable(v) for v in x]
    return x


def _clear_cache(events: ak.Array):
    # Purge cached branches and virtual buffers
    for cache in getattr(events, "caches", []):
        cache.clear()
    behavior = getattr(events, "behavior", None)
    if isinstance(behavior, dict):
        for k in list(behavior.keys()):
            if isinstance(k, tuple) and len(k) > 0 and isinstance(k[0], str) and k[0].startswith("__"):
                behavior.pop(k, None)
    gc.collect()


def _branch_filter(collections: Iterable[str], branches: Iterable[str]):
    branches = chain(
        map("({}_.*)".format, collections or ()),
        map("(n{})".format, collections or ()),
        map("({})".format, branches or ()),
    )
    return rf'^(?!({"|".join(branches)})$).*$'


class PicoAOD(ProcessorABC):
    def __init__(
        self,
        base_path: PathLike,
        step: int,
        skip_collections: Iterable[str] = None,
        skip_branches: Iterable[str] = None,
        pico_base_name: str = _PICOAOD,
        campaign: str = ...,
    ):
        self._base = EOS(base_path)
        self._step = step
        self._pico_base_name = pico_base_name
        if campaign is ...:
            campaign = f"skim-{uuid.uuid4().hex[:8]}"
        if campaign is not None:
            logging.info(f"Using campaign name: {campaign}")
        self._campaign = campaign

        self._branch_filter = re.compile(
            _branch_filter(skip_collections, skip_branches)
        )
        self._transform = NanoAOD(regular=False, jagged=True)

    def _filter(self, branches: set[str]):
        return {*filter(self._branch_filter.match, branches)}

    def update_branch_filter(self, skip_collections, skip_branches):
        self._branch_filter = re.compile(
            _branch_filter(skip_collections, skip_branches)
        )

    @abstractmethod
    def select(
        self, events: ak.Array
    ) -> (
        npt.NDArray[np.bool_]
        | tuple[npt.NDArray[np.bool_], ak.Array]
        | tuple[npt.NDArray[np.bool_], ak.Array | None, dict]
    ):
        pass

    def preselect(self, events: ak.Array) -> npt.NDArray[np.bool_] | None:
        pass

    @property
    def preselected(self):
        return self._preselected

    # no retry here, return empty dict if any exception -- except transient I/O errors, which
    # _log_exception re-raises so that dask retries the whole task (a retry here would reuse the
    # lazily-read events and their closed file handle)
    @retry(1, handler=_log_exception, skip=(SkimmingError,))
    def process(self, events: ak.Array):
        EOS.set_retry(3, 10)  # 3 retries with 10 seconds interval

        # prepare
        dataset = events.metadata["dataset"]
        chunk = Chunk.from_coffea_events(events)
        source_chunk = {str(chunk.path): [(chunk.entry_start, chunk.entry_stop)]}
        path = (
            self._base
            / f"{dataset}/{self._pico_base_name}_{chunk.uuid}_{chunk.entry_start}_{chunk.entry_stop}{_ROOT}"
        )

        # check if chunks is already finished
        if self._campaign is not None:
            reader = TreeReader()
            try:
                cached = Chunk(path, fetch=True)
                metadata = reader.load_metadata(
                    self._campaign, cached, builtin_types=True
                )
                extras = metadata.pop(_EXTRAS_KEY, None)
                if extras:
                    metadata |= _from_jsonable(json.loads(extras))
                else:
                    logging.warning(
                        f"Reusing {cached.path} without stored cutflow/lumis: the registry "
                        "cutflow and lumis_processed will miss this chunk"
                    )
                return {dataset: metadata | {"files": [cached], "source": source_chunk}}
            except Exception:
                pass

    # select events
    # self._cutFlow should be set by child classes, not here
        # preselect
        preselected = self.preselect(events)
        if preselected is None:
            self._preselected = np.ones(len(events), dtype=bool)
        else:
            self._preselected = np.asarray(preselected)
        self._preselected.setflags(write=False)

        # select
        selected = self.select(events)

        # Parse single-stream or multi-stream returns
        is_multi_stream = isinstance(selected, dict)
        streams: dict[str | None, dict] = {}

        if is_multi_stream:
            for stream_name, stream_val in selected.items():
                stream_added, stream_result = None, {}
                if isinstance(stream_val, tuple):
                    if len(stream_val) >= 2:
                        stream_added = stream_val[1]
                    if len(stream_val) >= 3:
                        stream_result = stream_val[2] or stream_result
                    stream_mask = stream_val[0]
                else:
                    stream_mask = stream_val
                if preselected is not None:
                    stream_mask = preselected & stream_mask
                streams[stream_name] = {
                    "selected": np.asarray(stream_mask),
                    "added": stream_added,
                    "result": stream_result,
                }
        else:
            added, result_extra = None, {}
            if isinstance(selected, tuple):
                if len(selected) >= 2:
                    added = selected[1]
                if len(selected) >= 3:
                    result_extra = selected[2] or result_extra
                selected = selected[0]
            if preselected is not None:
                selected = preselected & selected
            streams[None] = {
                "selected": np.asarray(selected),
                "added": added,
                "result": result_extra,
            }

        # Calculate union of all selected streams
        union_selected = np.zeros(len(events), dtype=bool)
        for s in streams.values():
            union_selected |= s["selected"]

        # Common weights calculation
        weights = {}
        if "genWeight" in events.fields:
            genWeight = events.genWeight
            if preselected is not None:
                genWeight = genWeight[preselected]
                outliers = events[~preselected]
                if len(outliers) > 0:
                    weights["outliers"] = [int(e) for e in outliers.event]
                    weights["sumw_diff"] = float(np.sum(outliers.genWeight))
                    weights["sumw2_diff"] = float(np.sum(outliers.genWeight**2))
            weights["sumw"] = float(np.sum(genWeight))
            weights["sumw2"] = float(np.sum(genWeight**2))
        else:
            nevents = len(events) if preselected is None else float(np.sum(preselected))
            weights["sumw"] = nevents
            weights["sumw2"] = nevents

        result = {}
        stream_metadata = {}
        for stream_name, s in streams.items():
            stream_dataset = dataset if stream_name is None else f"{dataset}_{stream_name}"
            stream_saved = int(np.sum(s["selected"]))
            metadata = (
                {
                    "total_events": len(events),
                    "saved_events": stream_saved,
                }
                | weights
                | s["result"]
            )
            stream_metadata[stream_name] = metadata
            result[stream_dataset] = metadata | {
                "files": [],
                "source": source_chunk,
            }
            if hasattr(self, "_cutFlow") and self._cutFlow is not None:
                self._cutFlow.addOutputSkim(result, stream_dataset)
                if "genWeight" not in events.fields:
                    self._cutFlow.addOutputLumisProcessed(
                        result, stream_dataset, events.run, events.luminosityBlock
                    )

            # Sanity check
            if s["added"] is not None and (size := len(s["added"])) != stream_saved:
                raise SkimmingError(
                    f"Length of additional branches ({size}) does not match the number of selected events ({stream_saved}) for stream {stream_name}"
                )

        # Clear cache
        _clear_cache(events)

        # Save selected events
        total_saved = sum(result[k]["saved_events"] for k in result)
        if total_saved > 0:
            reader = TreeReader(self._filter)
            active_writers: dict[str | None, TreeWriter] = {}
            saved_counters: dict[str | None, int] = {k: 0 for k in streams}

            for stream_name, s in streams.items():
                stream_dataset = dataset if stream_name is None else f"{dataset}_{stream_name}"
                if result[stream_dataset]["saved_events"] > 0:
                    stream_path = (
                        self._base
                        / f"{stream_dataset}/{self._pico_base_name}_{chunk.uuid}_{chunk.entry_start}_{chunk.entry_stop}{_ROOT}"
                    )
                    writer = TreeWriter()(stream_path)
                    writer.__enter__()
                    active_writers[stream_name] = writer

            try:
                with reader._open_with_retry(chunk.path) as file:
                    tree = file[chunk.name]
                    branches = chunk.branches
                    if self._filter is not None:
                        branches = self._filter(branches)
                    for i, chunks in enumerate(
                        Chunk.partition(self._step, chunk, common_branches=True)
                    ):
                        _union = union_selected[i * self._step : (i + 1) * self._step]
                        _range = np.arange(len(_union))[_union]
                        if len(_range) == 0:
                            continue
                        _start, _stop = int(_range[0]), int(_range[-1] + 1)
                        _entry_start = (chunks[0].entry_start or 0) + _start
                        _entry_stop = (chunks[0].entry_start or 0) + _stop
                        data = tree.arrays(
                            expressions=branches,
                            entry_start=_entry_start,
                            entry_stop=_entry_stop,
                            library="ak",
                            decompression_executor=_decompression_executor,
                        )

                        for stream_name, writer in active_writers.items():
                            s = streams[stream_name]
                            _stream_sel = s["selected"][i * self._step + _start : i * self._step + _stop]
                            if not np.any(_stream_sel):
                                continue
                            stream_data = data[_stream_sel]
                            if s["added"] is not None:
                                n_sel = int(np.sum(_stream_sel))
                                cur_saved = saved_counters[stream_name]
                                _added = s["added"][cur_saved : cur_saved + n_sel]
                                for k in s["added"].fields:
                                    stream_data[k] = _added[k]
                                saved_counters[stream_name] = cur_saved + n_sel
                            stream_data = self._transform(stream_data)
                            writer.extend(stream_data)
            finally:
                for stream_name, writer in active_writers.items():
                    stream_dataset = dataset if stream_name is None else f"{dataset}_{stream_name}"
                    if self._campaign is not None:
                        meta = stream_metadata[stream_name]
                        extras = {
                            k: v for k, v in result[stream_dataset].items()
                            if k not in meta and k not in ("files", "source")
                        }
                        if extras:
                            meta = meta | {_EXTRAS_KEY: json.dumps(_to_jsonable(extras))}
                        writer.save_metadata(self._campaign, meta)
                    writer.__exit__(None, None, None)
                    if writer.tree is not None:
                        result[stream_dataset]["files"].append(writer.tree)

        return result

    def postprocess(self, accumulator):
        pass


def _fetch_metadata(dataset: str, path: PathLike):
    try:
        with uproot.open(path, timeout=120) as f:
            if "Runs" in f and "genEventCount" in f["Runs"].keys():
                data = f["Runs"].arrays(
                    ["genEventCount", "genEventSumw", "genEventSumw2"]
                )
                return {
                    dataset: {
                        "count": int(np.sum(data["genEventCount"])),
                        "sumw_raw": float(
                            np.sum(data["genEventSumw"].to_numpy().astype(np.float64))
                        ),
                        "sumw2_raw": float(
                            np.sum(data["genEventSumw2"].to_numpy().astype(np.float64))
                        ),
                    }
                }
            else:
                return {dataset: {"count": float(f["Events"].num_entries)}}
    except Exception as e:
        logging.warning(f'Could not fetch metadata for "{path}": {e}')
        return {dataset: {"bad_files": [str(EOS(path))]}}


def fetch_metadata(
    fileset: dict[str, dict[str, list[str]]], n_process: int = None, dask: bool = True
) -> list[dict[str, dict[str]]]:
    if not dask:
        with ProcessPoolExecutor(max_workers=n_process) as executor:
            tasks: list[Future] = []
            for dataset, files in fileset.items():
                for file in files["files"]:
                    tasks.append(executor.submit(_fetch_metadata, dataset, file))
            results = [task.result() for task in tasks]
    else:
        from dask import delayed

        func = delayed(_fetch_metadata)
        results = []
        for dataset, files in fileset.items():
            for file in files["files"]:
                results.append(func(dataset, file))
    return results


def _has_no_events(file) -> bool:
    """True for an input with zero entries (or no Events tree): it yields no chunk, so its absence
    from the outputs is not a failure. PromptReco NanoAOD datasets carry such files (2025
    ParkingHH1: 15 of 3,7k files); without this every era holding one skipped the merge."""
    try:
        with uproot.open(str(file), timeout=120) as f:
            return "Events" not in f or f["Events"].num_entries == 0
    except Exception as e:
        logging.warning(f'Could not open "{file}" to check for zero entries: {e}')
        return False


def integrity_check(
    fileset: dict[str, dict[str, list[str]]],
    output: dict[str, dict[str, dict[str, list[tuple[int, int]]]]],
    num_entries: dict[str, dict[str, int]] = None,
    max_workers: int = 16,
):
    t0 = time.monotonic()
    complete = True
    logging.info("Checking integrity of the picoAOD...")
    empty_datasets = {d for d, v in fileset.items() if len(v.get("files", [])) == 0}
    diff = (set(fileset) - set(output)) - empty_datasets
    base_missing = {}
    if diff:
        logging.error(f"The whole dataset is missing: {diff}")
        complete = False
        base_missing["dataset_missing"] = list(diff)

    dataset_io: dict[str, tuple[list[EOS], dict[EOS, list[tuple[int, int]]]]] = {}
    missing_to_check: list[EOS] = []
    seen_missing: set[EOS] = set()
    for dataset in output:
        if len(output[dataset]["files"]) == 0:
            logging.warning(f'No file is saved for "{dataset}"')
        inputs = [EOS(f) for f in fileset[dataset]["files"]]
        outputs = {EOS(k): v for k, v in output[dataset]["source"].items()}
        dataset_io[dataset] = (inputs, outputs)
        for file in inputs:
            if file not in outputs and file not in seen_missing:
                seen_missing.add(file)
                missing_to_check.append(file)

    no_events: dict[EOS, bool] = {}
    if missing_to_check:
        workers = min(max_workers, len(missing_to_check))
        logging.info(
            f"Checking {len(missing_to_check)} missing input file(s) for zero events "
            f"(max_workers={workers})..."
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            no_events = dict(
                zip(missing_to_check, executor.map(_has_no_events, missing_to_check))
            )

    for dataset in output:
        inputs, outputs = dataset_io[dataset]
        ns = (
            None
            if num_entries is None
            else {EOS(k): v for k, v in num_entries[dataset].items()}
        )
        file_missing = []
        chunk_missing = []
        for file in inputs:
            if file not in outputs and no_events.get(file, False):
                logging.info(f'Input file has no events, nothing to skim: "{file}"')
            elif file not in outputs:
                logging.error(f'The whole file is missing in outputs: "{file}"')
                complete = False
                file_missing.append(str(file))
            else:
                chunks = sorted(outputs[file], key=lambda x: x[0])
                if ns is not None:
                    chunks.append((ns[file], ns[file]))
                merged = []
                start, stop = 0, 0
                for _start, _stop in chunks:
                    if _start != stop:
                        if start != stop:
                            merged.append([str(start), str(stop)])
                        start = _start
                        logging.error(f'Missing chunk: [{stop}, {_start}) in "{file}"')
                        complete = False
                        chunk_missing.append(f'[{stop}, {_start}) in "{file}"')
                    stop = _stop
                if start != stop:
                    merged.append([start, stop])
        ds_missing = dict(base_missing)
        if file_missing:
            ds_missing["file_missing"] = file_missing
        if chunk_missing:
            ds_missing["chunk_missing"] = chunk_missing
        output[dataset].pop("source")
        output[dataset]["missing"] = ds_missing

    logging.info(
        f"Integrity check finished in {time.monotonic() - t0:.1f}s "
        f"(complete={complete}, datasets={len(output)}, "
        f"checked_missing_files={len(missing_to_check)})"
    )
    return output, complete


def resize(
    base_path: PathLike,
    output: dict[str, dict[str, list[Chunk]]],
    step: int,
    chunk_size: int,
    dask: bool = True,
    pico_base_name: str = _PICOAOD,
    clean_source: bool = True,
    max_workers: int = 16,
):
    base = EOS(base_path)
    transform = NanoAOD(regular=False, jagged=True)
    datasets = [dataset for dataset, chunks in output.items() if len(chunks["files"]) > 0]

    def _resize_one(dataset: str):
        t0 = time.monotonic()
        n_src = len(output[dataset]["files"])
        res = merge.resize(
            base / dataset / f"{pico_base_name}{_ROOT}",
            *output[dataset]["files"],
            step=step,
            chunk_size=chunk_size,
            reader_options={"transform": transform},
            clean_source=clean_source,
            dask=dask,
        )
        if not dask:
            logging.info(
                f'Resized "{dataset}": {n_src} -> {len(res)} chunk(s) '
                f"in {time.monotonic() - t0:.1f}s"
            )
        return dataset, res

    if not dask and len(datasets) > 1:
        workers = min(max_workers, len(datasets))
        logging.info(
            f"Resizing {len(datasets)} dataset(s) concurrently (max_workers={workers})..."
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for dataset, res in executor.map(_resize_one, datasets):
                output[dataset]["files"] = res
    else:
        for dataset in datasets:
            _, output[dataset]["files"] = _resize_one(dataset)
    return output
