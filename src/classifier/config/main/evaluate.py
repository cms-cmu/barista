from __future__ import annotations

import logging
import operator as op
from datetime import datetime
from functools import reduce
from itertools import chain
from typing import TYPE_CHECKING

from src.classifier.task import (
    ArgParser,
    Dataset,
    EntryPoint,
    Model,
    TaskOptions,
    converter,
    main,
)
from src.classifier.task.model import ModelRunner

from ..setting import ResultKey
from ._utils import SelectDevice, progress_advance

if TYPE_CHECKING:
    from src.classifier.nn.dataset.evaluation import EvalDatasetLike
    from src.classifier.process.device import Device


class _eval_model:
    def __init__(self, device: Device, dataset: EvalDatasetLike):
        self._device = device
        self._dataset = dataset

    def __call__(self, trainer: ModelRunner):
        return trainer(device=self._device, dataset=self._dataset)


class Main(SelectDevice, main.Main):
    argparser = ArgParser(
        prog="evaluate",
        description="Evaluate multiple models on the same dataset.",
        workflow=[
            (
                "main",
                "[blue]\[loader, ...]=dataset.evaluate()[/blue] initialize datasets",
            ),
            ("main", "[blue]loader()[/blue] prepare datasets"),
            (
                "main",
                "[blue]\[evaluator, ...]=model.evaluate()[/blue] initialize models",
            ),
            ("sub", "[blue]evaluator(device, dataset)[/blue] evaluate models"),
        ],
    )
    argparser.add_argument(
        "--max-evaluators",
        type=converter.int_pos,
        default=1,
        help="Maximum number of concurrent evaluators.",
    )

    def run(self, parser: EntryPoint):
        from concurrent.futures import ProcessPoolExecutor

        from src.classifier.monitor.progress import Progress
        from src.classifier.process import pool, status

        # prepare datasets
        tasks: list[Dataset] = parser.tasks[TaskOptions.dataset.name]
        timer = datetime.now()
        datasets = [
            d
            for d in chain(*(t.evaluate() for t in tasks))
            if getattr(d, "_FriendTreeEvalDataset__chunks", [1])
        ]
        if not datasets:
            # Returning an empty result here only moved the failure: the caller indexes the
            # result as a dict ("list indices must be integers or slices, not str"), and a split
            # without a result has nothing for evaluate_combine to merge. Say what is wrong.
            raise RuntimeError(
                "No non-empty datasets to evaluate: the dataset options of this evaluation select "
                "nothing (for a split evaluation, check eval_splits: e.g. an MC split of a "
                "data-only evaluation)."
            )
        dataset: EvalDatasetLike = reduce(op.add, datasets)
        logging.info(f"Initialized {len(datasets)} datasets in {datetime.now() - timer}, type={type(dataset)}")
        # initialize models
        models: list[Model] = parser.tasks[TaskOptions.model.name]
        timer = datetime.now()
        evaluators = [*chain(*(m.evaluate() for m in models))]
        logging.info(f"Initialized {len(evaluators)} models in {datetime.now() - timer}, evaluators={evaluators}")
        # Single-pass evaluation produces the final merged friend tree directly; write straight to
        # persistent IO.output instead of ephemeral EVAL_SCRATCH (which is deleted on job exit).
        if len(evaluators) == 1 and hasattr(dataset, "set_dump_base_path"):
            from ..setting import IO as cfg_IO

            if not cfg_IO.output.is_null:
                dataset.set_dump_base_path(cfg_IO.output)
        # evaluate models in parallel
        timer = datetime.now()
        if self.opts.max_evaluators == 1:
            with Progress.new(
                total=len(evaluators), msg=("models", "Evaluating")
            ) as progress:
                results = []
                eval_func = _eval_model(self.device, dataset)
                for evaluator in evaluators:
                    results.append(eval_func(evaluator))
                    progress_advance(progress)(None)
        else:
            with (
                ProcessPoolExecutor(
                    max_workers=self.opts.max_evaluators,
                    mp_context=status.context,
                    initializer=status.initializer,
                ) as executor,
                Progress.new(
                    total=len(evaluators), msg=("models", "Evaluating")
                ) as progress,
            ):
                results = [
                    *pool.map_async(
                        executor,
                        _eval_model(self.device, dataset),
                        evaluators,
                        callbacks=[lambda _: progress_advance(progress)],
                        preserve_order=True,
                    )
                ]
        logging.info(f"Evaluated {len(evaluators)} models in {datetime.now() - timer}")
        return {ResultKey.predictions: results}
