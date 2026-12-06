import logging
import operator as op
import sys
from collections import defaultdict
from functools import reduce
from typing import Iterable

from src.classifier.task import Analysis, ArgParser, converter

from ..setting import IO, ResultKey


class Merge(Analysis):
    argparser = ArgParser()
    argparser.add_argument(
        "--name",
        help="the name of the merged friend tree",
        default=None,
    )
    argparser.add_argument(
        "--base",
        default="chunks",
        help="the base path to store the evaluation results",
    )
    argparser.add_argument(
        "--naming",
        default=...,
        help="the rule to name friend tree files for evaluation",
    )
    argparser.add_argument(
        "--step",
        type=converter.int_pos,
        default=sys.maxsize,
        help="the number entries to load for each step",
    )
    argparser.add_argument(
        "--workers",
        type=converter.int_pos,
        default=1,
        help="the number of workers to run in parallel",
    )
    argparser.add_argument(
        "--stage",
        default=...,
        help="the name of the evaluation stage to merge",
    )
    argparser.add_argument(
        "--clean",
        action="store_true",
        help="remove the original friend trees after merging",
    )
    argparser.add_argument(
        "--optimize-step",
        type=converter.int_pos,
        default=None,
        help="the number of entries to load for each step when optimizing the merged friend tree.",
    )
    argparser.add_argument(
        "--std",
        action="extend",
        nargs="+",
        help="calculate the std of the specified branches",
        default=[],
    )

    def analyze(self, results: list[dict]):
        from src.classifier.root.kfold import MergeMean, MergeStd, merge_kfolds

        kfolds = _load_friends(self.opts.stage, results)
        logging.debug(f"analyze: kfolds count={len(kfolds)}, content={[f.name for f in kfolds]}")
        if len(kfolds) == 1 and not self.opts.std:
            merged = kfolds[0]
            if self.opts.name is not None:
                merged.name = self.opts.name
            logging.info(
                f"Single-pass k-fold output detected (1 friend tree); skipping redundant kfold.Merge for {merged.name}."
            )
            return [lambda m=merged: {"merged": m}]
        if len(kfolds) > 1:
            methods = [MergeMean]
            if self.opts.std:
                methods.append(MergeStd(self.opts.std))
            return [
                merge_kfolds(
                    *kfolds,
                    methods=methods,
                    step=self.opts.step,
                    workers=self.opts.workers,
                    friend_name=self.opts.name,
                    dump_base_path=IO.output / self.opts.base,
                    dump_naming=self.opts.naming,
                    clean=self.opts.clean,
                    optimize=self.opts.optimize_step,
                )
            ]
        return []


def _load_friends(stage: str, results: list[dict]):
    from src.data_formats.root import Friend

    kfolds: list[Friend] = []
    logging.debug(f"_load_friends: stage={stage}, results count={len(results)}")
    for result in results:
        if not isinstance(result, dict):
            continue
        predictions: list[dict] = result.get(ResultKey.predictions)
        if predictions is None:
            logging.debug("_load_friends: predictions is None!")
            continue
        logging.debug(f"_load_friends: predictions count={len(predictions)}")
        for prediction in predictions:
            outputs: list[dict] = prediction.get("outputs")
            if not isinstance(outputs, Iterable):
                logging.debug(f"_load_friends: outputs not iterable: {type(outputs)}")
                continue
            logging.debug(f"_load_friends: outputs count={len(outputs)}")
            for output in outputs:
                logging.debug(f"_load_friends: output keys={output.keys()}, stage={output.get('stage')}, name={output.get('name')}")
                if (output.get("stage") != "Evaluation") or (
                    (stage is not ...) and (output.get("name") != stage)
                ):
                    logging.debug("_load_friends: stage mismatch or name mismatch, skipping")
                    continue
                friends: dict = output.get("output")
                if not isinstance(friends, Iterable):
                    logging.debug(f"_load_friends: friends not iterable: {type(friends)}")
                    continue
                datasets: dict[str, list[Friend]] = defaultdict(list)
                logging.debug(f"_load_friends: looping over friends (count={len(friends)})")
                for friend in friends:
                    dataset = None
                    if isinstance(friend, Friend):
                        dataset = friend
                    else:
                        try:
                            dataset = Friend.from_json(friend)
                        except Exception as e:
                            logging.debug(f"_load_friends: Friend.from_json failed: {e}")
                            ...
                    if dataset is not None:
                        logging.debug(f"_load_friends: found dataset: name={dataset.name}, branches={dataset._branches}, n_entries={dataset.n_entries}, fragments={dataset.n_fragments}")
                        datasets[dataset.name].append(dataset)
                logging.debug(f"_load_friends: datasets keys={list(datasets.keys())}")
                for k, v in datasets.items():
                    logging.debug(f"_load_friends: dataset name={k}, count of friends={len(v)}")
                    merged = reduce(op.add, v)
                    logging.debug(f"_load_friends: merged friend: name={merged.name}, branches={merged._branches}, n_entries={merged.n_entries}, fragments={merged.n_fragments}")
                    kfolds.append(merged)
    return kfolds
