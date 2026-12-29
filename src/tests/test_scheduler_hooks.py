"""Unit tests for opt-in FixedStep/CosineAnnealing optimizer, warmup, and grad_clip hooks."""

from __future__ import annotations

import unittest

try:
    import torch
    from torch import nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "Requires torch (run inside ./run_container classifier)")
class TestSchedulerHooks(unittest.TestCase):
    def test_optimizer_selection(self):
        from src.classifier.config.scheduler.basic import FixedStep

        model = nn.Linear(4, 2)
        s_default = FixedStep()
        self.assertIsInstance(s_default.optimizer(model.parameters()), torch.optim.Adam)

        s_adamw = FixedStep(optimizer_name="adamw", weight_decay=1e-3)
        opt = s_adamw.optimizer(model.parameters())
        self.assertIsInstance(opt, torch.optim.AdamW)
        self.assertAlmostEqual(opt.param_groups[0]["weight_decay"], 1e-3)

        with self.assertRaises(ValueError):
            FixedStep(optimizer_name="invalid").optimizer(model.parameters())

    def test_cosine_warmup_curve_and_resume(self):
        from src.classifier.config.scheduler.basic import CosineAnnealing

        model = nn.Linear(4, 2)
        sched = CosineAnnealing(
            epoch=25, lr_init=3e-3, eta_min=1e-5, warmup_epochs=2, warmup_start_factor=0.1
        )
        opt = sched.optimizer(model.parameters())
        lr = sched.lr_scheduler(opt)
        lrs = [lr.get_last_lr()[0]]
        for ep in range(1, 25):
            lr.step(ep)
            lrs.append(lr.get_last_lr()[0])

        self.assertAlmostEqual(lrs[0], 3e-4, places=8)
        self.assertAlmostEqual(lrs[1], 3e-3 * 0.55, places=8)
        self.assertAlmostEqual(lrs[2], 3e-3, places=8)
        self.assertLess(lrs[-1], 3e-5)
        self.assertGreater(lrs[-1], 1e-5)

        # Resume check
        state = lr.state_dict()
        opt2 = sched.optimizer(model.parameters())
        lr2 = sched.lr_scheduler(opt2)
        lr2.load_state_dict(state)
        self.assertAlmostEqual(lr2.get_last_lr()[0], lrs[-1], places=10)

    def test_fixedstep_warmup_curve(self):
        from src.classifier.config.scheduler.basic import FixedStep

        model = nn.Linear(4, 2)
        sched = FixedStep(epoch=6, lr_init=1e-2, lr_scale=0.5, lr_milestones=[3], warmup_epochs=1)
        opt = sched.optimizer(model.parameters())
        lr = sched.lr_scheduler(opt)
        lrs = [lr.get_last_lr()[0]]
        for ep in range(1, 6):
            lr.step(ep)
            lrs.append(lr.get_last_lr()[0])

        self.assertAlmostEqual(lrs[0], 1e-3, places=8)
        self.assertAlmostEqual(lrs[1], 1e-2, places=8)
        self.assertAlmostEqual(lrs[2], 1e-2, places=8)
        self.assertAlmostEqual(lrs[3], 5e-3, places=8)

    def test_cosine_wsd_curve(self):
        from src.classifier.config.scheduler.basic import CosineAnnealing

        model = nn.Linear(4, 2)
        sched = CosineAnnealing(
            epoch=20,
            lr_init=4e-3,
            eta_min=1e-5,
            warmup_epochs=1,
            warmup_start_factor=0.3,
            stable_epochs=12,
        )
        opt = sched.optimizer(model.parameters())
        lr = sched.lr_scheduler(opt)
        lrs = [lr.get_last_lr()[0]]
        for ep in range(1, 20):
            lr.step(ep)
            lrs.append(lr.get_last_lr()[0])

        self.assertAlmostEqual(lrs[0], 4e-3 * 0.3, places=8)
        for ep in range(1, 14):
            self.assertAlmostEqual(lrs[ep], 4e-3, places=8)
        self.assertLess(lrs[14], 4e-3)
        for ep in range(14, 19):
            self.assertGreater(lrs[ep], lrs[ep + 1])
        self.assertGreater(lrs[19], 1e-5)

    def test_default_cosine_unchanged(self):
        from src.classifier.config.scheduler.basic import CosineAnnealing

        model = nn.Linear(4, 2)
        sched = CosineAnnealing(epoch=20, lr_init=1e-2, eta_min=1e-6)
        opt = sched.optimizer(model.parameters())
        lr = sched.lr_scheduler(opt)
        self.assertIsInstance(lr, torch.optim.lr_scheduler.CosineAnnealingLR)

    def test_grad_clip_and_empty_finetune_parse(self):
        from src.classifier.config.scheduler.basic import FixedStep
        from src.classifier.task import parse

        s = FixedStep(grad_clip=1.0)
        self.assertEqual(s.grad_clip, 1.0)
        self.assertIsNone(parse.instance([], "src.classifier.config.scheduler"))


if __name__ == "__main__":
    unittest.main()
