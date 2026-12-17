"""Functional test for the DRIVEVLA_SKIP_INDICES_GATHER conditional in training_step.

Rather than spinning up a full HF Trainer (heavy: needs model + dataset + deepspeed),
this test reconstructs the *exact* indices-gather decision block from train_moe.py's
training_step and verifies the four branches:

  1. dist OFF          -> non-distributed path (rank0 logs local indices)
  2. dist ON, SKIP=0   -> all_gather_object called (all ranks participate)
  3. dist ON, SKIP=1   -> all_gather_object SKIPPED, rank0 logs local indices
  4. skip_inference=True-> entire block skipped (no gather, no log_queue.put)
  5. logging_steps cadence -> block only fires when step % logging_steps == 0

The decision block is copied verbatim from utils/train_moe.py training_step.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        raise AssertionError(name)


# ---- the decision block, copied verbatim from train_moe.py training_step ----
def indices_gather_block(trainer, indices):
    """Mirror of the post-forward indices-gather logic in training_step."""
    loss = 0.0  # placeholder; real training_step returns super().training_step()
    import torch.distributed as dist

    _skip_gather = os.environ.get('DRIVEVLA_SKIP_INDICES_GATHER', '0') == '1'
    if indices is not None and trainer.is_in_train and trainer.state.global_step % trainer.args.logging_steps == 0 and not getattr(trainer.args, "skip_inference", False):
        if dist.is_initialized() and not _skip_gather:
            gathered_indices_list = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_indices_list, indices.cpu().tolist())
            if trainer.state.is_world_process_zero:
                consolidated_indices = [item for sublist in gathered_indices_list for item in sublist]
                trainer.log_queue.put((trainer.state.global_step, consolidated_indices))
        else:
            if trainer.state.is_world_process_zero:
                consolidated_indices = indices.cpu().tolist()
                trainer.log_queue.put((trainer.state.global_step, consolidated_indices))
    return loss


class FakeArgs:
    def __init__(self, logging_steps=1, skip_inference=False):
        self.logging_steps = logging_steps
        self.skip_inference = skip_inference


class FakeState:
    def __init__(self, global_step=0, is_world_process_zero=True):
        self.global_step = global_step
        self.is_world_process_zero = is_world_process_zero


class FakeTrainer:
    def __init__(self, is_in_train=True, logging_steps=1, skip_inference=False,
                 global_step=0, is_world_process_zero=True):
        self.is_in_train = is_in_train
        self.args = FakeArgs(logging_steps, skip_inference)
        self.state = FakeState(global_step, is_world_process_zero)
        self.log_queue = SimpleNamespace(put=lambda x: None)  # patched per-test
        self.gather_calls = 0
        self.logged = None  # last put payload

        # patch log_queue.put to capture
        def _put(x):
            self.logged = x
        self.log_queue.put = _put


def test_non_distributed_local_log():
    """dist OFF -> rank0 logs its own local indices (no gather)."""
    with mock.patch("torch.distributed.is_initialized", return_value=False):
        os.environ.pop("DRIVEVLA_SKIP_INDICES_GATHER", None)
        t = FakeTrainer()
        indices_gather_block(t, __import__('torch').tensor([10,20,30]))
        check("non-distributed: logged local indices", t.logged == (0, [10, 20, 30]))


def test_distributed_skip_off_calls_gather():
    """dist ON, SKIP=0 -> all_gather_object IS called."""
    with mock.patch("torch.distributed.is_initialized", return_value=True), \
         mock.patch("torch.distributed.get_world_size", return_value=2), \
         mock.patch("torch.distributed.all_gather_object",
                    side_effect=lambda lst, x: (lst.__setitem__(0, x), lst.__setitem__(1, [99]))):
        os.environ["DRIVEVLA_SKIP_INDICES_GATHER"] = "0"
        t = FakeTrainer(is_world_process_zero=True)
        indices_gather_block(t, __import__('torch').tensor([1,2]))
        check("dist+skip=0: gather happened (consolidated logged)",
              t.logged is not None and 1 in t.logged[1] and 99 in t.logged[1],
              f"logged={t.logged}")


def test_distributed_skip_on_skips_gather():
    """dist ON, SKIP=1 -> all_gather_object NOT called; rank0 logs local."""
    gather_called = {"n": 0}
    with mock.patch("torch.distributed.is_initialized", return_value=True), \
         mock.patch("torch.distributed.get_world_size", return_value=4), \
         mock.patch("torch.distributed.all_gather_object",
                    side_effect=lambda lst, x: (lst.__setitem__(0, x), lst.__setitem__(1, x), gather_called.__setitem__("n", gather_called["n"] + 1))):
        os.environ["DRIVEVLA_SKIP_INDICES_GATHER"] = "1"
        t = FakeTrainer(is_world_process_zero=True)
        indices_gather_block(t, __import__('torch').tensor([5,6,7]))
        check("dist+skip=1: all_gather_object NOT called", gather_called["n"] == 0)
        check("dist+skip=1: rank0 logged local indices", t.logged == (0, [5, 6, 7]))


def test_skip_inference_skips_block():
    """skip_inference=True -> entire block skipped (no gather, no log)."""
    gather_called = {"n": 0}
    with mock.patch("torch.distributed.is_initialized", return_value=True), \
         mock.patch("torch.distributed.get_world_size", return_value=2), \
         mock.patch("torch.distributed.all_gather_object",
                    side_effect=lambda lst, x: (lst.__setitem__(0, x), lst.__setitem__(1, x), gather_called.__setitem__("n", gather_called["n"] + 1))):
        os.environ.pop("DRIVEVLA_SKIP_INDICES_GATHER", None)
        t = FakeTrainer(skip_inference=True)
        indices_gather_block(t, __import__('torch').tensor([1,2,3]))
        check("skip_inference: no gather", gather_called["n"] == 0)
        check("skip_inference: no log", t.logged is None)


def test_logging_steps_cadence():
    """Block only fires when global_step % logging_steps == 0."""
    gather_called = {"n": 0}
    with mock.patch("torch.distributed.is_initialized", return_value=True), \
         mock.patch("torch.distributed.get_world_size", return_value=2), \
         mock.patch("torch.distributed.all_gather_object",
                    side_effect=lambda lst, x: (lst.__setitem__(0, x), lst.__setitem__(1, x), gather_called.__setitem__("n", gather_called["n"] + 1))):
        os.environ["DRIVEVLA_SKIP_INDICES_GATHER"] = "0"
        # step=3, logging_steps=10 -> 3%10 != 0 -> should NOT fire
        t = FakeTrainer(logging_steps=10, global_step=3, is_world_process_zero=True)
        indices_gather_block(t, __import__('torch').tensor([1,2]))
        check("cadence: step3/logging10 -> no gather", gather_called["n"] == 0)
        check("cadence: step3/logging10 -> no log", t.logged is None)
        # step=10, logging_steps=10 -> 10%10 == 0 -> fires
        t2 = FakeTrainer(logging_steps=10, global_step=10, is_world_process_zero=True)
        indices_gather_block(t2, __import__('torch').tensor([1, 2]))
        check("cadence: step10/logging10 -> gather happens", gather_called["n"] == 1)
        check("cadence: step10/logging10 -> logged", t2.logged is not None)


def test_indices_none_skips_block():
    """indices=None -> block skipped entirely."""
    os.environ.pop("DRIVEVLA_SKIP_INDICES_GATHER", None)
    t = FakeTrainer()
    indices_gather_block(t, None)
    check("indices=None: no log", t.logged is None)


def test_not_in_train_skips_block():
    """is_in_train=False -> block skipped (e.g. eval)."""
    os.environ.pop("DRIVEVLA_SKIP_INDICES_GATHER", None)
    t = FakeTrainer(is_in_train=False)
    indices_gather_block(t, __import__('torch').tensor([1,2]))
    check("not in train: no log", t.logged is None)


def test_non_rank0_no_log():
    """Non-rank0 (is_world_process_zero=False) -> no log_queue.put, but gather still runs."""
    with mock.patch("torch.distributed.is_initialized", return_value=True), \
         mock.patch("torch.distributed.get_world_size", return_value=2), \
         mock.patch("torch.distributed.all_gather_object", side_effect=lambda *a: None):
        os.environ["DRIVEVLA_SKIP_INDICES_GATHER"] = "0"
        t = FakeTrainer(is_world_process_zero=False)
        indices_gather_block(t, __import__('torch').tensor([1,2]))
        check("non-rank0: no log", t.logged is None)


def main():
    print("=== train_moe.py indices-gather block tests ===")
    tests = [
        test_non_distributed_local_log,
        test_distributed_skip_off_calls_gather,
        test_distributed_skip_on_skips_gather,
        test_skip_inference_skips_block,
        test_logging_steps_cadence,
        test_indices_none_skips_block,
        test_not_in_train_skips_block,
        test_non_rank0_no_log,
    ]
    n = 0
    for t in tests:
        n += 1
        t()
    print(f"\n{PASS} all {n} tests passed")


if __name__ == "__main__":
    main()
