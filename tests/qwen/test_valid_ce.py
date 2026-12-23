import unittest

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None

from drivevla_ross.valid_ce import valid_token_ce_loss


@unittest.skipIf(torch is None, "torch is required")
class ValidTokenCETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.hidden = torch.randn(2, 3, 4, requires_grad=True)
        self.lm_head = nn.Linear(4, 7, bias=False)
        self.labels = torch.tensor([[1, 2, -100], [4, 5, 6]])

    def _expected(self, reduction, num_items=None):
        shift_labels = F.pad(self.labels, (0, 1), value=-100)[..., 1:].reshape(-1)
        valid = shift_labels != -100
        logits = self.lm_head(self.hidden.reshape(-1, 4)[valid]).float()
        loss = F.cross_entropy(logits, shift_labels[valid], reduction=reduction)
        if num_items is not None:
            loss = loss / num_items
        return loss

    def test_matches_reference_mean(self):
        actual = valid_token_ce_loss(self.hidden, self.lm_head, self.labels)
        expected = self._expected("mean")
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.isfinite(actual))

    def test_num_items_in_batch_sum_scaling(self):
        actual = valid_token_ce_loss(self.hidden, self.lm_head, self.labels, num_items_in_batch=6)
        expected = self._expected("sum", num_items=6)
        torch.testing.assert_close(actual, expected)
        tensor_num = torch.tensor(6)
        actual2 = valid_token_ce_loss(self.hidden, self.lm_head, self.labels, num_items_in_batch=tensor_num)
        torch.testing.assert_close(actual2, expected)

    def test_no_valid_labels_returns_none(self):
        labels = torch.full((2, 3), -100, dtype=torch.long)
        self.assertIsNone(valid_token_ce_loss(self.hidden, self.lm_head, labels))


if __name__ == "__main__":
    unittest.main()
