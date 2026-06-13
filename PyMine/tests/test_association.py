"""Pure-Python unittest coverage for pymine.association (Apriori)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pymine.association import Apriori
from pymine.exceptions import NotFittedError, InvalidParameterError


class TestApriori(unittest.TestCase):
    def setUp(self):
        self.transactions = [
            ["milk", "bread"],
            ["milk", "bread", "butter"],
            ["milk", "bread"],
            ["bread", "butter"],
            ["milk", "bread", "butter"],
        ]
        self.model = Apriori()
        self.model.fit(self.transactions, min_support=0.5)

    def test_frequent_itemsets_found(self):
        self.assertIn(("bread",), self.model.frequent_itemsets)
        self.assertIn(("milk",), self.model.frequent_itemsets)

    def test_rules_generated(self):
        rules = self.model.generate_rules(min_confidence=0.7)
        self.assertTrue(len(rules) > 0)
        self.assertTrue(any(r["consequent"] == ("bread",) for r in rules))

    def test_explain_frequent(self):
        out = self.model.explain(("bread",))
        self.assertIn("frequent", out)

    def test_explain_not_frequent(self):
        self.assertIn("not frequent", self.model.explain(("eggs",)))

    def test_what_if_keys(self):
        result = self.model.what_if(["milk"], "bread")
        for key in ("original_transaction", "modified_transaction",
                    "newly_triggered_rules"):
            self.assertIn(key, result)


class TestAprioriValidation(unittest.TestCase):
    def test_rules_before_fit(self):
        with self.assertRaises(NotFittedError):
            Apriori().generate_rules()

    def test_bad_min_support(self):
        with self.assertRaises(InvalidParameterError):
            Apriori().fit([["a"]], min_support=1.5)

    def test_bad_min_confidence(self):
        model = Apriori()
        model.fit([["a", "b"], ["a", "b"]], min_support=0.5)
        with self.assertRaises(InvalidParameterError):
            model.generate_rules(min_confidence=2.0)


if __name__ == "__main__":
    unittest.main()
