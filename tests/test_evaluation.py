from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from src import evaluation


class RetrievalEvaluationTests(unittest.TestCase):
    def test_evaluate_retrieval_reports_matches_misses_and_missing_results(self) -> None:
        cases = (
            ("matching question", "Matching answer"),
            ("mismatching question", "Expected phrase"),
            ("unanswerable question", None),
        )
        search_results = [
            [Document(page_content="A MATCHING answer is available.")],
            [Document(page_content="An unrelated result.")],
            [],
        ]
        output = StringIO()

        with (
            patch.object(evaluation, "EVALUATION_CASES", cases),
            patch.object(evaluation, "search_faqs", side_effect=search_results) as search_faqs,
            redirect_stdout(output),
        ):
            result = evaluation.evaluate_retrieval(k=2)

        self.assertEqual(result, (2, 3))
        self.assertIn("PASS: matching question", output.getvalue())
        self.assertIn("FAIL: mismatching question", output.getvalue())
        self.assertIn("PASS: unanswerable question", output.getvalue())
        self.assertIn("Retrieved: An unrelated result.", output.getvalue())
        self.assertEqual(search_faqs.call_count, 3)

    def test_evaluate_retrieval_rejects_nonpositive_k(self) -> None:
        with patch.object(evaluation, "search_faqs") as search_faqs:
            with self.assertRaisesRegex(ValueError, "k must be at least 1"):
                evaluation.evaluate_retrieval(k=0)

        search_faqs.assert_not_called()


if __name__ == "__main__":
    unittest.main()
