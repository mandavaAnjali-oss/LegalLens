import unittest
from pathlib import Path

from app.legal_assistant import LegalRAGPipeline


class LegalRAGPipelineTests(unittest.TestCase):
    def test_pipeline_returns_citation_aware_answer(self) -> None:
        root = Path(__file__).resolve().parents[1]
        pipeline = LegalRAGPipeline(project_root=root, collection_name="test_legal_assistant")
        result = pipeline.answer_query(
            "What does Article 21 protect?",
            top_k=3,
            rerank_top_k=3,
        )
        self.assertIn("Article", result["answer"])
        self.assertTrue(result["citations"])


if __name__ == "__main__":
    unittest.main()
