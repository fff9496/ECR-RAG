import unittest

from demo import synthetic_corpus
from ecr_rag import ECRRAGConfig, ECRRAGPipeline, PipelineInput
from ecr_rag.scoring import minmax, question_gate


class ECRRAGPipelineTest(unittest.TestCase):
    def setUp(self):
        self.config = ECRRAGConfig()
        self.pipeline = ECRRAGPipeline(config=self.config)
        self.request = PipelineInput(
            question="What color is the cup beside the laptop?",
            image_context="A desk workspace with a laptop and two containers.",
            task="mmqa",
        )

    def test_paper_settings(self):
        self.assertEqual(self.config.box_threshold, 0.10)
        self.assertEqual(self.config.text_threshold, 0.10)
        self.assertEqual(self.config.max_regions, 2)
        self.assertEqual(self.config.candidate_pool_size, 5)
        self.assertEqual(self.config.final_evidence_size, 3)

    def test_relation_gate_precedes_attribute_gate(self):
        kind, weights = question_gate("Where is the cup?", self.config)
        self.assertEqual(kind, "relation_verification")
        self.assertEqual(weights, (0.60, 0.40))
        kind, weights = question_gate("What color is the cup?", self.config)
        self.assertEqual(kind, "attribute_count")
        self.assertEqual(weights, (0.30, 0.70))

    def test_end_to_end_without_assets(self):
        result = self.pipeline.run(self.request, synthetic_corpus())
        self.assertEqual(result.anchor.entity.lower(), "cup")
        self.assertEqual(len(result.regions), 2)
        self.assertEqual(len(result.candidates), 5)
        self.assertEqual(len(result.selected), 3)
        self.assertEqual(result.answer, "red")
        self.assertTrue(any(row.wrong_entity_penalty >= 0 for row in result.reranked))

    def test_constant_minmax_is_zero(self):
        self.assertEqual(minmax([2.0, 2.0, 2.0]), [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()

