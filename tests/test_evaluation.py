"""Unit tests for Phase 0 evaluation harness (evaluation.py)."""

from __future__ import annotations

import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evaluation as ev


class TestAttackGenerators(unittest.TestCase):
    def setUp(self) -> None:
        self.sample = (
            "We propose a novel method to improve sequence model performance using large datasets. "
            "Our experiments show that this approach achieves significant accuracy gains on translation tasks. "
            "However, training efficiency remains an important problem for small laboratories."
        )

    def test_split_sentences_preserves_abbreviations(self) -> None:
        txt = "Methods (e.g. LSTM, GRU) improved results in Fig. 2. However, training remains costly."
        sents = ev.split_sentences(txt)
        self.assertEqual(len(sents), 2)
        self.assertIn("Fig. 2.", sents[0])

    def test_light_edit_modifies_text(self) -> None:
        edited = ev.generate_light_edit(self.sample, random.Random(7), swap_prob=1.0)
        self.assertNotEqual(edited, self.sample)
        self.assertGreater(len(edited.split()), 20)

    def test_rule_based_paraphrase_modifies_text(self) -> None:
        para = ev.generate_rule_based_paraphrase(self.sample, random.Random(7))
        self.assertNotEqual(para, self.sample)
        self.assertGreater(len(para.split()), 20)

    def test_insert_span_with_offset_standalone_and_buried(self) -> None:
        paras = [
            "First original paragraph discussing coastal erosion measurements. Tide gauges recorded steady changes.",
            "Second original paragraph describing sediment sampling across four stations. Salinity remained stable.",
        ]
        inj = "Copied sentence from source paper about attention layers."
        full_s, a, b = ev.insert_span_with_offset(paras, 1, inj, bury_inside_paragraph=False)
        self.assertEqual(full_s[a:b], inj)

        full_b, ba, bb = ev.insert_span_with_offset(paras, 0, inj, bury_inside_paragraph=True)
        self.assertEqual(full_b[ba:bb], inj)
        self.assertIn("First original", full_b[:ba])
        self.assertIn("Tide gauges", full_b[bb:])


class TestSyntheticBenchmarkAndOffsets(unittest.TestCase):
    def _make_papers(self, prefix: str, n: int) -> list:
        papers = []
        for i in range(n):
            paras = [
                f"Paper {prefix} {i} introduces an empirical study on phenomenon {prefix}_{i}_alpha with extensive measurements. "
                f"Detailed observations across multiple trials confirm consistent behavior under controlled conditions for group {i}.",
                f"We propose a method to evaluate model performance for {prefix}_{i}_beta using large training datasets. "
                f"Our experiments show that this approach achieves significant accuracy gains compared to earlier baselines in domain {i}.",
                f"Discussion of {prefix}_{i}_gamma focuses on stability and variance reduction across repeated simulations. "
                f"However, computational cost remains an important problem when scaling to larger parameter regimes.",
                f"Conclusion for {prefix}_{i}: findings demonstrate reliable convergence and motivate further study of {prefix}_{i}_delta. "
                f"Therefore, future work will extend the analysis to heterogeneous real-world benchmarks.",
            ]
            papers.append({
                "paper_id": f"{prefix}:{i}",
                "title": f"{prefix.upper()} Paper {i}",
                "paragraphs": paras,
                "references": [f"[1] Author {i} (2022). Work {i}. Venue."],
            })
        return papers

    def test_build_benchmark_exact_gt_offsets_and_roundtrip(self) -> None:
        sources = self._make_papers("src", 6)
        clean = self._make_papers("cln", 6)
        cfg = ev.BenchmarkConfig(
            docs_per_attack=2,
            passages_per_doc=2,
            use_neural_paraphraser=False,
            random_seed=123,
        )
        ds = ev.build_synthetic_benchmark_from_papers(sources, clean, cfg)
        self.assertEqual(len(ds.documents), 6 + 4 * 2)

        for doc in ds.documents:
            if not doc.is_suspicious:
                self.assertEqual(doc.attack_type, "clean")
                self.assertEqual(doc.gt_spans, [])
            else:
                self.assertEqual(len(doc.gt_spans), 2)
                for sp in doc.gt_spans:
                    # Exact char-offset invariant
                    self.assertEqual(doc.text[sp.target_start:sp.target_end], sp.target_text)
                    self.assertGreater(sp.target_end, sp.target_start)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ground_truth.json"
            ds.save(p)
            ds2 = ev.BenchmarkDataset.load(p)
            self.assertEqual(len(ds2.documents), len(ds.documents))
            self.assertEqual(ds2.metadata["paraphrase_backend"], ds.metadata["paraphrase_backend"])


class TestMetricsAndPlagDet(unittest.TestCase):
    def test_pan_plagdet_perfect_match(self) -> None:
        gt = {"d1": [ev.GroundTruthSpan("d1", "verbatim", "s1", 10, 110)]}
        pr = {"d1": [ev.PredictedSpan("d1", 10, 110, score=0.95)]}
        m = ev.compute_pan_plagdet(gt, pr)
        self.assertAlmostEqual(m["char_precision"], 1.0)
        self.assertAlmostEqual(m["char_recall"], 1.0)
        self.assertAlmostEqual(m["granularity"], 1.0)
        self.assertAlmostEqual(m["plagdet"], 1.0)

    def test_pan_plagdet_penalizes_fragmentation(self) -> None:
        gt = {"d1": [ev.GroundTruthSpan("d1", "verbatim", "s1", 0, 100)]}
        # 3 fragmented detections covering same 100 chars -> granularity=3, log2(4)=2 -> PlagDet=0.5
        pr = {
            "d1": [
                ev.PredictedSpan("d1", 0, 30),
                ev.PredictedSpan("d1", 31, 65),
                ev.PredictedSpan("d1", 66, 100),
            ]
        }
        m = ev.compute_pan_plagdet(gt, pr)
        self.assertAlmostEqual(m["granularity"], 3.0)
        expected = m["char_f1"] / math.log2(1.0 + 3.0)
        self.assertAlmostEqual(m["plagdet"], round(expected, 4), places=3)

    def test_chunk_overlap_handles_buried_copy(self) -> None:
        # 20-char copied sentence inside 400-char chunk (5% of chunk, 100% of GT span!)
        gt = [ev.GroundTruthSpan("d1", "buried_copy", "s1", 100, 120)]
        self.assertTrue(ev.chunk_is_ground_truth_positive((0, 400), gt, min_overlap_ratio=0.25))

    def test_evaluate_predictions_and_compare_table(self) -> None:
        chunks = [
            {"doc_id": "v1", "attack_type": "verbatim", "label": 1, "predicted": 1, "score": 0.92},
            {"doc_id": "v1", "attack_type": "verbatim", "label": 0, "predicted": 0, "score": 0.30},
            {"doc_id": "c1", "attack_type": "clean", "label": 0, "predicted": 1, "score": 0.68},
            {"doc_id": "c2", "attack_type": "clean", "label": 0, "predicted": 0, "score": 0.25},
        ]
        docs = [
            {"doc_id": "v1", "attack_type": "verbatim", "flagged_chunks": 1},
            {"doc_id": "c1", "attack_type": "clean", "flagged_chunks": 1},
            {"doc_id": "c2", "attack_type": "clean", "flagged_chunks": 0},
        ]
        gt = {"v1": [ev.GroundTruthSpan("v1", "verbatim", "s1", 0, 50)]}
        pr = {"v1": [ev.PredictedSpan("v1", 0, 50, score=0.92)], "c1": [ev.PredictedSpan("c1", 0, 40, score=0.68)]}

        m = ev.evaluate_predictions(chunks, docs, gt, pr)
        self.assertAlmostEqual(m["overall"]["precision"], 0.5)
        self.assertAlmostEqual(m["overall"]["recall"], 1.0)
        self.assertAlmostEqual(m["overall"]["clean_doc_fpr"], 0.5)
        self.assertAlmostEqual(m["per_attack"]["verbatim"]["f1"], 1.0)

        tbl = ev.compare_metrics_table(m, m)
        self.assertIn("+0.0000", tbl)

    def test_calibration_from_features(self) -> None:
        rows = [
            {"label": 1, "cosine_sim": 0.88, "reranker_score": 0.91, "exact_score": 0.8, "lexical_overlap": 0.75},
            {"label": 1, "cosine_sim": 0.82, "reranker_score": 0.85, "exact_score": 0.5, "lexical_overlap": 0.55},
            {"label": 1, "cosine_sim": 0.79, "reranker_score": 0.80, "exact_score": 0.1, "lexical_overlap": 0.30},
            {"label": 1, "cosine_sim": 0.85, "reranker_score": 0.87, "exact_score": 0.7, "lexical_overlap": 0.65},
            {"label": 0, "cosine_sim": 0.42, "reranker_score": 0.12, "exact_score": 0.0, "lexical_overlap": 0.08},
            {"label": 0, "cosine_sim": 0.55, "reranker_score": 0.22, "exact_score": 0.0, "lexical_overlap": 0.12},
            {"label": 0, "cosine_sim": 0.38, "reranker_score": 0.09, "exact_score": 0.0, "lexical_overlap": 0.05},
            {"label": 0, "cosine_sim": 0.61, "reranker_score": 0.18, "exact_score": 0.0, "lexical_overlap": 0.10},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cal = ev.calibrate_thresholds_from_features(rows, Path(tmp) / "cal.json")
            self.assertIn("cosine_only_best_threshold", cal)
            self.assertIn("logreg", cal)
            self.assertGreater(cal["cosine_only_pr_auc"], 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
