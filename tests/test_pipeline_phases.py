"""Unit tests for Phases 1-6 pipeline functions extracted from hybrid_plag_prototype.ipynb."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent.parent / "hybrid_plag_prototype.ipynb"


def _stub(name: str, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _load_notebook_namespace() -> dict:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    sys.modules.setdefault("fitz", _stub("fitz"))
    sys.modules.setdefault("pymupdf", _stub("pymupdf"))
    sys.modules.setdefault("torch", _stub("torch", cuda=_stub("cuda", is_available=lambda: False)))
    sys.modules.setdefault("numpy", _stub("numpy"))
    sys.modules.setdefault("pandas", _stub("pandas", DataFrame=object))
    sys.modules.setdefault("plotly", _stub("plotly"))
    sys.modules.setdefault("plotly.graph_objects", _stub("plotly.graph_objects", Figure=object))
    sys.modules.setdefault("plotly.subplots", _stub("plotly.subplots", make_subplots=lambda **k: None))

    ns: dict = {}
    # Load Cell 4 (PDFParser) without trailing singleton instantiation
    c4 = "".join(nb["cells"][3]["source"]).split("PDF_PARSER = PDFParser(")[0]
    exec(c4, ns)

    # Load Cell 7 (HybridPlagiarismEngine) without trailing singleton
    c7 = "".join(nb["cells"][6]["source"]).split("PLAG_ENGINE = HybridPlagiarismEngine(")[0]
    ns.update({
        "PlagConfig": object,
        "EmbeddingModelManager": object,
        "LocalCorpusManager": object,
        "LiveAcademicFetcher": object,
        "CrossEncoderRerankerManager": object,
    })
    exec(c7, ns)

    # Load Cell 8 (ReportGenerator) without trailing singleton
    c8 = "".join(nb["cells"][7]["source"]).split("REPORT_GEN = ReportGenerator(")[0]
    exec(c8, ns)
    return ns


NS = _load_notebook_namespace()


class _Cfg:
    enable_exact_layer = True
    enable_similarity_guard = True
    enable_reranker = False
    fingerprint_ngram_n = 6
    fingerprint_window_w = 4
    exact_hit_threshold = 0.12
    guard_min_lexical_overlap = 0.14
    guard_min_reranker_prob = 0.35
    guard_override_cosine = 0.90
    verbatim_ngram_containment = 0.60
    verbatim_char_ratio = 0.80
    light_edit_ngram_containment = 0.22
    light_edit_lexical_jaccard = 0.35
    calibrated_logreg = None


class TestPhase2FingerprintingAndSpans(unittest.TestCase):
    def test_winnowing_verbatim_vs_unrelated(self) -> None:
        src = (
            "Recurrent neural networks and long short term memory architectures have been "
            "widely adopted for sequence transduction and neural machine translation benchmarks."
        )
        same = "Preface text. " + src + " Concluding remark."
        unrelated = "Coastal sediment transport measurements were collected using acoustic sensors during tidal cycles."

        res_hit = NS["compute_exact_ngram_overlap"](same, src, n=6, w=4)
        self.assertGreater(res_hit["containment"], 0.5)
        self.assertTrue(res_hit["target_spans"])

        res_miss = NS["compute_exact_ngram_overlap"](unrelated, src, n=6, w=4)
        self.assertEqual(res_miss["containment"], 0.0)
        self.assertEqual(res_miss["target_spans"], [])

    def test_merge_char_spans(self) -> None:
        merged = NS["merge_char_spans"]([(10, 30), (34, 50), (90, 120), (100, 130)], max_gap=6)
        self.assertEqual(merged, [(10, 50), (90, 130)])


class TestPhase1CoverageAndGuard(unittest.TestCase):
    def test_coverage_excludes_quotes_and_respects_denominator(self) -> None:
        t1 = 'Authors stated "this exact quoted sentence has many words inside quotes" and then copied this unquoted copied clause.'
        q_start = t1.find('"')
        q_end = t1.rfind('"') + 1
        c_start = t1.find("and then copied")
        c_end = len(t1)

        cov = NS["compute_text_coverage_pct"](
            chunk_texts=[t1],
            chunk_spans=[[(c_start, c_end)]],
            excluded_spans_per_chunk=[[(q_start, q_end)]],
            excluded_reference_chars=500,
        )
        self.assertEqual(cov["excluded_quote_chars"], q_end - q_start)
        self.assertEqual(cov["excluded_reference_chars"], 500)
        self.assertEqual(cov["eligible_chars"], len(t1) - (q_end - q_start))
        self.assertGreater(cov["coverage_pct"], 0.0)
        self.assertLessEqual(cov["coverage_pct"], 100.0)

    def test_similarity_not_plagiarism_guard_and_span_classifier(self) -> None:
        eng = NS["HybridPlagiarismEngine"](_Cfg(), None, None, None, None)
        # Topically similar (high cosine=0.79) but low lexical overlap (0.04) and no exact hit -> guarded!
        self.assertFalse(eng._passes_similarity_guard(0.79, 0.0, 0.04, 0.0, False))
        # Valid paraphrase with lexical/aligned sentence support -> passes!
        self.assertTrue(eng._passes_similarity_guard(0.81, 0.0, 0.22, 0.0, True))

        s_verb = eng.classify_span_from_features(
            "Attention mechanisms allow sequence models to attend across all positions simultaneously.",
            "Attention mechanisms allow sequence models to attend across all positions simultaneously.",
            0.98, 0.95, 1.0,
        )
        s_para = eng.classify_span_from_features(
            "Self-attentional layers enable models to connect distant tokens in one step.",
            "Attention mechanisms allow sequence models to attend across all positions simultaneously.",
            0.84, 0.0, 0.15,
        )
        self.assertEqual(s_verb, "Verbatim")
        self.assertEqual(s_para, "Paraphrase")


class TestPhase5ParsingAndDocxTxt(unittest.TestCase):
    def test_ligatures_hyphenation_quotes_and_two_column_sort(self) -> None:
        cleaned = NS["clean_ligatures_and_hyphens"]("ef\ufb01cient multi-\ncolumn ﬂow")
        self.assertEqual(cleaned, "efficient multicolumn flow")

        quotes = NS["find_quote_spans"]('He wrote "this is a long verbatim quotation with enough words" in his paper.')
        self.assertEqual(len(quotes), 1)

        # Two-column layout: left col (x0=40..280) y=200,300; right col (x0=320..560) y=200,300
        blocks = [
            (320, 200, 560, 260, "Right 1"),
            (40, 200, 280, 260, "Left 1"),
            (320, 300, 560, 360, "Right 2"),
            (40, 300, 280, 360, "Left 2"),
        ]
        ordered, is_two_col = NS["sort_blocks_reading_order"](blocks, page_width=600)
        self.assertTrue(is_two_col)
        self.assertEqual([b[4] for b in ordered], ["Left 1", "Left 2", "Right 1", "Right 2"])

    def test_reference_matching_doi_arxiv_and_fuzzy(self) -> None:
        Ref = NS["ReferenceEntry"]
        r1 = Ref("1", "raw", "Attention Is All You Need", "attention is all you need", "Vaswani", "2017", doi="10.5555/123", arxiv_id="1706.03762")
        r2 = Ref("9", "raw", "Different string", "different string", "Vaswani", "2017", doi="10.5555/123")
        r3 = Ref("4", "raw", "Other", "other", "Vaswani", "2017", arxiv_id="1706.03762")
        self.assertTrue(NS["HybridPlagiarismEngine"]._references_match(r1, r2))
        self.assertTrue(NS["HybridPlagiarismEngine"]._references_match(r1, r3))

    def test_docx_and_txt_parsing(self) -> None:
        parser = NS["PDFParser"](min_paragraph_words=10)
        with tempfile.TemporaryDirectory() as tmp:
            txt_p = Path(tmp) / "sample.txt"
            txt_p.write_text(
                "Introduction\n\n"
                "This sample academic text file contains enough words to form a clean paragraph for parsing tests.\n\n"
                "References\n\n"
                "[1] Vaswani et al. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762",
                encoding="utf-8",
            )
            doc_txt = parser.parse_file(txt_p)
            self.assertEqual(doc_txt.file_format, "txt")
            self.assertEqual(len(doc_txt.chunks), 1)
            self.assertEqual(len(doc_txt.references), 1)
            self.assertEqual(doc_txt.references[0].arxiv_id, "1706.03762")

            # Minimal valid DOCX via OOXML zip
            docx_p = Path(tmp) / "sample.docx"
            xml_body = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                '<w:p><w:r><w:t>This Microsoft Word academic paragraph contains plenty of words to test DOCX ingestion cleanly.</w:t></w:r></w:p>'
                '</w:body></w:document>'
            )
            with zipfile.ZipFile(docx_p, "w") as zf:
                zf.writestr("word/document.xml", xml_body)
            doc_docx = parser.parse_file(docx_p)
            self.assertEqual(doc_docx.file_format, "docx")
            self.assertEqual(len(doc_docx.chunks), 1)

    def test_exact_span_html_rendering(self) -> None:
        rendered = NS["ReportGenerator"].render_exact_spans_html(
            "Clean prefix. Copied sentence here. Clean suffix.",
            [(14, 35, "Verbatim (0.98)")],
            "#fecaca",
        )
        self.assertIn("<mark", rendered)
        self.assertIn("Copied sentence here.", rendered)
        self.assertIn("Clean prefix.", rendered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
