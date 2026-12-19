"""Standalone Local Gradio App for Hybrid Academic Plagiarism Detector.

Generated from hybrid_plag_prototype.ipynb (Cells 3-8, 10) for local 6GB+ GPU deployment.
Run: python app.py
"""


# =============================================================================
# CELL 3: Configuration, Calibration Loader & Sequential GPU Model Managers
# =============================================================================
from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class PlagConfig:
    """Central configuration for all phases (0-6) of the Hybrid Plagiarism Detector.

    Thresholds marked 'pending Colab calibration' are conservative starting values
    meant to be overwritten by calibrated_thresholds.json from Phase 0/1 benchmarking.
    """

    # --- Model & GPU memory budget (embedder <= ~3.5 GB peak FP16) ---
    model_name: str = "BAAI/bge-m3"
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    use_fp16: bool = True
    batch_size: int = 16
    reranker_batch_size: int = 16
    max_seq_length: int = 512
    reranker_max_length: int = 512
    sequential_model_swapping: bool = False  # unload embedder before loading reranker

    # --- Phase switches (allow clean per-phase ablation benchmarking) ---
    enable_coverage_scoring: bool = True       # Phase 1: char-coverage % instead of sum(sim)/N
    enable_source_tied_citations: bool = True  # Phase 1: citation modifies risk only for matched sources
    enable_similarity_guard: bool = True       # Phase 1: suppress topically similar, non-aligned hits
    enable_exact_layer: bool = True            # Phase 2: word n-gram winnowing fingerprints
    enable_sentence_alignment: bool = True     # Phase 2: sentence-level span detection & merging
    enable_reranker: bool = True               # Phase 3: Stage 2 cross-encoder re-ranking
    enable_extended_sources: bool = True       # Phase 4: CORE, Crossref, Europe PMC + section queries
    enable_crossref_ref_lookup: bool = True    # Phase 5: resolve DOI/arXiv refs via Crossref API

    # --- Exclusion rules (Phase 1) ---
    exclude_references: bool = True
    exclude_quoted_text: bool = True
    exclude_cited_text: bool = False           # optional UI toggle

    # --- Detection thresholds (ALL pending Colab calibration via Phase 0/1 benchmark) ---
    default_threshold: float = 0.65            # pending Colab calibration (cosine baseline)
    high_risk_threshold: float = 0.78          # pending Colab calibration
    moderate_risk_threshold: float = 0.65      # pending Colab calibration
    sentence_sim_threshold: float = 0.72       # pending Colab calibration (sentence alignment)
    reranker_accept_threshold: float = 0.45    # pending Colab calibration (sigmoid reranker prob)
    calibrated_prob_threshold: float = 0.50    # pending Colab calibration (logreg fused prob)

    # --- Hybrid fusion & "similarity != plagiarism" guard (pending Colab calibration) ---
    semantic_weight: float = 0.70              # pending Colab calibration
    citation_weight: float = 0.30              # pending Colab calibration
    # Guard: high cosine alone without lexical/exact/reranker support is downgraded to 'related'
    guard_min_lexical_overlap: float = 0.14    # pending Colab calibration (content-word Jaccard)
    guard_min_exact_overlap: float = 0.08      # pending Colab calibration (winnowed fingerprint containment)
    guard_min_reranker_prob: float = 0.35      # pending Colab calibration (when reranker enabled)
    guard_override_cosine: float = 0.90        # pending Colab calibration (near-identical semantic copy)

    # --- Span classification thresholds (measured features; pending Colab calibration) ---
    verbatim_ngram_containment: float = 0.60   # >= 60% matched n-grams -> Verbatim
    verbatim_char_ratio: float = 0.80          # >= 80% sequence ratio -> Verbatim
    light_edit_ngram_containment: float = 0.22 # >= 22% matched n-grams -> Light-edit
    light_edit_lexical_jaccard: float = 0.35   # >= 35% content-word Jaccard -> Light-edit

    # --- Exact fingerprinting layer (Phase 2: word n-gram winnowing) ---
    fingerprint_ngram_n: int = 6               # 6-word shingles (spec recommends n ~ 5-8)
    fingerprint_window_w: int = 4              # winnowing window size
    min_exact_match_words: int = 6             # ignore isolated short coincidences
    exact_hit_threshold: float = 0.12          # min fingerprint containment to flag verbatim candidate

    # --- Two-stage retrieval (Phase 3) ---
    stage1_top_k: int = 60                     # bi-encoder top-K candidates across local + web
    stage2_rerank_top_m: int = 24              # top-M pairs per query sent to cross-encoder

    # --- Parsing & chunking (Phase 4 & 5) ---
    min_paragraph_words: int = 35
    abstract_min_words: int = 18
    max_chunk_words: int = 220
    chunk_overlap_words: int = 35
    max_target_chunks: Optional[int] = None    # Phase 4: None = process whole document (no silent truncation)
    warn_target_chunk_count: int = 300         # warn user about runtime if exceeded

    # --- Storage directories ---
    chroma_persist_dir: str = "./chroma_plag_corpus"
    chroma_collection_name: str = "local_reference_corpus"
    output_dir: str = "./plag_reports"
    oa_pdf_cache_dir: str = "./oa_pdf_cache"
    api_cache_dir: str = "./api_response_cache"
    calibration_file: str = "./calibrated_thresholds.json"

    # --- Live academic search & caching (Phase 4: broadened coverage) ---
    max_arxiv_results: int = 8
    max_s2_results: int = 8
    max_openalex_results: int = 8
    max_core_results: int = 6
    max_crossref_results: int = 6
    max_europepmc_results: int = 6
    max_s2_ref_enrich: int = 6
    max_oa_ref_enrich: int = 5
    max_crossref_ref_resolve: int = 20         # max DOI lookups per document during ref parsing
    max_oa_pdfs_to_download: int = 24          # Phase 4: raised from 4 -> configurable default 24
    oa_download_time_budget_sec: int = 90      # stop downloading new PDFs gracefully after time budget
    max_oa_pdf_mb: int = 15
    max_oa_chunks_per_paper: int = 60
    max_section_queries: int = 4               # rare n-gram queries across distinct sections
    api_cache_ttl_hours: int = 24
    http_timeout: int = 20
    max_retries: int = 3
    local_top_k: int = 8
    core_api_key: str = ""                     # optional; public tier works without key (lower rate limit)
    user_agent: str = (
        "HybridPlagDetector-AcademicPrototype/2.0 "
        "(mailto:hybrid-plag-demo@academic-prototype.org)"
    )

    # Optional calibrated logistic regression weights loaded from calibrated_thresholds.json
    calibrated_logreg: Optional[Dict] = None

    def ensure_dirs(self) -> None:
        for directory in (
            self.chroma_persist_dir,
            self.output_dir,
            self.oa_pdf_cache_dir,
            self.api_cache_dir,
        ):
            Path(directory).mkdir(parents=True, exist_ok=True)


def load_calibrated_thresholds(config: PlagConfig, path: Optional[str] = None) -> bool:
    """Apply calibrated thresholds from calibrated_thresholds.json if available."""
    cal_path = Path(path or config.calibration_file)
    if not cal_path.exists():
        return False
    try:
        data = json.loads(cal_path.read_text(encoding="utf-8"))
        if "cosine_only_best_threshold" in data:
            thr = float(data["cosine_only_best_threshold"])
            if 0.30 <= thr <= 0.95:
                config.default_threshold = thr
                config.moderate_risk_threshold = thr
                config.high_risk_threshold = min(0.95, max(thr + 0.08, 0.78))
        if isinstance(data.get("logreg"), dict) and data["logreg"].get("coefs"):
            config.calibrated_logreg = data["logreg"]
            if "best_prob_threshold" in data["logreg"]:
                config.calibrated_prob_threshold = float(data["logreg"]["best_prob_threshold"])
        print(f"Loaded calibrated thresholds from {cal_path}")
        return True
    except Exception as exc:
        print(f"[WARN] Failed loading calibration file '{cal_path}': {exc}")
        return False


CONFIG = PlagConfig()
CONFIG.ensure_dirs()
load_calibrated_thresholds(CONFIG)


def clear_gpu_cache() -> None:
    """Release unused Python objects and cached CUDA memory."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def get_vram_stats() -> Dict[str, float]:
    """Return GPU VRAM statistics in gigabytes (zeros when on CPU)."""
    if not torch.cuda.is_available():
        return {
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "peak_gb": 0.0,
            "free_gb": 0.0,
            "total_gb": 0.0,
        }
    idx = torch.cuda.current_device()
    free_b, total_b = torch.cuda.mem_get_info(idx)
    gib = float(1024 ** 3)
    return {
        "allocated_gb": torch.cuda.memory_allocated(idx) / gib,
        "reserved_gb": torch.cuda.memory_reserved(idx) / gib,
        "peak_gb": torch.cuda.max_memory_allocated(idx) / gib,
        "free_gb": free_b / gib,
        "total_gb": total_b / gib,
    }


def format_vram_report(prefix: str = "VRAM") -> str:
    if not torch.cuda.is_available():
        return f"{prefix}: CPU mode (no CUDA GPU)"
    s = get_vram_stats()
    return (
        f"{prefix}: alloc={s['allocated_gb']:.2f} GB | "
        f"reserved={s['reserved_gb']:.2f} GB | "
        f"peak={s['peak_gb']:.2f} GB / {s['total_gb']:.2f} GB"
    )


class EmbeddingModelManager:
    """Manages BAAI/bge-m3 loading in FP16 with unload() for sequential GPU swapping."""

    def __init__(self, config: PlagConfig) -> None:
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if (self.device == "cuda" and config.use_fp16) else torch.float32
        self.model = None
        self.loaded_precision: str = "FP16" if self.dtype == torch.float16 else "FP32"

    def load(self):
        if self.model is not None:
            return self.model
        from sentence_transformers import SentenceTransformer

        if torch.cuda.is_available():
            clear_gpu_cache()
            torch.cuda.reset_peak_memory_stats()

        print(f"Loading embedder '{self.config.model_name}' on {self.device.upper()} ({self.loaded_precision})...")
        if self.dtype == torch.float16:
            load_attempts = [
                {"device": self.device, "model_kwargs": {"torch_dtype": torch.float16}},
                {"device": self.device, "model_kwargs": {"dtype": torch.float16}},
                {"device": self.device},
            ]
        else:
            load_attempts = [{"device": self.device}]

        last_err: Optional[Exception] = None
        for kwargs in load_attempts:
            try:
                model = SentenceTransformer(self.config.model_name, **kwargs)
                if self.dtype == torch.float16 and self.device == "cuda":
                    model = model.half()
                model.max_seq_length = self.config.max_seq_length
                model.eval()
                self.model = model
                break
            except TypeError as exc:
                last_err = exc
                continue
            except Exception as exc:
                last_err = exc
                clear_gpu_cache()
                continue

        if self.model is None:
            raise RuntimeError(f"Failed to load {self.config.model_name}: {last_err}")

        print(f"Embedder ready! {format_vram_report('Post-Load VRAM')}")
        return self.model

    def unload(self) -> None:
        """Unload embedder from GPU VRAM before loading cross-encoder reranker."""
        if self.model is not None:
            try:
                self.model.to("cpu")
            except Exception:
                pass
            self.model = None
        clear_gpu_cache()

    def encode(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
        normalize: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode texts in batches under torch.no_grad() and return L2-normalized float32 numpy array."""
        model = self.load()
        cleaned = [t.strip() if isinstance(t, str) and t.strip() else " " for t in texts]
        if not cleaned:
            return np.zeros((0, 1024), dtype=np.float32)

        bs = int(batch_size or self.config.batch_size)
        embeddings_chunks: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(cleaned), bs):
                batch = cleaned[start : start + bs]
                emb = model.encode(
                    batch,
                    batch_size=len(batch),
                    normalize_embeddings=normalize,
                    convert_to_numpy=True,
                    show_progress_bar=show_progress_bar,
                )
                emb = np.asarray(emb, dtype=np.float32)
                emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
                if normalize:
                    norms = np.linalg.norm(emb, axis=1, keepdims=True)
                    emb = emb / np.maximum(norms, 1e-12)
                embeddings_chunks.append(emb)

        return np.vstack(embeddings_chunks).astype(np.float32)


class CrossEncoderRerankerManager:
    """Phase 3: Sequential FP16 cross-encoder re-ranker (BAAI/bge-reranker-v2-m3)."""

    def __init__(self, config: PlagConfig) -> None:
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if (self.device == "cuda" and config.use_fp16) else torch.float32
        self._tokenizer = None
        self._model = None
        self.available: bool = True

    def load(self) -> bool:
        if not self.config.enable_reranker:
            return False
        if self._model is not None:
            return True
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            print(f"Loading reranker '{self.config.reranker_model_name}' on {self.device.upper()}...")
            tok = AutoTokenizer.from_pretrained(self.config.reranker_model_name)
            kwargs = {"torch_dtype": self.dtype} if self.device == "cuda" else {}
            try:
                mdl = AutoModelForSequenceClassification.from_pretrained(
                    self.config.reranker_model_name, **kwargs
                )
            except TypeError:
                mdl = AutoModelForSequenceClassification.from_pretrained(self.config.reranker_model_name)
            if self.device == "cuda" and self.dtype == torch.float16:
                mdl = mdl.half()
            mdl = mdl.to(self.device)
            mdl.eval()
            self._tokenizer = tok
            self._model = mdl
            print(f"Reranker ready! {format_vram_report('Reranker VRAM')}")
            return True
        except Exception as exc:
            print(f"[WARN] Cross-encoder reranker unavailable ({exc}); continuing with Stage 1 scores only.")
            self.available = False
            return False

    def score_pairs(self, pairs: Sequence[Tuple[str, str]], batch_size: Optional[int] = None) -> List[float]:
        """Return sigmoid-calibrated [0, 1] relevance probabilities for (query, passage) pairs."""
        if not pairs:
            return []
        if not self.load() or self._model is None or self._tokenizer is None:
            return [0.0] * len(pairs)

        bs = int(batch_size or self.config.reranker_batch_size)
        scores: List[float] = []
        with torch.no_grad():
            for start in range(0, len(pairs), bs):
                batch = pairs[start : start + bs]
                qs = [p[0] for p in batch]
                ds = [p[1] for p in batch]
                enc = self._tokenizer(
                    qs,
                    ds,
                    padding=True,
                    truncation=True,
                    max_length=self.config.reranker_max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self._model(**enc).logits.squeeze(-1).float()
                if logits.ndim == 0:
                    logits = logits.unsqueeze(0)
                probs = torch.sigmoid(logits).cpu().numpy().tolist()
                scores.extend(float(max(0.0, min(1.0, p))) for p in probs)
        return scores

    def unload(self) -> None:
        """Unload cross-encoder from GPU VRAM immediately after Stage 2."""
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
            self._model = None
        self._tokenizer = None
        clear_gpu_cache()


MODEL_MANAGER = EmbeddingModelManager(CONFIG)
RERANKER_MANAGER = CrossEncoderRerankerManager(CONFIG)
MODEL_MANAGER.load()

# =============================================================================
# CELL 4: PDFParser — Layout-Aware PDF, DOCX & TXT + Ref Resolution + Quotes
# =============================================================================
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore

STOPWORDS_EN = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "using", "based", "via", "into", "over", "under", "toward",
    "towards", "study", "analysis", "approach", "method", "paper", "results",
}

LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
    "\u00ad": "",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
}


def clean_ligatures_and_hyphens(text: str) -> str:
    """Expand common PDF ligatures and rejoin line-broken hyphenated words."""
    if not text:
        return ""
    for src, dst in LIGATURE_MAP.items():
        if src in text:
            text = text.replace(src, dst)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"([A-Za-z])-\s*\r?\n\s*([A-Za-z])", r"\1\2", text)
    return text


def normalize_text_for_matching(text: str) -> str:
    if not text:
        return ""
    norm = clean_ligatures_and_hyphens(text).lower()
    norm = re.sub(r"[^a-z0-9\s]+", " ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def tokenize_content_words(text: str, min_len: int = 2) -> List[str]:
    norm = normalize_text_for_matching(text)
    return [t for t in norm.split() if len(t) >= min_len and t not in STOPWORDS_EN]


def split_sentences_with_offsets(text: str) -> List[Tuple[str, int, int]]:
    """Split text into sentences returning (sentence_text, start_char, end_char)."""
    if not text or not text.strip():
        return []
    # Protect common abbreviations without changing string length
    abbrev_re = re.compile(
        r"\b(e\.g|i\.e|et al|Fig|Figs|Eq|Eqs|Sec|Vol|No|Dr|Prof|vs|cf|al|approx)\.",
        re.IGNORECASE,
    )
    masked = list(text)
    for m in abbrev_re.finditer(text):
        masked[m.end() - 1] = "\u0007"
    masked_s = "".join(masked)

    spans: List[Tuple[str, int, int]] = []
    start = 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", masked_s):
        seg = text[start : m.start()].strip()
        if seg:
            local_s = text.find(seg, start)
            spans.append((seg, local_s, local_s + len(seg)))
        start = m.end()
    tail = text[start:].strip()
    if tail:
        local_s = text.find(tail, start)
        spans.append((tail, local_s, local_s + len(tail)))
    return spans


def find_quote_spans(text: str, min_quote_words: int = 5) -> List[Tuple[int, int]]:
    """Detect direct quotations inside double quotes (straight or curly) for exclusion."""
    if not text:
        return []
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(r'"([^"]{15,1200})"', text):
        if len(m.group(1).split()) >= min_quote_words:
            spans.append((m.start(), m.end()))
    for m in re.finditer(r"\u201c([^\u201d]{15,1200})\u201d", text):
        if len(m.group(1).split()) >= min_quote_words:
            spans.append((m.start(), m.end()))
    return spans


def sort_blocks_reading_order(
    blocks: List[Tuple[float, float, float, float, str]],
    page_width: float,
) -> Tuple[List[Tuple[float, float, float, float, str]], bool]:
    """Layout-aware sorting for single- and two-column academic PDF pages.

    Returns (sorted_blocks, is_two_column).
    """
    if len(blocks) < 4 or page_width <= 0:
        return sorted(blocks, key=lambda b: (round(b[1], 1), b[0])), False

    mid = page_width * 0.50
    gutter_lo = page_width * 0.42
    gutter_hi = page_width * 0.58

    left_col = []
    right_col = []
    spanning = []

    for b in blocks:
        x0, y0, x1, y1, _ = b
        width = x1 - x0
        if width > page_width * 0.62 or (x0 < gutter_lo and x1 > gutter_hi):
            spanning.append(b)
        elif x1 <= gutter_hi and (x0 + x1) * 0.5 < mid:
            left_col.append(b)
        elif x0 >= gutter_lo and (x0 + x1) * 0.5 >= mid:
            right_col.append(b)
        else:
            spanning.append(b)

    is_two_col = len(left_col) >= 2 and len(right_col) >= 2
    if not is_two_col:
        return sorted(blocks, key=lambda b: (round(b[1], 1), b[0])), False

    # Place full-width top headers/title/abstract first (above first column block),
    # then complete left column top->bottom, right column top->bottom, then full-width footers/tables.
    col_min_y = min(b[1] for b in left_col + right_col)
    col_max_y = max(b[3] for b in left_col + right_col)
    top_span = sorted([b for b in spanning if b[1] <= col_min_y + 15], key=lambda b: (b[1], b[0]))
    mid_span = sorted([b for b in spanning if col_min_y + 15 < b[1] < col_max_y - 10], key=lambda b: (b[1], b[0]))
    bot_span = sorted([b for b in spanning if b[1] >= col_max_y - 10], key=lambda b: (b[1], b[0]))

    ordered = (
        top_span
        + sorted(left_col, key=lambda b: (b[1], b[0]))
        + sorted(right_col, key=lambda b: (b[1], b[0]))
        + mid_span
        + bot_span
    )
    return ordered, True


@dataclass
class TextChunk:
    """A clean paragraph-sized text unit extracted from a document."""
    chunk_id: str
    text: str
    page_num: int
    section: str
    word_count: int
    citations: List[str] = field(default_factory=list)
    normalized_citations: List[str] = field(default_factory=list)
    quoted_spans: List[Tuple[int, int]] = field(default_factory=list)
    has_citation: bool = False
    char_start: int = 0
    char_end: int = 0

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ReferenceEntry:
    """A single normalized entry parsed from a References / Bibliography section."""
    ref_id: str
    raw_text: str
    title: str
    normalized_title: str
    authors: str
    year: str
    doi: str = ""
    arxiv_id: str = ""
    resolved_via: str = "regex"  # "regex" | "crossref"
    confidence: float = 0.5

    def canonical_key(self) -> str:
        if self.doi:
            return f"doi:{self.doi.lower()}"
        if self.arxiv_id:
            return f"arxiv:{self.arxiv_id.lower()}"
        first_author = ""
        if self.authors:
            m = re.search(r"[A-Za-z]{2,}", self.authors)
            if m:
                first_author = m.group(0).lower()
        title_tokens = tokenize_content_words(self.title)[:5]
        if first_author and self.year:
            return f"ay:{first_author}_{self.year}"
        if title_tokens:
            return f"tt:{'_'.join(title_tokens)}"
        return f"id:{self.ref_id}"

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ReferenceEntry":
        return cls(
            ref_id=str(data.get("ref_id", "")),
            raw_text=str(data.get("raw_text", "")),
            title=str(data.get("title", "")),
            normalized_title=str(data.get("normalized_title", "")),
            authors=str(data.get("authors", "")),
            year=str(data.get("year", "")),
            doi=str(data.get("doi", "")),
            arxiv_id=str(data.get("arxiv_id", "")),
            resolved_via=str(data.get("resolved_via", "regex")),
            confidence=float(data.get("confidence", 0.5)),
        )


@dataclass
class ParsedDocument:
    """Structured representation of a parsed academic PDF, DOCX, or TXT document."""
    filename: str
    title: str
    abstract: str
    authors: str
    full_text: str
    page_count: int
    chunks: List[TextChunk] = field(default_factory=list)
    references: List[ReferenceEntry] = field(default_factory=list)
    in_text_citations: List[Dict] = field(default_factory=list)
    citation_sequence: List[str] = field(default_factory=list)
    citation_style: str = "none"
    warnings: List[str] = field(default_factory=list)
    # Phase 4 & 5 metadata
    file_format: str = "pdf"
    two_column_pages: int = 0
    excluded_reference_chars: int = 0
    excluded_quote_chars: int = 0
    reference_parse_confidence: float = 0.0
    truncated: bool = False
    original_chunk_count: int = 0


class PDFParser:
    """Layout-aware parser supporting PDF (single & two-column), DOCX, and TXT."""

    REF_HEADER_RE = re.compile(
        r"^\s*(?:\d{1,2}(?:\.\d{1,2})*\.?\s+)?(references|bibliography|works\s+cited|literature\s+cited)\s*$",
        re.IGNORECASE,
    )
    POST_REF_HEADER_RE = re.compile(
        r"^\s*(?:appendix|appendices|supplementary|acknowledgements|acknowledgments|author\s+contributions|funding|competing\s+interests)\b",
        re.IGNORECASE,
    )
    SECTION_HEADING_RE = re.compile(
        r"^\s*(?:(?:\d{1,2}(?:\.\d{1,2})*|[IVX]{1,4})\.?\s+)?("
        r"abstract|introduction|background|related\s+work|literature\s+review|"
        r"methodology|methods|materials\s+and\s+methods|approach|proposed\s+method|"
        r"system\s+architecture|architecture|model|framework|implementation|"
        r"experimental\s+setup|experiments|evaluation|results|findings|"
        r"discussion|analysis|ablation\s+study|limitations|future\s+work|"
        r"conclusion|conclusions|summary|references|bibliography|appendix"
        r")\b[:\s]*$",
        re.IGNORECASE,
    )
    CAPTION_RE = re.compile(
        r"^\s*(fig(?:ure)?|table|tbl|algorithm|listing|equation|eq|scheme|chart|plate)\s*\.?\s*\d+[\s.:-]",
        re.IGNORECASE,
    )
    FOOTNOTE_RE = re.compile(
        r"^(?:\*|†|‡|§|\d{1,2}\s+(?:corresponding|equal\s+contribution|present\s+address|preprint|http|mailto:|university|department))",
        re.IGNORECASE,
    )
    DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.IGNORECASE)
    ARXIV_ID_RE = re.compile(r"\barXiv[:\s]+(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.IGNORECASE)
    YEAR_RE = re.compile(r"\b((?:19|20)\d{2})[a-z]?\b")
    NUMERIC_CITE_BRACKET_RE = re.compile(
        r"\[(\s*\d{1,3}(?:\s*[-–—−,;\s]\s*\d{1,3})*\s*)\]"
    )
    AUTHOR_YEAR_PAREN_RE = re.compile(
        r"\(([^()]{4,180}?\b(?:19|20)\d{2}[a-z]?(?:\s*;\s*[^()]{4,120}?\b(?:19|20)\d{2}[a-z]?)*)\)"
    )
    NARRATIVE_CITE_RE = re.compile(
        r"\b([A-Z][A-Za-z\-']{1,25}(?:\s+et\s+al\.)?(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-']{1,25})?)\s*\(((?:19|20)\d{2}[a-z]?)\)"
    )
    SINGLE_AUTHOR_YEAR_RE = re.compile(
        r"([A-Z][A-Za-z\-']{1,25})(?:\s+et\s+al\.|\s+(?:and|&)\s+[A-Z][A-Za-z\-']{1,25})?[, ]+\s*((?:19|20)\d{2})[a-z]?"
    )

    def __init__(
        self,
        min_paragraph_words: int = 35,
        max_chunk_words: int = 220,
        chunk_overlap_words: int = 35,
        max_chunks: Optional[int] = None,
        enable_crossref_lookup: bool = False,
        max_crossref_lookups: int = 20,
        user_agent: str = "HybridPlagDetector/2.0",
    ) -> None:
        self.min_paragraph_words = min_paragraph_words
        self.max_chunk_words = max_chunk_words
        self.chunk_overlap_words = chunk_overlap_words
        self.max_chunks = max_chunks
        self.enable_crossref_lookup = enable_crossref_lookup
        self.max_crossref_lookups = max_crossref_lookups
        self.user_agent = user_agent

    def parse_file(self, file_path: str | Path, max_chunks: Optional[int] = None) -> ParsedDocument:
        """Parse PDF, DOCX, or TXT file from disk."""
        path = Path(file_path)
        if not path.exists():
            return ParsedDocument(
                filename=path.name, title=path.stem, abstract="", authors="",
                full_text="", page_count=0, warnings=[f"File not found: {path}"],
            )
        ext = path.suffix.lower()
        try:
            if ext == ".docx":
                return self.parse_docx(path, max_chunks=max_chunks)
            if ext in (".txt", ".md"):
                text = path.read_text(encoding="utf-8", errors="replace")
                doc = self.parse_text(text, filename=path.name, title=path.stem, max_chunks=max_chunks)
                doc.file_format = ext.lstrip(".")
                return doc
            return self.parse_bytes(path.read_bytes(), filename=path.name, max_chunks=max_chunks)
        except Exception as exc:
            return ParsedDocument(
                filename=path.name, title=path.stem, abstract="", authors="",
                full_text="", page_count=0, warnings=[f"Failed reading '{path.name}': {exc}"],
            )

    def parse_docx(self, file_path: str | Path, max_chunks: Optional[int] = None) -> ParsedDocument:
        """Parse .docx using python-docx (with stdlib zipfile XML fallback if unavailable)."""
        path = Path(file_path)
        paragraphs: List[str] = []
        title = path.stem
        authors = ""
        try:
            import docx as python_docx  # type: ignore

            d = python_docx.Document(str(path))
            title = (d.core_properties.title or "").strip() or path.stem
            authors = (d.core_properties.author or "").strip()
            paragraphs = [p.text.strip() for p in d.paragraphs if p.text and p.text.strip()]
        except Exception:
            # Stdlib OOXML fallback (works without python-docx installed!)
            with zipfile.ZipFile(str(path), "r") as zf:
                xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
            ns_w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            for p_el in root.iter(f"{ns_w}p"):
                texts = [t.text for t in p_el.iter(f"{ns_w}t") if t.text]
                joined = "".join(texts).strip()
                if joined:
                    paragraphs.append(joined)

        text = "\n\n".join(paragraphs)
        doc = self.parse_text(text, filename=path.name, title=title, authors=authors, max_chunks=max_chunks)
        doc.file_format = "docx"
        doc.page_count = max(1, len(text.split()) // 350)
        return doc

    def parse_bytes(
        self,
        pdf_bytes: bytes,
        filename: str = "document.pdf",
        max_chunks: Optional[int] = None,
    ) -> ParsedDocument:
        """Parse PDF bytes with two-column layout sorting, ligature/hyphenation cleanup, and ref resolution."""
        warnings: List[str] = []
        cap_chunks = self.max_chunks if max_chunks is None else max_chunks

        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        except Exception as exc:
            return ParsedDocument(
                filename=filename, title=Path(filename).stem, abstract="", authors="",
                full_text="", page_count=0,
                warnings=[f"Corrupted or unreadable PDF '{filename}': {exc}"],
            )

        try:
            page_count = len(doc)
            if page_count == 0:
                return ParsedDocument(
                    filename=filename, title=Path(filename).stem, abstract="", authors="",
                    full_text="", page_count=0, warnings=["PDF contains zero pages."],
                )

            pages_blocks: List[List[Tuple[float, float, float, float, str]]] = []
            top_bottom_counts: Dict[str, int] = {}
            page_heights: List[float] = []
            two_col_pages = 0

            for page in doc:
                h = float(page.rect.height or 792.0)
                w = float(page.rect.width or 612.0)
                page_heights.append(h)
                try:
                    raw_blocks = page.get_text("blocks") or []
                except Exception as exc:
                    warnings.append(f"Page block extraction warning: {exc}")
                    raw_blocks = []

                cleaned_blocks = []
                seen_on_page = set()
                for b in raw_blocks:
                    if len(b) < 7 or b[6] != 0:
                        continue
                    x0, y0, x1, y1, text = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4])
                    text = self._clean_raw_block(text)
                    if not text:
                        continue
                    cleaned_blocks.append((x0, y0, x1, y1, text))
                    if y0 < 0.10 * h or y1 > 0.90 * h:
                        sig = re.sub(r"\d+", "#", text.lower().strip())[:80]
                        if sig and sig not in seen_on_page:
                            seen_on_page.add(sig)
                            top_bottom_counts[sig] = top_bottom_counts.get(sig, 0) + 1

                ordered_blocks, is_two_col = sort_blocks_reading_order(cleaned_blocks, w)
                if is_two_col:
                    two_col_pages += 1
                pages_blocks.append(ordered_blocks)

            repeated_hf = set()
            if page_count >= 3:
                threshold = max(2, int(0.40 * page_count))
                repeated_hf = {sig for sig, cnt in top_bottom_counts.items() if cnt >= threshold}

            meta_title = (doc.metadata or {}).get("title") or ""
            meta_author = (doc.metadata or {}).get("author") or ""
            detected_title = self._detect_title(doc[0], meta_title, filename)

            body_blocks: List[Dict] = []
            for p_idx, blocks in enumerate(pages_blocks):
                h = page_heights[p_idx]
                page_num = p_idx + 1
                for x0, y0, x1, y1, text in blocks:
                    sig = re.sub(r"\d+", "#", text.lower().strip())[:80]
                    if sig in repeated_hf:
                        continue
                    if self._is_header_footer_footnote_or_noise(text, y0, y1, h):
                        continue
                    body_blocks.append({"page_num": page_num, "text": text, "y0": y0})

            content_blocks, ref_blocks = self._split_references_section(body_blocks)
            excluded_ref_chars = sum(len(b["text"]) for b in ref_blocks)

            references: List[ReferenceEntry] = []
            ref_lookup: Dict[str, ReferenceEntry] = {}
            try:
                references = self._parse_references(ref_blocks)
                if self.enable_crossref_lookup and references:
                    self._enrich_references_via_crossref(references)
                for r in references:
                    if r.ref_id:
                        ref_lookup[r.ref_id.lower()] = r
            except Exception as exc:
                warnings.append(f"Reference parser degraded gracefully: {exc}")

            ref_conf = self._compute_reference_confidence(references, len(ref_blocks))
            abstract = self._extract_abstract(content_blocks)
            chunks, in_text_cites, cite_seq, style, orig_count, truncated = self._build_chunks_and_citations(
                content_blocks, ref_lookup, filename, cap_chunks
            )
            if truncated:
                warnings.append(
                    f"Document truncated from {orig_count} chunks to {len(chunks)} chunks (max_chunks={cap_chunks})."
                )

            full_text = "\n\n".join(c.text for c in chunks) if chunks else "\n\n".join(b["text"] for b in content_blocks)
            if not chunks and full_text.strip():
                words = full_text.split()
                if len(words) >= 18:
                    warnings.append(f"Few long paragraphs found; included combined text ({len(words)} words) as 1 chunk.")
                    c_raw, c_norm = self._extract_citations_from_text(full_text, ref_lookup)
                    qs = find_quote_spans(full_text)
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{Path(filename).stem}_c000",
                            text=full_text.strip(),
                            page_num=1,
                            section="Body",
                            word_count=len(words),
                            citations=c_raw,
                            normalized_citations=c_norm,
                            quoted_spans=qs,
                            has_citation=bool(c_raw),
                            char_start=0,
                            char_end=len(full_text.strip()),
                        )
                    )

            excl_quote_chars = sum(b - a for c in chunks for a, b in c.quoted_spans)

            return ParsedDocument(
                filename=filename,
                title=detected_title,
                abstract=abstract,
                authors=meta_author.strip(),
                full_text=full_text,
                page_count=page_count,
                chunks=chunks,
                references=references,
                in_text_citations=in_text_cites,
                citation_sequence=cite_seq,
                citation_style=style,
                warnings=warnings,
                file_format="pdf",
                two_column_pages=two_col_pages,
                excluded_reference_chars=excluded_ref_chars,
                excluded_quote_chars=excl_quote_chars,
                reference_parse_confidence=ref_conf,
                truncated=truncated,
                original_chunk_count=orig_count,
            )
        finally:
            try:
                doc.close()
            except Exception:
                pass

    def parse_text(
        self,
        text: str,
        filename: str = "excerpt.txt",
        title: str = "",
        authors: str = "",
        min_words: Optional[int] = None,
        references: Optional[List[ReferenceEntry]] = None,
        max_chunks: Optional[int] = None,
    ) -> ParsedDocument:
        eff_min = min_words if min_words is not None else self.min_paragraph_words
        cap_chunks = self.max_chunks if max_chunks is None else max_chunks
        cleaned = self._clean_raw_block(text, preserve_paragraphs=True)
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
        blocks = [{"page_num": 1, "text": p, "y0": 100.0} for p in paragraphs]

        content_blocks, ref_blocks = self._split_references_section(blocks)
        excl_ref_chars = sum(len(b["text"]) for b in ref_blocks)
        parsed_refs = list(references) if references is not None else []
        if not parsed_refs and ref_blocks:
            try:
                parsed_refs = self._parse_references(ref_blocks)
            except Exception:
                pass
        ref_lookup = {r.ref_id.lower(): r for r in parsed_refs if r.ref_id}

        old_min = self.min_paragraph_words
        self.min_paragraph_words = eff_min
        try:
            chunks, in_text_cites, cite_seq, style, orig_count, truncated = self._build_chunks_and_citations(
                content_blocks, ref_lookup, filename, cap_chunks
            )
        finally:
            self.min_paragraph_words = old_min

        if not chunks and len(cleaned.split()) >= max(10, eff_min // 2):
            c_raw, c_norm = self._extract_citations_from_text(cleaned, ref_lookup)
            qs = find_quote_spans(cleaned)
            chunks.append(
                TextChunk(
                    chunk_id=f"{Path(filename).stem}_c000",
                    text=cleaned,
                    page_num=1,
                    section="Abstract",
                    word_count=len(cleaned.split()),
                    citations=c_raw,
                    normalized_citations=c_norm,
                    quoted_spans=qs,
                    has_citation=bool(c_raw),
                    char_start=0,
                    char_end=len(cleaned),
                )
            )
            cite_seq = list(c_norm)

        full_body = "\n\n".join(c.text for c in chunks) if chunks else cleaned
        excl_quote_chars = sum(b - a for c in chunks for a, b in c.quoted_spans)
        warnings = (
            [f"Document truncated from {orig_count} chunks to {len(chunks)} chunks."]
            if truncated else []
        )

        return ParsedDocument(
            filename=filename,
            title=title or Path(filename).stem,
            abstract=cleaned[:1200],
            authors=authors,
            full_text=full_body,
            page_count=1,
            chunks=chunks,
            references=parsed_refs,
            in_text_citations=in_text_cites,
            citation_sequence=cite_seq,
            citation_style=style,
            warnings=warnings,
            file_format="txt",
            excluded_reference_chars=excl_ref_chars,
            excluded_quote_chars=excl_quote_chars,
            reference_parse_confidence=self._compute_reference_confidence(parsed_refs, len(ref_blocks)),
            truncated=truncated,
            original_chunk_count=orig_count,
        )

    def _clean_raw_block(self, text: str, preserve_paragraphs: bool = False) -> str:
        text = clean_ligatures_and_hyphens(text or "")
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
        if preserve_paragraphs:
            text = re.sub(r"\r\n?", "\n", text)
            text = re.sub(r"[ \t]+\n", "\n", text)
            text = re.sub(r"\n{3,}", "\n\n", text)
            return text.strip()
        return re.sub(r"\s+", " ", text).strip()

    def _detect_title(self, first_page, meta_title: str, filename: str) -> str:
        bad_meta = {"", "untitled", "microsoft word", "document", "latex", "pdf"}
        if meta_title and meta_title.strip().lower() not in bad_meta and len(meta_title.strip()) >= 6:
            return re.sub(r"\s+", " ", meta_title.strip())[:200]
        try:
            info = first_page.get_text("dict")
            candidates: List[Tuple[float, float, str]] = []
            for block in info.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    txt = "".join(sp.get("text", "") for sp in spans).strip()
                    if not txt or len(txt) < 6 or re.match(r"^(arXiv:|http|doi:|©)", txt, re.I):
                        continue
                    max_size = max(float(sp.get("size", 0.0)) for sp in spans)
                    y0 = float(line.get("bbox", [0, 999])[1])
                    if y0 < float(first_page.rect.height) * 0.45:
                        candidates.append((max_size, -y0, txt))
            if candidates:
                max_font = max(c[0] for c in candidates)
                title_lines = [c[2] for c in candidates if c[0] >= max_font - 0.8]
                joined = re.sub(r"\s+", " ", " ".join(title_lines)).strip()
                if 6 <= len(joined) <= 220:
                    return joined
        except Exception:
            pass
        return Path(filename).stem.replace("_", " ").replace("-", " ").strip() or filename

    def _is_header_footer_footnote_or_noise(self, text: str, y0: float, y1: float, page_h: float) -> bool:
        s = text.strip()
        if not s:
            return True
        if re.match(r"^(?:page\s+)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?$", s, re.I):
            return True
        # Top/bottom margin running headers, footers, footnotes
        if y0 < 0.07 * page_h or y1 > 0.92 * page_h:
            if len(s.split()) <= 16:
                return True
        if y0 > 0.80 * page_h and self.FOOTNOTE_RE.match(s) and len(s.split()) <= 45:
            return True
        if re.match(r"^(?:arXiv:\d{4}\.\d{4,5}|preprint\.?\s|©\s*\d{4}|proceedings of|published in|journal of)", s, re.I):
            if len(s.split()) <= 22:
                return True
        alpha_chars = sum(ch.isalpha() for ch in s)
        if alpha_chars < 6:
            return True
        if len(s) > 0 and (alpha_chars / len(s)) < 0.35 and len(s.split()) < 25:
            return True
        return False

    def _split_references_section(self, blocks: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        ref_start_idx: Optional[int] = None
        for idx in range(len(blocks) - 1, -1, -1):
            txt = blocks[idx]["text"].strip()
            if len(txt) <= 45 and self.REF_HEADER_RE.match(txt):
                if len(blocks) < 10 or idx >= int(0.20 * len(blocks)):
                    ref_start_idx = idx
                    break
            m = re.match(r"^(?:\d+\.?\s+)?(references|bibliography)\s+(\[\d+\].+)$", txt, re.I)
            if m and idx >= int(0.25 * len(blocks)):
                ref_start_idx = idx
                blocks = list(blocks)
                blocks[idx] = {**blocks[idx], "text": m.group(2)}
                return blocks[:idx], blocks[idx:]

        if ref_start_idx is None:
            return blocks, []

        ref_end_idx = len(blocks)
        for idx in range(ref_start_idx + 1, len(blocks)):
            txt = blocks[idx]["text"].strip()
            if len(txt) <= 45 and self.POST_REF_HEADER_RE.match(txt):
                ref_end_idx = idx
                break
        return blocks[:ref_start_idx], blocks[ref_start_idx + 1 : ref_end_idx]

    def _parse_references(self, ref_blocks: List[Dict]) -> List[ReferenceEntry]:
        if not ref_blocks:
            return []
        raw_joined = "\n".join(b["text"].strip() for b in ref_blocks if b["text"].strip())
        if not raw_joined:
            return []

        entries_raw: List[Tuple[str, str]] = []
        bracket_splits = re.split(r"(?:^|\n)\s*\[(\d{1,4})\]\s+", raw_joined)
        if len(bracket_splits) >= 5:
            for i in range(1, len(bracket_splits) - 1, 2):
                rid = bracket_splits[i].strip()
                body = re.sub(r"\s+", " ", bracket_splits[i + 1]).strip()
                if len(body) >= 15:
                    entries_raw.append((rid, body))
        else:
            inline_matches = list(re.finditer(r"(?:^|\s)\[(\d{1,4})\]\s+", raw_joined))
            if len(inline_matches) >= 3:
                for idx, m in enumerate(inline_matches):
                    rid = m.group(1)
                    start = m.end()
                    end = inline_matches[idx + 1].start() if idx + 1 < len(inline_matches) else len(raw_joined)
                    body = re.sub(r"\s+", " ", raw_joined[start:end]).strip()
                    if len(body) >= 15:
                        entries_raw.append((rid, body))

        if not entries_raw:
            dot_splits = re.split(r"(?:^|\n)\s*(\d{1,4})\.\s+(?=[A-Z])", raw_joined)
            if len(dot_splits) >= 5:
                for i in range(1, len(dot_splits) - 1, 2):
                    rid = dot_splits[i].strip()
                    body = re.sub(r"\s+", " ", dot_splits[i + 1]).strip()
                    if len(body) >= 15:
                        entries_raw.append((rid, body))

        if not entries_raw:
            for idx, b in enumerate(ref_blocks, start=1):
                body = re.sub(r"\s+", " ", b["text"]).strip()
                if len(body) >= 25 and self.YEAR_RE.search(body):
                    entries_raw.append((f"u{idx}", body))

        parsed: List[ReferenceEntry] = []
        for rid, body in entries_raw[:250]:
            doi_m = self.DOI_RE.search(body)
            doi = doi_m.group(1).rstrip(".,;)") if doi_m else ""
            arxiv_m = self.ARXIV_ID_RE.search(body)
            arxiv_id = re.sub(r"v\d+$", "", arxiv_m.group(1)) if arxiv_m else ""
            year_m = self.YEAR_RE.search(body)
            year = year_m.group(1) if year_m else ""
            authors, title = self._split_ref_authors_and_title(body, year)

            conf = 0.2
            if doi or arxiv_id:
                conf += 0.45
            if year:
                conf += 0.15
            if len(title.split()) >= 4:
                conf += 0.20

            parsed.append(
                ReferenceEntry(
                    ref_id=rid,
                    raw_text=body[:500],
                    title=title[:260],
                    normalized_title=normalize_text_for_matching(title)[:260],
                    authors=authors[:180],
                    year=year,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    resolved_via="regex",
                    confidence=round(min(1.0, conf), 2),
                )
            )
        return parsed

    def _enrich_references_via_crossref(self, references: List[ReferenceEntry]) -> None:
        """Phase 5: GROBID-free Crossref lookup to resolve DOI titles/authors/years."""
        try:
            import requests
        except ImportError:
            return
        lookups = 0
        headers = {"User-Agent": self.user_agent}
        for ref in references:
            if lookups >= self.max_crossref_lookups:
                break
            if not ref.doi:
                continue
            lookups += 1
            try:
                r = requests.get(
                    f"https://api.crossref.org/works/{ref.doi}",
                    headers=headers,
                    timeout=8,
                )
                if r.status_code != 200:
                    continue
                msg = (r.json() or {}).get("message") or {}
                titles = msg.get("title") or []
                if titles and isinstance(titles[0], str):
                    ref.title = re.sub(r"\s+", " ", titles[0]).strip()[:260]
                    ref.normalized_title = normalize_text_for_matching(ref.title)[:260]
                authors_raw = msg.get("author") or []
                if authors_raw:
                    names = [
                        f"{a.get('given', '')} {a.get('family', '')}".strip()
                        for a in authors_raw[:6]
                        if isinstance(a, dict)
                    ]
                    names = [n for n in names if n]
                    if names:
                        ref.authors = ", ".join(names)[:180]
                issued = ((msg.get("issued") or {}).get("date-parts") or [[]])[0]
                if issued:
                    ref.year = str(issued[0])
                ref.resolved_via = "crossref"
                ref.confidence = 0.98
            except Exception:
                continue

    @staticmethod
    def _compute_reference_confidence(refs: List[ReferenceEntry], raw_block_count: int) -> float:
        if raw_block_count == 0 and not refs:
            return 0.0
        if not refs:
            return 0.1
        return round(sum(r.confidence for r in refs) / len(refs), 3)

    def _split_ref_authors_and_title(self, body: str, year: str) -> Tuple[str, str]:
        quoted = re.search(r'["\u201c\u201d]([^"\u201c\u201d]{12,240})["\u201c\u201d]', body)
        if quoted:
            return body[: quoted.start()].strip(" .,:;()"), quoted.group(1).strip(" .,:;")
        if year:
            yp = re.search(rf"\(\s*{year}[a-z]?\s*\)\.?\s*", body)
            if yp:
                authors = body[: yp.start()].strip(" .,:;")
                rest = body[yp.end() :].strip()
                title = re.split(r"\.\s+(?=[A-Z]|In\s|Proceedings|Journal|arXiv|IEEE|ACM|Springer|vol\.)", rest, maxsplit=1)[0]
                return authors, title.strip(" .,:;")
        parts = [p.strip() for p in re.split(r"\.\s+", body) if p.strip()]
        if len(parts) >= 2:
            authors, title = parts[0], parts[1]
            if len(title.split()) < 4 and len(parts) >= 3:
                title = parts[2]
            return authors, title.strip(" .,:;")
        return body[:80], body[:180]

    def _extract_abstract(self, content_blocks: List[Dict]) -> str:
        for idx, b in enumerate(content_blocks[:25]):
            txt = b["text"].strip()
            if re.match(r"^abstract\b[:\s—-]*", txt, re.I):
                stripped = re.sub(r"^abstract\b[:\s—-]*", "", txt, flags=re.I).strip()
                if len(stripped.split()) >= 15:
                    return stripped[:1800]
                if idx + 1 < len(content_blocks):
                    return content_blocks[idx + 1]["text"].strip()[:1800]
        for b in content_blocks[:10]:
            if b["page_num"] == 1 and len(b["text"].split()) >= 35:
                return b["text"].strip()[:1800]
        return ""

    def _build_chunks_and_citations(
        self,
        blocks: List[Dict],
        ref_lookup: Dict[str, ReferenceEntry],
        filename: str,
        max_chunks: Optional[int],
    ) -> Tuple[List[TextChunk], List[Dict], List[str], str, int, bool]:
        chunks: List[TextChunk] = []
        in_text_citations: List[Dict] = []
        citation_sequence: List[str] = []
        numeric_count = 0
        author_year_count = 0
        current_section = "Body"
        stem = re.sub(r"[^A-Za-z0-9_]+", "_", Path(filename).stem)[:24] or "doc"
        total_candidate_chunks = 0
        cursor = 0

        for b in blocks:
            txt = b["text"].strip()
            page_num = b["page_num"]
            if not txt:
                continue
            if len(txt) <= 65 and self.SECTION_HEADING_RE.match(txt):
                clean_sec = re.sub(r"^(?:(?:\d{1,2}(?:\.\d{1,2})*|[IVX]{1,4})\.?\s+)", "", txt).strip(" :")
                current_section = clean_sec.title()[:40] or current_section
                continue
            words = txt.split()
            if self.CAPTION_RE.match(txt) and len(words) < 60:
                continue
            if len(words) >= 8:
                c_raw, c_norm, n_num, n_ay = self._extract_citations_detailed(txt, ref_lookup)
                numeric_count += n_num
                author_year_count += n_ay
                for raw_m, norm_m in zip(c_raw, c_norm):
                    in_text_citations.append(
                        {"marker": raw_m, "canonical": norm_m, "page_num": page_num, "section": current_section}
                    )
                    citation_sequence.append(norm_m)
            if len(words) < self.min_paragraph_words:
                continue

            for sub_text in self._split_long_paragraph(txt):
                sub_words = sub_text.split()
                if len(sub_words) < max(20, int(self.min_paragraph_words * 0.65)):
                    continue
                total_candidate_chunks += 1
                if max_chunks is not None and len(chunks) >= max_chunks:
                    continue
                c_raw, c_norm = self._extract_citations_from_text(sub_text, ref_lookup)
                qs = find_quote_spans(sub_text)
                c_start = cursor
                c_end = cursor + len(sub_text)
                cursor = c_end + 2
                chunks.append(
                    TextChunk(
                        chunk_id=f"{stem}_p{page_num}_c{len(chunks):03d}",
                        text=sub_text,
                        page_num=page_num,
                        section=current_section,
                        word_count=len(sub_words),
                        citations=c_raw,
                        normalized_citations=c_norm,
                        quoted_spans=qs,
                        has_citation=bool(c_raw),
                        char_start=c_start,
                        char_end=c_end,
                    )
                )

        truncated = bool(max_chunks is not None and total_candidate_chunks > len(chunks))
        if numeric_count > 0 and author_year_count > 0:
            style = "mixed"
        elif numeric_count > 0:
            style = "numeric"
        elif author_year_count > 0:
            style = "author_year"
        else:
            style = "none"
        return chunks, in_text_citations, citation_sequence, style, total_candidate_chunks, truncated

    def _split_long_paragraph(self, text: str) -> List[str]:
        words = text.split()
        if len(words) <= self.max_chunk_words:
            return [text]
        sentences = [s for s, _, _ in split_sentences_with_offsets(text)] or [text]
        parts: List[str] = []
        current: List[str] = []
        cur_wc = 0
        for sent in sentences:
            s_wc = len(sent.split())
            if cur_wc + s_wc > self.max_chunk_words and current:
                parts.append(" ".join(current))
                if len(current[-1].split()) <= self.chunk_overlap_words:
                    current = [current[-1], sent]
                    cur_wc = len(current[0].split()) + s_wc
                else:
                    current = [sent]
                    cur_wc = s_wc
            else:
                current.append(sent)
                cur_wc += s_wc
        if current:
            parts.append(" ".join(current))
        if len(parts) == 1 and len(words) > self.max_chunk_words + 60:
            step = max(80, self.max_chunk_words - self.chunk_overlap_words)
            return [" ".join(words[i : i + self.max_chunk_words]) for i in range(0, len(words), step)]
        return parts

    def _expand_numeric_bracket(self, inner: str) -> List[str]:
        ids: List[str] = []
        for token in re.split(r"[,;]", inner):
            token = token.strip()
            if not token:
                continue
            range_m = re.match(r"^(\d{1,3})\s*[-–—−]\s*(\d{1,3})$", token)
            if range_m:
                lo, hi = int(range_m.group(1)), int(range_m.group(2))
                if 1 <= lo <= hi and (hi - lo) <= 25:
                    ids.extend(str(x) for x in range(lo, hi + 1))
                continue
            if re.match(r"^\d{1,3}$", token):
                val = int(token)
                if 1 <= val <= 400:
                    ids.append(str(val))
        return ids

    def _extract_citations_from_text(self, text: str, ref_lookup: Dict[str, ReferenceEntry]) -> Tuple[List[str], List[str]]:
        raw, norm, _, _ = self._extract_citations_detailed(text, ref_lookup)
        return raw, norm

    def _extract_citations_detailed(
        self, text: str, ref_lookup: Dict[str, ReferenceEntry]
    ) -> Tuple[List[str], List[str], int, int]:
        events: List[Tuple[int, str, str, str]] = []
        for m in self.NUMERIC_CITE_BRACKET_RE.finditer(text):
            ids = self._expand_numeric_bracket(m.group(1))
            if not ids:
                continue
            raw = m.group(0)
            for rid in ids:
                ref = ref_lookup.get(rid.lower())
                canonical = ref.canonical_key() if ref is not None else f"num:{rid}"
                events.append((m.start(), raw, canonical, "numeric"))

        for m in self.AUTHOR_YEAR_PAREN_RE.finditer(text):
            inner = m.group(1)
            for sm in self.SINGLE_AUTHOR_YEAR_RE.finditer(inner):
                author = sm.group(1).lower()
                year = sm.group(2)
                if author in {"figure", "fig", "table", "section", "chapter", "equation", "eq", "page"}:
                    continue
                events.append((m.start(), m.group(0), f"ay:{author}_{year}", "author_year"))

        for m in self.NARRATIVE_CITE_RE.finditer(text):
            first_author = m.group(1).split()[0].lower()
            if first_author in {"in", "the", "this", "table", "figure", "section", "since", "after", "before", "from"}:
                continue
            events.append((m.start(), m.group(0), f"ay:{first_author}_{m.group(2)}", "author_year"))

        events.sort(key=lambda e: e[0])
        return (
            [e[1] for e in events],
            [e[2] for e in events],
            sum(1 for e in events if e[3] == "numeric"),
            sum(1 for e in events if e[3] == "author_year"),
        )


PDF_PARSER = PDFParser(
    min_paragraph_words=CONFIG.min_paragraph_words,
    max_chunk_words=CONFIG.max_chunk_words,
    chunk_overlap_words=CONFIG.chunk_overlap_words,
    max_chunks=CONFIG.max_target_chunks,
    enable_crossref_lookup=CONFIG.enable_crossref_ref_lookup,
    max_crossref_lookups=CONFIG.max_crossref_ref_resolve,
    user_agent=CONFIG.user_agent,
)
print(
    f"PDFParser ready (PDF two-column + DOCX + TXT | max_chunks={CONFIG.max_target_chunks or 'unlimited'} "
    f"| Crossref ref lookup={CONFIG.enable_crossref_ref_lookup})."
)

# =============================================================================
# CELL 5: LocalCorpusManager — Cold-Start-Safe ChromaDB + Bulk Folder/ZIP/arXiv
# =============================================================================
import hashlib
import json
import re
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import chromadb
import numpy as np
import pandas as pd
import requests


class LocalCorpusManager:
    """Manages a persistent ChromaDB local reference corpus with bulk ingest helpers."""

    def __init__(self, config: PlagConfig) -> None:
        self.config = config
        self.persist_dir = Path(config.chroma_persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.persist_dir / "corpus_manifest.json"
        self.storage_mode = "persistent"

        try:
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        except Exception as exc:
            print(f"[WARN] Persistent ChromaDB failed ({exc}); falling back to in-memory client.")
            self.client = chromadb.EphemeralClient()
            self.storage_mode = "in-memory"

        self.collection = self._get_or_create_collection()
        self.manifest: Dict[str, Dict] = self._load_manifest()
        self._sync_manifest_with_collection()

    def _get_or_create_collection(self):
        return self.client.get_or_create_collection(
            name=self.config.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _load_manifest(self) -> Dict[str, Dict]:
        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception as exc:
                print(f"[WARN] Could not read corpus manifest: {exc}")
        return {}

    def _save_manifest(self) -> None:
        try:
            self.manifest_path.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[WARN] Could not save corpus manifest: {exc}")

    def _sync_manifest_with_collection(self) -> None:
        try:
            if self.count() == 0 and self.manifest:
                self.manifest = {}
                self._save_manifest()
        except Exception:
            pass

    def count(self) -> int:
        try:
            return int(self.collection.count())
        except Exception:
            return 0

    def doc_count(self) -> int:
        return len(self.manifest) if self.count() > 0 else 0

    def is_empty(self) -> bool:
        return self.count() == 0

    def get_status_badge(self) -> str:
        chunk_n = self.count()
        doc_n = self.doc_count()
        if chunk_n == 0:
            return (
                "<div style='display:inline-flex;align-items:center;gap:8px;padding:7px 14px;"
                "border-radius:999px;background:#fef3c7;color:#92400e;border:1px solid #f59e0b;"
                "font-weight:600;font-size:13px;'>"
                "Cold Start: Local Corpus is Empty (0 chunks) — Auto-Fallback to Live Academic Search"
                "</div>"
            )
        return (
            "<div style='display:inline-flex;align-items:center;gap:8px;padding:7px 14px;"
            "border-radius:999px;background:#dcfce7;color:#166534;border:1px solid #22c55e;"
            "font-weight:600;font-size:13px;'>"
            f"Local Corpus Ready: {doc_n} document(s) · {chunk_n} chunk(s) indexed ({self.storage_mode})"
            "</div>"
        )

    def _compute_doc_id(self, filename: str) -> str:
        digest = hashlib.sha1(filename.strip().lower().encode("utf-8")).hexdigest()[:12]
        return f"local_{digest}"

    def index_document(self, parsed_doc: ParsedDocument, model_manager: EmbeddingModelManager) -> Tuple[bool, str]:
        if not parsed_doc.chunks:
            return False, f"Skipped '{parsed_doc.filename}' (no usable text chunks extracted)."

        doc_id = self._compute_doc_id(parsed_doc.filename)
        try:
            self.collection.delete(where={"doc_id": doc_id})
        except Exception:
            pass

        texts = [c.text for c in parsed_doc.chunks]
        embeddings = model_manager.encode(texts, batch_size=self.config.batch_size, normalize=True)

        ids = [f"{doc_id}_{i:04d}" for i in range(len(parsed_doc.chunks))]
        metadatas = [
            {
                "doc_id": doc_id,
                "filename": parsed_doc.filename,
                "title": parsed_doc.title[:200],
                "authors": parsed_doc.authors[:160],
                "page_num": int(c.page_num),
                "section": str(c.section)[:60],
                "word_count": int(c.word_count),
                "citation_count": int(len(c.citations)),
            }
            for c in parsed_doc.chunks
        ]

        batch_cap = 100
        for start in range(0, len(ids), batch_cap):
            end = start + batch_cap
            self.collection.upsert(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end].tolist(),
                metadatas=metadatas[start:end],
            )

        self.manifest[doc_id] = {
            "doc_id": doc_id,
            "filename": parsed_doc.filename,
            "title": parsed_doc.title,
            "authors": parsed_doc.authors,
            "page_count": int(parsed_doc.page_count),
            "chunks_indexed": len(parsed_doc.chunks),
            "citations_extracted": len(parsed_doc.in_text_citations),
            "references_count": len(parsed_doc.references),
            "ref_confidence": float(getattr(parsed_doc, "reference_parse_confidence", 0.0)),
            "citation_style": parsed_doc.citation_style,
            "citation_sequence": parsed_doc.citation_sequence[:400],
            "references": [r.to_dict() for r in parsed_doc.references[:200]],
            "has_full_text": True,
            "indexed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._save_manifest()
        clear_gpu_cache()
        return (
            True,
            f"Indexed '{parsed_doc.filename}': {len(parsed_doc.chunks)} chunks, "
            f"{len(parsed_doc.in_text_citations)} citations, {len(parsed_doc.references)} refs.",
        )

    def index_pdf_files(
        self,
        file_paths: List[str],
        parser: PDFParser,
        model_manager: EmbeddingModelManager,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[str, pd.DataFrame, str]:
        if not file_paths:
            return "No files provided for indexing.", self.list_documents_df(), self.get_status_badge()

        # Expand any ZIP files transparently
        expanded_paths: List[str] = []
        tmp_dirs: List[tempfile.TemporaryDirectory] = []
        for p_str in file_paths:
            p = Path(p_str)
            if p.suffix.lower() == ".zip" and p.exists():
                td = tempfile.TemporaryDirectory()
                tmp_dirs.append(td)
                try:
                    with zipfile.ZipFile(str(p), "r") as zf:
                        zf.extractall(td.name)
                    for child in Path(td.name).rglob("*"):
                        if child.suffix.lower() in (".pdf", ".docx", ".txt") and not child.name.startswith("._"):
                            expanded_paths.append(str(child))
                except Exception:
                    pass
            elif p.is_dir():
                for child in p.rglob("*"):
                    if child.suffix.lower() in (".pdf", ".docx", ".txt"):
                        expanded_paths.append(str(child))
            else:
                expanded_paths.append(p_str)

        logs: List[str] = []
        total = len(expanded_paths)
        ok_count = 0
        try:
            for idx, path in enumerate(expanded_paths):
                if progress_cb:
                    progress_cb(idx / max(total, 1), f"Parsing & indexing {Path(path).name} ({idx+1}/{total})...")
                try:
                    parsed = parser.parse_file(path, max_chunks=None)
                    ok, msg = self.index_document(parsed, model_manager)
                    if ok:
                        ok_count += 1
                        logs.append(f"OK: {msg}")
                    else:
                        logs.append(f"SKIP: {msg}")
                except Exception as exc:
                    logs.append(f"ERR '{Path(path).name}': {exc}")
        finally:
            for td in tmp_dirs:
                try:
                    td.cleanup()
                except Exception:
                    pass

        if progress_cb:
            progress_cb(1.0, "Indexing complete!")
        summary = f"Processed {total} file(s): {ok_count} indexed.\n" + "\n".join(logs)
        return summary, self.list_documents_df(), self.get_status_badge()

    def bulk_ingest_folder(
        self,
        folder_path: str | Path,
        parser: PDFParser,
        model_manager: EmbeddingModelManager,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[str, pd.DataFrame, str]:
        """Phase 4: Bulk-ingest all PDF/DOCX/TXT files inside a directory."""
        root = Path(folder_path)
        if not root.exists() or not root.is_dir():
            return f"Folder not found: {root}", self.list_documents_df(), self.get_status_badge()
        files = [str(p) for p in root.rglob("*") if p.suffix.lower() in (".pdf", ".docx", ".txt")]
        return self.index_pdf_files(files, parser, model_manager, progress_cb=progress_cb)

    def preindex_arxiv_ids(
        self,
        arxiv_ids: Sequence[str],
        parser: PDFParser,
        model_manager: EmbeddingModelManager,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[str, pd.DataFrame, str]:
        """Phase 4: Download, cache, and pre-index a list of arXiv IDs (e.g. ['1706.03762', '1810.04805'])."""
        clean_ids = [re.sub(r"^(?:arXiv:)?", "", x.strip(), flags=re.I) for x in arxiv_ids if x and x.strip()]
        if not clean_ids:
            return "No arXiv IDs provided.", self.list_documents_df(), self.get_status_badge()

        cache_dir = Path(self.config.oa_pdf_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": self.config.user_agent}
        logs: List[str] = []
        ok_count = 0

        for idx, aid in enumerate(clean_ids):
            if progress_cb:
                progress_cb(idx / len(clean_ids), f"Fetching arXiv:{aid} ({idx+1}/{len(clean_ids)})...")
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", aid)
            pdf_path = cache_dir / f"arxiv_{safe}.pdf"
            if not pdf_path.exists() or pdf_path.stat().st_size < 5000:
                try:
                    r = requests.get(f"https://arxiv.org/pdf/{aid}.pdf", headers=headers, timeout=self.config.http_timeout)
                    if r.status_code == 200 and r.content[:4] == b"%PDF":
                        pdf_path.write_bytes(r.content)
                    else:
                        logs.append(f"SKIP arXiv:{aid}: HTTP {r.status_code}")
                        continue
                except Exception as exc:
                    logs.append(f"ERR arXiv:{aid}: {exc}")
                    continue
            parsed = parser.parse_file(pdf_path, max_chunks=self.config.max_oa_chunks_per_paper)
            ok, msg = self.index_document(parsed, model_manager)
            if ok:
                ok_count += 1
                logs.append(f"OK arXiv:{aid}: {msg}")
            else:
                logs.append(f"SKIP arXiv:{aid}: {msg}")

        if progress_cb:
            progress_cb(1.0, "arXiv pre-indexing complete!")
        return f"Pre-indexed {ok_count}/{len(clean_ids)} arXiv paper(s).\n" + "\n".join(logs), self.list_documents_df(), self.get_status_badge()

    def query_similar(self, query_embeddings: np.ndarray, top_k: int = 8) -> List[List[Dict]]:
        n_queries = len(query_embeddings)
        if n_queries == 0:
            return []
        current_count = self.count()
        if current_count == 0:
            return [[] for _ in range(n_queries)]
        safe_k = max(1, min(int(top_k), current_count))
        try:
            res = self.collection.query(
                query_embeddings=query_embeddings.astype(np.float32).tolist(),
                n_results=safe_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            print(f"[WARN] ChromaDB query failed safely: {exc}")
            return [[] for _ in range(n_queries)]

        all_hits: List[List[Dict]] = []
        docs_batch = res.get("documents", []) or []
        metas_batch = res.get("metadatas", []) or []
        dists_batch = res.get("distances", []) or []
        for q_idx in range(n_queries):
            q_hits: List[Dict] = []
            for doc_text, meta, dist in zip(
                docs_batch[q_idx] if q_idx < len(docs_batch) else [],
                metas_batch[q_idx] if q_idx < len(metas_batch) else [],
                dists_batch[q_idx] if q_idx < len(dists_batch) else [],
            ):
                sim = float(max(0.0, min(1.0, 1.0 - float(dist))))
                m = meta or {}
                q_hits.append(
                    {
                        "text": doc_text or "",
                        "similarity": sim,
                        "doc_id": str(m.get("doc_id", "")),
                        "filename": str(m.get("filename", "Local Document")),
                        "title": str(m.get("title", "Local Document")),
                        "authors": str(m.get("authors", "")),
                        "page_num": int(m.get("page_num", 1)),
                        "section": str(m.get("section", "Body")),
                        "source_type": "Local Corpus",
                        "source_detail": "ChromaDB",
                        "url": "",
                        "has_full_text": True,
                    }
                )
            all_hits.append(q_hits)
        return all_hits

    def get_doc_metadata(self, doc_id: str) -> Optional[Dict]:
        return self.manifest.get(doc_id)

    def list_documents_df(self) -> pd.DataFrame:
        cols = [
            "Filename", "Title", "Pages", "Chunks Indexed",
            "Citations Extracted", "References Parsed", "Ref Conf", "Indexed At",
        ]
        if self.count() == 0 or not self.manifest:
            return pd.DataFrame(columns=cols)
        rows = [
            {
                "Filename": e.get("filename", ""),
                "Title": e.get("title", ""),
                "Pages": e.get("page_count", 0),
                "Chunks Indexed": e.get("chunks_indexed", 0),
                "Citations Extracted": e.get("citations_extracted", 0),
                "References Parsed": e.get("references_count", 0),
                "Ref Conf": round(float(e.get("ref_confidence", 0.0)), 2),
                "Indexed At": e.get("indexed_at", ""),
            }
            for e in self.manifest.values()
        ]
        return pd.DataFrame(rows, columns=cols)

    def clear_corpus(self) -> Tuple[str, pd.DataFrame, str]:
        try:
            self.client.delete_collection(name=self.config.chroma_collection_name)
        except Exception:
            pass
        self.collection = self._get_or_create_collection()
        self.manifest = {}
        self._save_manifest()
        return (
            "Local Corpus cleared (0 documents, 0 chunks). Cold-start fallback active.",
            self.list_documents_df(),
            self.get_status_badge(),
        )


CORPUS_MANAGER = LocalCorpusManager(CONFIG)
print(f"LocalCorpusManager ready | Documents: {CORPUS_MANAGER.doc_count()} | Chunks: {CORPUS_MANAGER.count()}")

# =============================================================================
# CELL 6: LiveAcademicFetcher — Multi-Source Search + Caching + Full-Text OA
# =============================================================================
import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import arxiv
import requests
import yake


@dataclass
class CandidatePaper:
    """Normalized scholarly paper fetched from Live Internet APIs."""
    paper_id: str
    source: str
    title: str
    abstract: str
    authors: str
    year: str
    url: str
    pdf_url: str = ""
    doi: str = ""
    references: List[ReferenceEntry] = field(default_factory=list)
    chunks: List[TextChunk] = field(default_factory=list)
    citation_sequence: List[str] = field(default_factory=list)
    has_full_text: bool = False
    warnings: List[str] = field(default_factory=list)


class LiveAcademicFetcher:
    """Zero-API-key live scholarly search across 6 open academic sources with caching."""

    def __init__(self, config: PlagConfig, parser: PDFParser) -> None:
        self.config = config
        self.parser = parser
        self.cache_dir = Path(config.oa_pdf_cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_cache_dir = Path(config.api_cache_dir)
        self.api_cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": config.user_agent})
        self.kw_extractor = yake.KeywordExtractor(
            lan="en", n=3, dedupLim=0.85, dedupFunc="seqm", windowsSize=1, top=12, features=None
        )
        self.last_sources_searched: List[str] = []

    def _cache_get(self, key: str) -> Optional[Dict]:
        """Return cached JSON response if within TTL."""
        p = self.api_cache_dir / f"{hashlib.sha1(key.encode('utf-8')).hexdigest()[:24]}.json"
        if not p.exists():
            return None
        try:
            age_hours = (time.time() - p.stat().st_mtime) / 3600.0
            if age_hours > self.config.api_cache_ttl_hours:
                return None
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _cache_set(self, key: str, payload: Dict) -> None:
        p = self.api_cache_dir / f"{hashlib.sha1(key.encode('utf-8')).hexdigest()[:24]}.json"
        try:
            p.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            pass

    def extract_search_queries(self, doc: ParsedDocument) -> List[str]:
        """Phase 4: Title/Abstract + YAKE + per-section distinctive rare n-gram queries."""
        queries: List[str] = []
        seen_q = set()

        def add_q(q: str) -> None:
            qn = re.sub(r"\s+", " ", (q or "").strip())
            if len(qn.split()) >= 2 and qn.lower() not in seen_q:
                seen_q.add(qn.lower())
                queries.append(qn[:160])

        # 1. Document title
        clean_title = re.sub(r"\s+", " ", (doc.title or "").strip())
        bad_titles = {"document", "untitled", "paper", "manuscript", "excerpt", "draft", "report", "thesis"}
        if (
            len(clean_title.split()) >= 3
            and clean_title.lower() not in bad_titles
            and not re.match(r"^[a-f0-9_-]{12,}$", clean_title.lower())
        ):
            add_q(clean_title)

        # 2. YAKE keyphrases from title + abstract + opening chunks
        sample_parts = [clean_title, doc.abstract]
        if len(doc.abstract.split()) < 60:
            sample_parts.extend(c.text for c in doc.chunks[:4])
        kw_input = "\n".join(p for p in sample_parts if p).strip()[:5000]
        try:
            extracted = self.kw_extractor.extract_keywords(kw_input) if kw_input else []
            keyphrases = []
            for phrase, _score in sorted(extracted, key=lambda kv: kv[1]):
                p = re.sub(r"[^A-Za-z0-9\-\s]", " ", phrase).strip()
                p = re.sub(r"\s+", " ", p)
                if len(p) >= 4 and p.lower() not in {k.lower() for k in keyphrases}:
                    keyphrases.append(p)
            if keyphrases:
                add_q(" ".join(keyphrases[:4]))
        except Exception:
            pass

        # 3. Per-section distinctive phrases (rare long content-word n-grams across sections)
        if doc.chunks:
            doc_freq: Dict[str, int] = {}
            for ch in doc.chunks:
                for tok in set(tokenize_content_words(ch.text, min_len=4)):
                    doc_freq[tok] = doc_freq.get(tok, 0) + 1

            sec_best: Dict[str, Tuple[float, str]] = {}
            for ch in doc.chunks:
                sec = ch.section or "Body"
                for sent, _, _ in split_sentences_with_offsets(ch.text):
                    toks = tokenize_content_words(sent, min_len=4)
                    if len(toks) < 5:
                        continue
                    # Score sentence distinctiveness by inverse document frequency within the paper
                    rarity = sum(1.0 / max(1, doc_freq.get(t, 1)) for t in toks[:10]) / min(10, len(toks))
                    phrase = " ".join(toks[:7])
                    if sec not in sec_best or rarity > sec_best[sec][0]:
                        sec_best[sec] = (rarity, phrase)

            # Pick top section queries sorted by distinctiveness
            ranked_secs = sorted(sec_best.items(), key=lambda kv: kv[1][0], reverse=True)
            for _sec, (_score, phrase) in ranked_secs[: self.config.max_section_queries]:
                add_q(phrase)

        if not queries and doc.chunks:
            fallback_tokens = tokenize_content_words(doc.chunks[0].text)[:7]
            if fallback_tokens:
                add_q(" ".join(fallback_tokens))

        return queries[: 2 + self.config.max_section_queries]

    def _request_with_backoff(
        self,
        url: str,
        params: Optional[Dict] = None,
        headers: Optional[Dict] = None,
        timeout: Optional[int] = None,
        max_retries: Optional[int] = None,
        use_cache: bool = True,
    ) -> Optional[Dict]:
        """HTTP GET returning parsed JSON dict with disk caching & 429/5xx backoff."""
        cache_key = f"{url}|{json.dumps(params or {}, sort_keys=True)}"
        if use_cache:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached

        retries = max_retries if max_retries is not None else self.config.max_retries
        req_timeout = timeout or self.config.http_timeout
        req_headers = dict(self.session.headers)
        if headers:
            req_headers.update(headers)

        for attempt in range(retries):
            try:
                resp = self.session.get(url, params=params, headers=req_headers, timeout=req_timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict) and use_cache:
                        self._cache_set(cache_key, data)
                    return data if isinstance(data, dict) else {"data": data}
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    try:
                        wait = min(12.0, float(retry_after)) if retry_after else (2.0 * (2 ** attempt))
                    except ValueError:
                        wait = 2.0 * (2 ** attempt)
                    time.sleep(wait + random.uniform(0.1, 0.5))
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    time.sleep(1.5 * (2 ** attempt) + random.uniform(0.1, 0.5))
                    continue
                return None
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                time.sleep(1.2 * (2 ** attempt) + random.uniform(0.1, 0.4))
            except Exception:
                return None
        return None

    def fetch_arxiv(self, queries: List[str]) -> Tuple[List[CandidatePaper], List[str]]:
        papers: List[CandidatePaper] = []
        warnings: List[str] = []
        seen_ids = set()
        try:
            client = arxiv.Client(page_size=self.config.max_arxiv_results, delay_seconds=1.2, num_retries=2)
            for q in queries[:3]:
                try:
                    search = arxiv.Search(
                        query=q, max_results=self.config.max_arxiv_results, sort_by=arxiv.SortCriterion.Relevance
                    )
                    for result in client.results(search):
                        aid = str(getattr(result, "entry_id", "")).strip()
                        if not aid or aid in seen_ids:
                            continue
                        seen_ids.add(aid)
                        title = re.sub(r"\s+", " ", str(result.title or "")).strip()
                        abstract = re.sub(r"\s+", " ", str(result.summary or "")).strip()
                        authors = ", ".join(a.name for a in (result.authors or [])[:6])
                        year = str(result.published.year) if getattr(result, "published", None) else ""
                        pdf_url = str(getattr(result, "pdf_url", "") or "")
                        if not pdf_url and "arxiv.org/abs/" in aid:
                            pdf_url = aid.replace("/abs/", "/pdf/") + ".pdf"
                        papers.append(
                            CandidatePaper(
                                paper_id=f"arxiv:{aid.split('/')[-1]}",
                                source="arXiv",
                                title=title,
                                abstract=abstract,
                                authors=authors,
                                year=year,
                                url=aid,
                                pdf_url=pdf_url,
                                doi=str(getattr(result, "doi", "") or ""),
                            )
                        )
                        if len(papers) >= self.config.max_arxiv_results:
                            break
                except Exception as exc:
                    warnings.append(f"arXiv query '{q[:40]}' failed: {exc}")
                if len(papers) >= self.config.max_arxiv_results:
                    break
        except Exception as exc:
            warnings.append(f"arXiv client error: {exc}")
        return papers, warnings

    def fetch_semantic_scholar(self, queries: List[str]) -> Tuple[List[CandidatePaper], List[str]]:
        papers: List[CandidatePaper] = []
        warnings: List[str] = []
        seen_ids = set()
        base_search = "https://api.semanticscholar.org/graph/v1/paper/search"
        fields = "paperId,title,abstract,authors,year,url,openAccessPdf,externalIds,referenceCount"

        for q in queries[:3]:
            payload = self._request_with_backoff(
                base_search, params={"query": q, "limit": self.config.max_s2_results, "fields": fields}
            )
            if payload is None:
                warnings.append("Semantic Scholar API rate-limited or unreachable (graceful fallback active).")
                continue
            for item in payload.get("data", []) or []:
                pid = str(item.get("paperId") or "").strip()
                if not pid or pid in seen_ids:
                    continue
                seen_ids.add(pid)
                title = re.sub(r"\s+", " ", str(item.get("title") or "")).strip()
                if not title:
                    continue
                abstract = re.sub(r"\s+", " ", str(item.get("abstract") or "")).strip()
                authors = ", ".join(a.get("name", "") for a in (item.get("authors") or [])[:6] if a.get("name"))
                year = str(item.get("year") or "")
                url = str(item.get("url") or f"https://www.semanticscholar.org/paper/{pid}")
                oa_obj = item.get("openAccessPdf") or {}
                pdf_url = str(oa_obj.get("url") or "") if isinstance(oa_obj, dict) else ""
                ext_ids = item.get("externalIds") or {}
                doi = str(ext_ids.get("DOI") or "") if isinstance(ext_ids, dict) else ""
                if not pdf_url and isinstance(ext_ids, dict) and ext_ids.get("ArXiv"):
                    pdf_url = f"https://arxiv.org/pdf/{ext_ids['ArXiv']}.pdf"
                papers.append(
                    CandidatePaper(
                        paper_id=f"s2:{pid}",
                        source="Semantic Scholar",
                        title=title,
                        abstract=abstract,
                        authors=authors,
                        year=year,
                        url=url,
                        pdf_url=pdf_url,
                        doi=doi,
                    )
                )
                if len(papers) >= self.config.max_s2_results:
                    break
            if len(papers) >= self.config.max_s2_results:
                break

        for p in papers[: self.config.max_s2_ref_enrich]:
            raw_pid = p.paper_id.split("s2:", 1)[-1]
            ref_payload = self._request_with_backoff(
                f"https://api.semanticscholar.org/graph/v1/paper/{raw_pid}",
                params={"fields": "references.title,references.year,references.authors,references.externalIds"},
                max_retries=2,
            )
            if ref_payload is None:
                continue
            for idx, rr in enumerate((ref_payload.get("references") or [])[:120], start=1):
                if not isinstance(rr, dict):
                    continue
                r_title = re.sub(r"\s+", " ", str(rr.get("title") or "")).strip()
                if not r_title:
                    continue
                r_authors = ", ".join(a.get("name", "") for a in (rr.get("authors") or [])[:4] if a.get("name"))
                r_year = str(rr.get("year") or "")
                r_ext = rr.get("externalIds") or {}
                r_doi = str(r_ext.get("DOI") or "") if isinstance(r_ext, dict) else ""
                p.references.append(
                    ReferenceEntry(
                        ref_id=f"s2r{idx}",
                        raw_text=f"{r_authors} ({r_year}). {r_title}".strip(),
                        title=r_title,
                        normalized_title=normalize_text_for_matching(r_title),
                        authors=r_authors,
                        year=r_year,
                        doi=r_doi,
                    )
                )
        return papers, warnings

    def _reconstruct_openalex_abstract(self, inv_index: Optional[Dict]) -> str:
        if not isinstance(inv_index, dict) or not inv_index:
            return ""
        pos_map: Dict[int, str] = {}
        for word, positions in inv_index.items():
            if not isinstance(positions, list):
                continue
            for pos in positions:
                if isinstance(pos, int) and pos >= 0:
                    pos_map[pos] = str(word)
        if not pos_map:
            return ""
        return re.sub(r"\s+", " ", " ".join(pos_map[k] for k in sorted(pos_map))).strip()

    def fetch_openalex(self, queries: List[str]) -> Tuple[List[CandidatePaper], List[str]]:
        papers: List[CandidatePaper] = []
        warnings: List[str] = []
        seen_ids = set()
        ref_id_batches: Dict[str, List[str]] = {}
        base_url = "https://api.openalex.org/works"

        for q in queries[:3]:
            payload = self._request_with_backoff(
                base_url,
                params={
                    "search": q,
                    "per-page": self.config.max_openalex_results,
                    "mailto": "hybrid-plag-demo@academic-prototype.org",
                },
            )
            if payload is None:
                warnings.append("OpenAlex API temporarily unreachable.")
                continue
            for item in payload.get("results", []) or []:
                oid = str(item.get("id") or "").strip()
                if not oid or oid in seen_ids:
                    continue
                seen_ids.add(oid)
                title = re.sub(r"\s+", " ", str(item.get("title") or "")).strip()
                if not title:
                    continue
                abstract = self._reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
                authors = ", ".join(
                    (a.get("author") or {}).get("display_name", "")
                    for a in (item.get("authorships") or [])[:6]
                    if isinstance(a, dict) and (a.get("author") or {}).get("display_name")
                )
                year = str(item.get("publication_year") or "")
                doi_raw = str(item.get("doi") or "")
                doi = re.sub(r"^https?://doi\.org/", "", doi_raw, flags=re.I).strip()
                primary_loc = item.get("primary_location") or {}
                url = str((primary_loc.get("landing_page_url") if isinstance(primary_loc, dict) else "") or doi_raw or oid)
                best_oa = item.get("best_oa_location") or {}
                oa_info = item.get("open_access") or {}
                pdf_url = str(
                    (best_oa.get("pdf_url") if isinstance(best_oa, dict) else "")
                    or (oa_info.get("oa_url") if isinstance(oa_info, dict) else "")
                    or ""
                )
                if pdf_url and "doi.org/" in pdf_url.lower() and not pdf_url.lower().endswith(".pdf"):
                    pdf_url = ""
                cp = CandidatePaper(
                    paper_id=f"oa:{oid.split('/')[-1]}",
                    source="OpenAlex",
                    title=title,
                    abstract=abstract,
                    authors=authors,
                    year=year,
                    url=url,
                    pdf_url=pdf_url,
                    doi=doi,
                )
                papers.append(cp)
                raw_ref_urls = item.get("referenced_works") or []
                if isinstance(raw_ref_urls, list) and raw_ref_urls:
                    ref_id_batches[cp.paper_id] = [str(u).split("/")[-1] for u in raw_ref_urls[:25] if str(u).strip()]
                if len(papers) >= self.config.max_openalex_results:
                    break
            if len(papers) >= self.config.max_openalex_results:
                break

        for cp in papers[: self.config.max_oa_ref_enrich]:
            wids = ref_id_batches.get(cp.paper_id) or []
            if not wids:
                continue
            r_payload = self._request_with_backoff(
                base_url,
                params={
                    "filter": "ids.openalex:" + "|".join(wids[:25]),
                    "select": "id,title,publication_year,doi,authorships",
                    "per-page": 25,
                    "mailto": "hybrid-plag-demo@academic-prototype.org",
                },
                max_retries=2,
            )
            if r_payload is None:
                continue
            for idx, rw in enumerate(r_payload.get("results", []) or [], start=1):
                r_title = re.sub(r"\s+", " ", str(rw.get("title") or "")).strip()
                if not r_title:
                    continue
                r_year = str(rw.get("publication_year") or "")
                r_doi = re.sub(r"^https?://doi\.org/", "", str(rw.get("doi") or ""), flags=re.I).strip()
                r_auths = ", ".join(
                    (a.get("author") or {}).get("display_name", "")
                    for a in (rw.get("authorships") or [])[:4]
                    if isinstance(a, dict) and (a.get("author") or {}).get("display_name")
                )
                cp.references.append(
                    ReferenceEntry(
                        ref_id=f"oar{idx}",
                        raw_text=f"{r_auths} ({r_year}). {r_title}".strip(),
                        title=r_title,
                        normalized_title=normalize_text_for_matching(r_title),
                        authors=r_auths,
                        year=r_year,
                        doi=r_doi,
                    )
                )
        return papers, warnings

    def fetch_crossref(self, queries: List[str]) -> Tuple[List[CandidatePaper], List[str]]:
        """Phase 4: Crossref API (broad DOI metadata + reference lists, zero API key)."""
        papers: List[CandidatePaper] = []
        warnings: List[str] = []
        seen = set()
        for q in queries[:2]:
            payload = self._request_with_backoff(
                "https://api.crossref.org/works",
                params={"query": q, "rows": self.config.max_crossref_results},
            )
            if payload is None:
                warnings.append("Crossref search temporarily unreachable.")
                continue
            items = ((payload.get("message") or {}).get("items") or [])
            for it in items:
                doi = str(it.get("DOI") or "").strip()
                titles = it.get("title") or []
                title = re.sub(r"\s+", " ", str(titles[0] if titles else "")).strip()
                if not title or (doi and doi in seen):
                    continue
                if doi:
                    seen.add(doi)
                abstract = re.sub(r"<[^>]+>", " ", str(it.get("abstract") or ""))
                abstract = re.sub(r"\s+", " ", abstract).strip()
                authors = ", ".join(
                    f"{a.get('given', '')} {a.get('family', '')}".strip()
                    for a in (it.get("author") or [])[:6]
                    if isinstance(a, dict)
                )
                issued = ((it.get("issued") or {}).get("date-parts") or [[]])[0]
                year = str(issued[0]) if issued else ""
                url = str(it.get("URL") or (f"https://doi.org/{doi}" if doi else ""))
                pdf_url = ""
                for lk in it.get("link") or []:
                    if isinstance(lk, dict) and "pdf" in str(lk.get("content-type", "")).lower():
                        pdf_url = str(lk.get("URL") or "")
                        break
                refs: List[ReferenceEntry] = []
                for idx, rr in enumerate((it.get("reference") or [])[:60], start=1):
                    if not isinstance(rr, dict):
                        continue
                    r_title = str(rr.get("article-title") or rr.get("volume-title") or "").strip()
                    r_doi = str(rr.get("DOI") or "").strip()
                    r_year = str(rr.get("year") or "").strip()
                    r_auth = str(rr.get("author") or "").strip()
                    if r_title or r_doi:
                        refs.append(
                            ReferenceEntry(
                                ref_id=f"cr{idx}",
                                raw_text=f"{r_auth} ({r_year}). {r_title}".strip(),
                                title=r_title[:240],
                                normalized_title=normalize_text_for_matching(r_title),
                                authors=r_auth,
                                year=r_year,
                                doi=r_doi,
                            )
                        )
                papers.append(
                    CandidatePaper(
                        paper_id=f"crossref:{doi or len(papers)}",
                        source="Crossref",
                        title=title,
                        abstract=abstract,
                        authors=authors,
                        year=year,
                        url=url,
                        pdf_url=pdf_url,
                        doi=doi,
                        references=refs,
                    )
                )
        return papers, warnings

    def fetch_europe_pmc(self, queries: List[str]) -> Tuple[List[CandidatePaper], List[str]]:
        """Phase 4: Europe PMC open REST API (biomedical & life-science OA full-text links)."""
        papers: List[CandidatePaper] = []
        warnings: List[str] = []
        seen = set()
        for q in queries[:2]:
            payload = self._request_with_backoff(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={"query": q, "format": "json", "resultType": "core", "pageSize": self.config.max_europepmc_results},
            )
            if payload is None:
                warnings.append("Europe PMC API temporarily unreachable.")
                continue
            results = ((payload.get("resultList") or {}).get("result") or [])
            for it in results:
                eid = str(it.get("id") or "").strip()
                if not eid or eid in seen:
                    continue
                seen.add(eid)
                title = re.sub(r"\s+", " ", str(it.get("title") or "")).strip()
                if not title:
                    continue
                abstract = re.sub(r"<[^>]+>", " ", str(it.get("abstractText") or ""))
                abstract = re.sub(r"\s+", " ", abstract).strip()
                authors = str(it.get("authorString") or "")[:180]
                year = str(it.get("pubYear") or "")
                doi = str(it.get("doi") or "")
                pmcid = str(it.get("pmcid") or "")
                url = f"https://europepmc.org/article/PMC/{pmcid}" if pmcid else (f"https://doi.org/{doi}" if doi else "")
                pdf_url = f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf" if (pmcid and it.get("isOpenAccess") == "Y") else ""
                papers.append(
                    CandidatePaper(
                        paper_id=f"epmc:{eid}",
                        source="Europe PMC",
                        title=title,
                        abstract=abstract,
                        authors=authors,
                        year=year,
                        url=url,
                        pdf_url=pdf_url,
                        doi=doi,
                    )
                )
        return papers, warnings

    def fetch_core(self, queries: List[str]) -> Tuple[List[CandidatePaper], List[str]]:
        """Phase 4: CORE open-access repository API (public tier; optional API key)."""
        papers: List[CandidatePaper] = []
        warnings: List[str] = []
        seen = set()
        headers = {}
        if self.config.core_api_key:
            headers["Authorization"] = f"Bearer {self.config.core_api_key}"
        for q in queries[:2]:
            payload = self._request_with_backoff(
                "https://api.core.ac.uk/v3/search/works",
                params={"q": q, "limit": self.config.max_core_results},
                headers=headers,
                max_retries=2,
            )
            if payload is None:
                warnings.append("CORE open tier rate-limited/unavailable (other sources active).")
                continue
            for it in payload.get("results", []) or []:
                cid = str(it.get("id") or "").strip()
                if not cid or cid in seen:
                    continue
                seen.add(cid)
                title = re.sub(r"\s+", " ", str(it.get("title") or "")).strip()
                if not title:
                    continue
                abstract = re.sub(r"\s+", " ", str(it.get("abstract") or "")).strip()
                authors = ", ".join(
                    a.get("name", "") for a in (it.get("authors") or [])[:6] if isinstance(a, dict) and a.get("name")
                )
                year = str(it.get("yearPublished") or "")
                doi = str(it.get("doi") or "")
                pdf_url = str(it.get("downloadUrl") or "")
                url = str((it.get("sourceFulltextUrls") or [""])[0] or pdf_url or f"https://core.ac.uk/works/{cid}")
                papers.append(
                    CandidatePaper(
                        paper_id=f"core:{cid}",
                        source="CORE",
                        title=title,
                        abstract=abstract,
                        authors=authors,
                        year=year,
                        url=url,
                        pdf_url=pdf_url,
                        doi=doi,
                    )
                )
        return papers, warnings

    def _deduplicate_papers(self, papers: List[CandidatePaper]) -> List[CandidatePaper]:
        merged: List[CandidatePaper] = []
        for p in papers:
            p_doi = p.doi.lower().strip()
            p_ntitle = normalize_text_for_matching(p.title)
            if not p_ntitle:
                continue
            match: Optional[CandidatePaper] = None
            for ex in merged:
                if p_doi and ex.doi and p_doi == ex.doi.lower().strip():
                    match = ex
                    break
                ex_ntitle = normalize_text_for_matching(ex.title)
                if ex_ntitle and SequenceMatcher(None, p_ntitle, ex_ntitle).ratio() >= 0.88:
                    match = ex
                    break
            if match is None:
                merged.append(p)
            else:
                if p.source not in match.source:
                    match.source = f"{match.source} + {p.source}"
                if len(p.abstract) > len(match.abstract):
                    match.abstract = p.abstract
                if not match.pdf_url and p.pdf_url:
                    match.pdf_url = p.pdf_url
                if not match.doi and p.doi:
                    match.doi = p.doi
                if len(p.references) > len(match.references):
                    match.references = p.references
                if not match.authors and p.authors:
                    match.authors = p.authors
        return merged

    def _rank_candidates(self, doc: ParsedDocument, papers: List[CandidatePaper]) -> List[CandidatePaper]:
        target_tokens = set(tokenize_content_words(f"{doc.title} {doc.abstract[:600]}"))
        if not target_tokens and doc.chunks:
            target_tokens = set(tokenize_content_words(doc.chunks[0].text))

        def score(cp: CandidatePaper) -> Tuple[float, int, int]:
            c_tokens = set(tokenize_content_words(f"{cp.title} {cp.abstract[:600]}"))
            overlap = len(target_tokens & c_tokens) / max(len(target_tokens), 1)
            return (overlap, 1 if cp.pdf_url else 0, len(cp.references))

        return sorted(papers, key=score, reverse=True)

    def _download_oa_pdf(self, pdf_url: str) -> Optional[bytes]:
        if not pdf_url or not pdf_url.startswith(("http://", "https://")):
            return None
        if "arxiv.org/abs/" in pdf_url:
            pdf_url = pdf_url.replace("/abs/", "/pdf/")
            if not pdf_url.endswith(".pdf"):
                pdf_url += ".pdf"

        cache_key = hashlib.sha1(pdf_url.encode("utf-8")).hexdigest()[:20]
        cache_path = self.cache_dir / f"{cache_key}.pdf"
        if cache_path.exists() and cache_path.stat().st_size > 1024:
            try:
                data = cache_path.read_bytes()
                if data[:4] == b"%PDF":
                    return data
            except Exception:
                pass

        max_bytes = self.config.max_oa_pdf_mb * 1024 * 1024
        try:
            with self.session.get(pdf_url, stream=True, timeout=self.config.http_timeout, allow_redirects=True) as r:
                if r.status_code != 200:
                    return None
                buf = bytearray()
                for chunk in r.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        return None
                raw = bytes(buf)
                if raw[:4] != b"%PDF":
                    return None
                try:
                    cache_path.write_bytes(raw)
                except Exception:
                    pass
                return raw
        except Exception:
            return None

    def search_and_fetch(
        self,
        target_doc: ParsedDocument,
        download_oa_pdfs: bool = True,
        max_oa_pdfs: Optional[int] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[List[CandidatePaper], List[str], List[str]]:
        """Run multi-source live search, deduplicate, and download OA full-text PDFs within time budget."""
        queries = self.extract_search_queries(target_doc)
        all_warnings: List[str] = []
        raw_papers: List[CandidatePaper] = []

        if not queries:
            return [], [], ["Could not generate search queries from document content."]

        tasks = [
            ("arXiv", self.fetch_arxiv),
            ("Semantic Scholar", self.fetch_semantic_scholar),
            ("OpenAlex", self.fetch_openalex),
        ]
        if self.config.enable_extended_sources:
            tasks.extend([
                ("Crossref", self.fetch_crossref),
                ("Europe PMC", self.fetch_europe_pmc),
                ("CORE", self.fetch_core),
            ])
        self.last_sources_searched = [name for name, _ in tasks]

        if progress_cb:
            progress_cb(0.25, f"Querying {', '.join(self.last_sources_searched)} ({len(queries)} queries)...")

        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futures = {pool.submit(fn, queries): name for name, fn in tasks}
            for fut in as_completed(futures):
                src_name = futures[fut]
                try:
                    p_list, warns = fut.result()
                    raw_papers.extend(p_list)
                    all_warnings.extend(warns)
                except Exception as exc:
                    all_warnings.append(f"{src_name} source failed gracefully: {exc}")

        merged = self._deduplicate_papers(raw_papers)
        ranked = self._rank_candidates(target_doc, merged)

        oa_cap = int(max_oa_pdfs if max_oa_pdfs is not None else self.config.max_oa_pdfs_to_download)
        oa_downloaded = 0
        dl_start = time.time()

        for cp in ranked:
            if cp.abstract and len(cp.abstract.split()) >= self.config.abstract_min_words:
                abs_doc = self.parser.parse_text(
                    cp.abstract,
                    filename=f"{cp.paper_id}.txt",
                    title=cp.title,
                    authors=cp.authors,
                    min_words=self.config.abstract_min_words,
                    max_chunks=6,
                )
                cp.chunks.extend(abs_doc.chunks)

            if download_oa_pdfs and cp.pdf_url and oa_downloaded < oa_cap:
                if (time.time() - dl_start) > self.config.oa_download_time_budget_sec:
                    all_warnings.append(
                        f"OA PDF download time budget ({self.config.oa_download_time_budget_sec}s) reached after {oa_downloaded} full texts."
                    )
                    break
                if progress_cb:
                    progress_cb(
                        0.32 + 0.18 * (oa_downloaded / max(oa_cap, 1)),
                        f"Downloading OA PDF ({oa_downloaded+1}/{oa_cap}): {cp.title[:45]}...",
                    )
                pdf_bytes = self._download_oa_pdf(cp.pdf_url)
                if pdf_bytes:
                    try:
                        parsed_oa = self.parser.parse_bytes(
                            pdf_bytes,
                            filename=f"{cp.paper_id}.pdf",
                            max_chunks=self.config.max_oa_chunks_per_paper,
                        )
                        if parsed_oa.chunks:
                            cp.chunks = parsed_oa.chunks
                            cp.has_full_text = True
                        if parsed_oa.citation_sequence:
                            cp.citation_sequence = parsed_oa.citation_sequence
                        if len(parsed_oa.references) > len(cp.references):
                            cp.references = parsed_oa.references
                        oa_downloaded += 1
                    except Exception as exc:
                        cp.warnings.append(f"OA PDF parse error: {exc}")

        return ranked, queries, all_warnings


LIVE_FETCHER = LiveAcademicFetcher(CONFIG, PDF_PARSER)
print("LiveAcademicFetcher ready (arXiv + Semantic Scholar + OpenAlex + Crossref + Europe PMC + CORE).")

# =============================================================================
# CELL 7: HybridPlagiarismEngine — Exact Winnowing + 2-Stage Rerank + Spans
# =============================================================================
import hashlib
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Phase 2: Word N-Gram Winnowing Fingerprinter (independent of embeddings)
# ---------------------------------------------------------------------------
def _word_tokens_with_char_offsets(text: str) -> List[Tuple[str, int, int]]:
    """Return normalized alphanumeric word tokens with their exact character offsets."""
    tokens: List[Tuple[str, int, int]] = []
    for m in re.finditer(r"[A-Za-z0-9]+", text or ""):
        tokens.append((m.group(0).lower(), m.start(), m.end()))
    return tokens


def compute_winnow_fingerprints(
    text: str,
    n: int = 6,
    w: int = 4,
) -> List[Tuple[int, int, int]]:
    """Compute winnowed n-gram fingerprints: [(hash_int, start_char, end_char), ...].

    Implements Schleimer et al. (2003) Winnowing over word n-grams so exact/near-exact
    reuse is detected deterministically without embeddings.
    """
    toks = _word_tokens_with_char_offsets(text)
    if len(toks) < n:
        return []

    shingles: List[Tuple[int, int, int]] = []
    for i in range(len(toks) - n + 1):
        gram = " ".join(t[0] for t in toks[i : i + n])
        h = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).hexdigest(), 16)
        shingles.append((h, toks[i][1], toks[i + n - 1][2]))

    if len(shingles) <= w:
        best = min(shingles, key=lambda x: x[0])
        return [best]

    selected: List[Tuple[int, int, int]] = []
    prev_min_idx = -1
    for i in range(len(shingles) - w + 1):
        window = shingles[i : i + w]
        # Rightmost minimum breaks ties (standard winnowing invariant)
        min_val = min(x[0] for x in window)
        min_offset = max(j for j, x in enumerate(window) if x[0] == min_val)
        abs_idx = i + min_offset
        if abs_idx != prev_min_idx:
            selected.append(shingles[abs_idx])
            prev_min_idx = abs_idx
    return selected


def compute_exact_ngram_overlap(
    target_text: str,
    source_text: str,
    n: int = 6,
    w: int = 4,
) -> Dict:
    """Measure exact winnowed fingerprint containment & contiguous matched char spans."""
    t_fps = compute_winnow_fingerprints(target_text, n=n, w=w)
    s_fps = compute_winnow_fingerprints(source_text, n=n, w=w)
    if not t_fps or not s_fps:
        return {"containment": 0.0, "matched_hashes": 0, "target_spans": [], "source_spans": []}

    s_map: Dict[int, List[Tuple[int, int]]] = {}
    for h, a, b in s_fps:
        s_map.setdefault(h, []).append((a, b))

    t_matched: List[Tuple[int, int]] = []
    s_matched: List[Tuple[int, int]] = []
    matched_count = 0
    for h, a, b in t_fps:
        if h in s_map:
            matched_count += 1
            t_matched.append((a, b))
            s_matched.append(s_map[h][0])

    containment = matched_count / len(t_fps)
    return {
        "containment": float(containment),
        "matched_hashes": matched_count,
        "target_spans": merge_char_spans(t_matched, max_gap=18),
        "source_spans": merge_char_spans(s_matched, max_gap=18),
    }


def merge_char_spans(spans: List[Tuple[int, int]], max_gap: int = 6) -> List[Tuple[int, int]]:
    """Merge overlapping or adjacent (<= max_gap chars apart) intervals."""
    valid = sorted((int(a), int(b)) for a, b in spans if int(b) > int(a))
    if not valid:
        return []
    merged = [valid[0]]
    for a, b in valid[1:]:
        la, lb = merged[-1]
        if a <= lb + max_gap:
            merged[-1] = (la, max(lb, b))
        else:
            merged.append((a, b))
    return merged


def compute_text_coverage_pct(
    chunk_texts: List[str],
    chunk_spans: List[List[Tuple[int, int]]],
    excluded_spans_per_chunk: Optional[List[List[Tuple[int, int]]]] = None,
    excluded_reference_chars: int = 0,
    excluded_cited_chars: int = 0,
) -> Dict[str, float]:
    """Phase 1: Compute exact character coverage % by confirmed spans (excluding refs/quotes/optional cited)."""
    total_body_chars = 0
    eligible_chars = 0
    covered_chars = 0
    excluded_quote_chars = 0

    for idx, txt in enumerate(chunk_texts):
        c_len = len(txt)
        total_body_chars += c_len
        excl = merge_char_spans(excluded_spans_per_chunk[idx] if excluded_spans_per_chunk else [], max_gap=0)
        excl_len = sum(min(c_len, b) - max(0, a) for a, b in excl)
        excluded_quote_chars += excl_len
        eligible_chars += max(0, c_len - excl_len)

        matched = merge_char_spans(chunk_spans[idx] if idx < len(chunk_spans) else [], max_gap=0)
        for ma, mb in matched:
            ma_c = max(0, ma)
            mb_c = min(c_len, mb)
            if mb_c <= ma_c:
                continue
            overlap_excl = 0
            for ea, eb in excl:
                lo, hi = max(ma_c, ea), min(mb_c, eb)
                if hi > lo:
                    overlap_excl += hi - lo
            covered_chars += max(0, (mb_c - ma_c) - overlap_excl)

    denom = max(eligible_chars, 1)
    coverage_pct = (covered_chars / denom) * 100.0
    return {
        "coverage_pct": round(min(100.0, coverage_pct), 2),
        "covered_chars": int(covered_chars),
        "eligible_chars": int(eligible_chars),
        "total_body_chars": int(total_body_chars),
        "excluded_quote_chars": int(excluded_quote_chars),
        "excluded_reference_chars": int(excluded_reference_chars),
        "excluded_cited_chars": int(excluded_cited_chars),
    }


@dataclass
class MatchedSpan:
    """Phase 2: A merged sentence/n-gram matched span with exact character offsets on both sides."""
    target_char_start: int
    target_char_end: int
    source_char_start: int
    source_char_end: int
    target_text: str
    source_text: str
    semantic_sim: float
    exact_score: float
    lexical_jaccard: float
    reranker_score: float
    fused_score: float
    span_type: str            # "Verbatim" | "Light-edit" | "Paraphrase"
    evidence: List[str] = field(default_factory=list)


@dataclass
class ChunkMatch:
    """Comparison result for a single paragraph chunk of the target document."""
    chunk_id: str
    page_num: int
    section: str
    target_text: str
    target_citations: List[str]
    best_similarity: float
    risk_tier: str            # "high" | "moderate" | "related" | "clean"
    match_type: str           # "Verbatim" | "Light-edit" | "Paraphrase" | "Topically Related (Guard)" | "No Significant Match"
    source_category: str
    source_name: str
    source_detail: str
    source_url: str
    matched_passage: str
    matched_page: int = 1
    citation_overlap_note: str = ""
    # Phases 1-3 measured features & exact spans
    exact_match_score: float = 0.0
    reranker_score: float = 0.0
    lexical_overlap: float = 0.0
    calibrated_score: float = 0.0
    excluded_by_citation_toggle: bool = False
    has_full_text_source: bool = False
    matched_spans: List[MatchedSpan] = field(default_factory=list)
    evidence_badges: List[str] = field(default_factory=list)


@dataclass
class CandidateSummary:
    """Per-source aggregated scores combining semantic, exact, reranker, and citation signals."""
    source_id: str
    source_category: str
    source_detail: str
    title: str
    authors: str
    year: str
    url: str
    max_semantic_sim: float
    avg_semantic_sim: float
    matched_chunks: int
    source_coverage_pct: float
    bib_jaccard: float
    lcs_ratio: float
    citation_structural_score: float
    shared_refs_count: int
    has_full_text: bool = False
    max_reranker_score: float = 0.0
    max_exact_score: float = 0.0


@dataclass
class ScanResult:
    """Complete output of a hybrid plagiarism scan (Phases 0-6)."""
    target_filename: str
    target_title: str
    page_count: int
    total_chunks: int
    target_references_count: int
    target_citations_count: int
    citation_style: str

    # Executive metrics (0-100%)
    overall_risk_pct: float
    semantic_match_pct: float          # Phase 1: coverage-based % of eligible text
    legacy_sum_sim_pct: float          # Debug field: old sum(sim)/total_chunks formula
    citation_overlap_pct: float
    bibliographic_jaccard_pct: float
    citation_lcs_pct: float
    avg_semantic_sim_pct: float
    max_semantic_sim_pct: float
    fusion_mode: str

    # Risk & source breakdown
    high_risk_count: int
    moderate_risk_count: int
    related_guard_count: int
    clean_count: int
    local_match_count: int
    web_match_count: int
    local_share_pct: float
    web_share_pct: float

    # Parameters & exclusions
    threshold_used: float
    high_threshold_used: float
    used_local_corpus: bool
    used_live_web: bool
    corpus_was_empty: bool
    corpus_status_html: str
    exclusions_summary: Dict[str, int] = field(default_factory=dict)
    exclude_cited_text: bool = False

    # Source coverage & databases searched
    databases_searched: List[str] = field(default_factory=list)
    full_text_candidates_count: int = 0
    total_candidates_count: int = 0
    reference_parse_confidence: float = 0.0
    truncated: bool = False

    # Detailed artifacts
    chunk_matches: List[ChunkMatch] = field(default_factory=list)
    candidate_summaries: List[CandidateSummary] = field(default_factory=list)
    shared_references: List[Dict] = field(default_factory=list)
    search_queries: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    scan_duration_sec: float = 0.0
    vram_peak_gb: float = 0.0
    timestamp: str = ""


class HybridPlagiarismEngine:
    """Dual-layer Exact + Two-Stage Semantic/Rerank + Sentence Alignment + CitePlag detector."""

    def __init__(
        self,
        config: PlagConfig,
        model_manager: EmbeddingModelManager,
        corpus_manager: LocalCorpusManager,
        live_fetcher: LiveAcademicFetcher,
        reranker_manager: Optional[CrossEncoderRerankerManager] = None,
    ) -> None:
        self.config = config
        self.model_manager = model_manager
        self.corpus_manager = corpus_manager
        self.live_fetcher = live_fetcher
        self.reranker_manager = reranker_manager

    # ------------------------------------------------------------------
    # Layer 2 Helpers: CitePlag Bibliographic Coupling & Canonical LCS
    # ------------------------------------------------------------------
    @staticmethod
    def _references_match(r1: ReferenceEntry, r2: ReferenceEntry) -> bool:
        if r1.doi and r2.doi and r1.doi.lower().strip() == r2.doi.lower().strip():
            return True
        if r1.arxiv_id and r2.arxiv_id and r1.arxiv_id.lower().strip() == r2.arxiv_id.lower().strip():
            return True
        t1 = set(tokenize_content_words(r1.title or r1.normalized_title))
        t2 = set(tokenize_content_words(r2.title or r2.normalized_title))
        if len(t1) >= 3 and len(t2) >= 3:
            jacc = len(t1 & t2) / max(len(t1 | t2), 1)
            if jacc >= 0.68:
                return True
            if r1.year and r2.year and r1.year == r2.year:
                a1 = re.search(r"[a-z]{3,}", (r1.authors or "").lower())
                a2 = re.search(r"[a-z]{3,}", (r2.authors or "").lower())
                if a1 and a2 and a1.group(0) == a2.group(0) and jacc >= 0.40:
                    return True
        return False

    def compute_bibliographic_coupling(
        self,
        target_refs: List[ReferenceEntry],
        cand_refs: List[ReferenceEntry],
    ) -> Tuple[float, List[Tuple[ReferenceEntry, ReferenceEntry]], Dict[str, str]]:
        if not target_refs or not cand_refs:
            return 0.0, [], {}
        shared_pairs: List[Tuple[ReferenceEntry, ReferenceEntry]] = []
        matched_cand = set()
        alias_map: Dict[str, str] = {}
        for tr in target_refs:
            for c_idx, cr in enumerate(cand_refs):
                if c_idx in matched_cand:
                    continue
                if self._references_match(tr, cr):
                    matched_cand.add(c_idx)
                    shared_pairs.append((tr, cr))
                    tag = f"SHARED_{len(shared_pairs):03d}"
                    alias_map[tr.canonical_key()] = tag
                    alias_map[cr.canonical_key()] = tag
                    break
        inter = len(shared_pairs)
        union = len(target_refs) + len(cand_refs) - inter
        return (float(inter / union) if union > 0 else 0.0), shared_pairs, alias_map

    @staticmethod
    def _lcs_length(seq_a: List[str], seq_b: List[str], max_len: int = 350) -> int:
        a, b = seq_a[:max_len], seq_b[:max_len]
        m, n = len(a), len(b)
        if m == 0 or n == 0:
            return 0
        if n > m:
            a, b = b, a
            m, n = n, m
        prev = [0] * (n + 1)
        curr = [0] * (n + 1)
        for item_a in a:
            for j in range(1, n + 1):
                curr[j] = (prev[j - 1] + 1) if item_a == b[j - 1] else max(prev[j], curr[j - 1])
            prev, curr = curr, [0] * (n + 1)
        return prev[n]

    def compute_citation_lcs_ratio(
        self,
        target_seq: List[str],
        cand_seq: List[str],
        alias_map: Dict[str, str],
    ) -> float:
        if not target_seq or not cand_seq:
            return 0.0

        def map_token(tok: str) -> Optional[str]:
            if tok in alias_map:
                return alias_map[tok]
            if tok.startswith(("ay:", "doi:", "arxiv:", "tt:")):
                return tok
            return None

        t_m = [x for x in (map_token(t) for t in target_seq) if x is not None]
        c_m = [x for x in (map_token(t) for t in cand_seq) if x is not None]
        if not t_m or not c_m:
            return 0.0
        lcs = self._lcs_length(t_m, c_m)
        return float(max(0.0, min(1.0, (2.0 * lcs) / (len(t_m) + len(c_m)))))

    # ------------------------------------------------------------------
    # Measured Feature Helpers & Span Classification (Phase 1 & 2)
    # ------------------------------------------------------------------
    @staticmethod
    def _lexical_jaccard(t1: str, t2: str) -> float:
        s1 = set(tokenize_content_words(t1, min_len=3))
        s2 = set(tokenize_content_words(t2, min_len=3))
        if not s1 or not s2:
            return 0.0
        return float(len(s1 & s2) / max(len(s1 | s2), 1))

    @staticmethod
    def _ngram_containment(target_text: str, source_text: str, n: int = 4) -> float:
        t_toks = normalize_text_for_matching(target_text).split()
        s_toks = normalize_text_for_matching(source_text).split()
        if len(t_toks) < n or len(s_toks) < n:
            return 0.0
        t_ng = {tuple(t_toks[i : i + n]) for i in range(len(t_toks) - n + 1)}
        s_ng = {tuple(s_toks[i : i + n]) for i in range(len(s_toks) - n + 1)}
        return float(len(t_ng & s_ng) / max(len(t_ng), 1))

    def classify_span_from_features(
        self,
        target_span: str,
        source_span: str,
        semantic_sim: float,
        exact_score: float,
        lex_jaccard: float,
    ) -> str:
        """Classify a matched span into Verbatim / Light-edit / Paraphrase using measured features."""
        ng4 = self._ngram_containment(target_span, source_span, n=4)
        char_ratio = SequenceMatcher(
            None,
            normalize_text_for_matching(target_span),
            normalize_text_for_matching(source_span),
        ).ratio()
        if (
            ng4 >= self.config.verbatim_ngram_containment
            or char_ratio >= self.config.verbatim_char_ratio
            or exact_score >= 0.60
        ):
            return "Verbatim"
        if (
            ng4 >= self.config.light_edit_ngram_containment
            or lex_jaccard >= self.config.light_edit_lexical_jaccard
            or exact_score >= self.config.exact_hit_threshold
        ):
            return "Light-edit"
        return "Paraphrase"

    def _compute_calibrated_score(
        self,
        cosine_sim: float,
        reranker_score: float,
        exact_score: float,
        lexical_overlap: float,
    ) -> float:
        """Use calibrated logistic regression if present, else weighted feature score."""
        lr = self.config.calibrated_logreg
        if lr and lr.get("features") and lr.get("coefs"):
            feat_map = {
                "cosine_sim": cosine_sim,
                "reranker_score": reranker_score,
                "exact_score": exact_score,
                "lexical_overlap": lexical_overlap,
            }
            z = float(lr.get("intercept", 0.0))
            for fname, coef in zip(lr["features"], lr["coefs"]):
                z += float(coef) * float(feat_map.get(fname, 0.0))
            z = max(-30.0, min(30.0, z))
            return float(1.0 / (1.0 + math.exp(-z)))

        if self.config.enable_reranker and reranker_score > 0.0:
            return float(
                0.40 * cosine_sim + 0.35 * reranker_score + 0.25 * max(exact_score, lexical_overlap)
            )
        return float(max(cosine_sim, 0.60 * cosine_sim + 0.40 * exact_score))

    def _passes_similarity_guard(
        self,
        cosine_sim: float,
        exact_score: float,
        lexical_overlap: float,
        reranker_score: float,
        has_aligned_sentence: bool,
    ) -> bool:
        """Phase 1 'similarity != plagiarism' guard."""
        if not self.config.enable_similarity_guard:
            return True
        if exact_score >= self.config.exact_hit_threshold:
            return True
        if cosine_sim >= self.config.guard_override_cosine and lexical_overlap >= 0.12:
            return True
        if self.config.enable_reranker and reranker_score > 0.0:
            if reranker_score >= self.config.guard_min_reranker_prob and (
                lexical_overlap >= self.config.guard_min_lexical_overlap or has_aligned_sentence
            ):
                return True
            return False
        return bool(
            lexical_overlap >= self.config.guard_min_lexical_overlap
            or (has_aligned_sentence and lexical_overlap >= 0.10)
        )

    # ------------------------------------------------------------------
    # Phase 2: Sentence-Level Alignment & Merging inside Candidate Pairs
    # ------------------------------------------------------------------
    def _align_sentences_for_pair(
        self,
        target_text: str,
        source_text: str,
        target_sent_embs: Optional[np.ndarray],
        target_sents: List[Tuple[str, int, int]],
        source_sent_embs: Optional[np.ndarray],
        source_sents: List[Tuple[str, int, int]],
        reranker_score: float,
    ) -> List[MatchedSpan]:
        """Find aligned sentence spans and merge adjacent matched sentences."""
        exact_res = (
            compute_exact_ngram_overlap(
                target_text,
                source_text,
                n=self.config.fingerprint_ngram_n,
                w=self.config.fingerprint_window_w,
            )
            if self.config.enable_exact_layer
            else {"containment": 0.0, "target_spans": [], "source_spans": []}
        )

        raw_matches: List[Tuple[int, int, int, int, float, float, float]] = []
        # 1. Sentence-embedding alignment
        if (
            self.config.enable_sentence_alignment
            and target_sent_embs is not None
            and source_sent_embs is not None
            and len(target_sents) > 0
            and len(source_sents) > 0
        ):
            sim_mat = np.clip(np.matmul(target_sent_embs, source_sent_embs.T), 0.0, 1.0)
            for ti, (ts, ta, tb) in enumerate(target_sents):
                if len(ts.split()) < 6:
                    continue
                best_si = int(np.argmax(sim_mat[ti]))
                s_sim = float(sim_mat[ti, best_si])
                ss, sa, sb = source_sents[best_si]
                lex = self._lexical_jaccard(ts, ss)
                ex = (
                    compute_exact_ngram_overlap(ts, ss, n=min(5, self.config.fingerprint_ngram_n), w=2)["containment"]
                    if self.config.enable_exact_layer
                    else 0.0
                )
                if (
                    s_sim >= self.config.sentence_sim_threshold
                    or ex >= self.config.exact_hit_threshold
                    or (s_sim >= 0.65 and lex >= 0.30)
                ):
                    raw_matches.append((ta, tb, sa, sb, s_sim, ex, lex))

        # 2. Add exact winnowed spans not already covered by sentence alignment
        for ta, tb in exact_res["target_spans"]:
            covered = any(max(ta, m[0]) < min(tb, m[1]) for m in raw_matches)
            if not covered:
                sa, sb = exact_res["source_spans"][0] if exact_res["source_spans"] else (0, min(len(source_text), tb - ta))
                t_sub = target_text[ta:tb]
                s_sub = source_text[sa:sb]
                raw_matches.append((ta, tb, sa, sb, 0.90, exact_res["containment"], self._lexical_jaccard(t_sub, s_sub)))

        if not raw_matches:
            return []

        # Merge adjacent matched sentences into contiguous spans
        raw_matches.sort(key=lambda m: m[0])
        merged_groups: List[List[Tuple[int, int, int, int, float, float, float]]] = [[raw_matches[0]]]
        for m in raw_matches[1:]:
            prev = merged_groups[-1][-1]
            # Adjacent in target (<= 16 chars gap, e.g. whitespace/citation) and close in source
            if m[0] <= prev[1] + 16:
                merged_groups[-1].append(m)
            else:
                merged_groups.append([m])

        spans: List[MatchedSpan] = []
        for grp in merged_groups:
            ta = min(g[0] for g in grp)
            tb = max(g[1] for g in grp)
            sa = min(g[2] for g in grp)
            sb = max(g[3] for g in grp)
            t_sub = target_text[ta:tb]
            s_sub = source_text[sa:sb]
            avg_sem = float(np.mean([g[4] for g in grp]))
            max_ex = float(max(g[5] for g in grp))
            lex = self._lexical_jaccard(t_sub, s_sub)
            stype = self.classify_span_from_features(t_sub, s_sub, avg_sem, max_ex, lex)
            ev = []
            if max_ex >= self.config.exact_hit_threshold:
                ev.append("Exact")
            if avg_sem >= self.config.sentence_sim_threshold:
                ev.append("Semantic")
            if reranker_score >= self.config.reranker_accept_threshold:
                ev.append("Rerank")
            spans.append(
                MatchedSpan(
                    target_char_start=ta,
                    target_char_end=tb,
                    source_char_start=sa,
                    source_char_end=sb,
                    target_text=t_sub,
                    source_text=s_sub,
                    semantic_sim=round(avg_sem, 4),
                    exact_score=round(max_ex, 4),
                    lexical_jaccard=round(lex, 4),
                    reranker_score=round(reranker_score, 4),
                    fused_score=round(max(avg_sem, max_ex), 4),
                    span_type=stype,
                    evidence=ev or ["Semantic"],
                )
            )
        return spans

    # ------------------------------------------------------------------
    # Full Hybrid Scan Orchestration
    # ------------------------------------------------------------------
    def run_scan(
        self,
        target_doc: ParsedDocument,
        use_local_corpus: bool = True,
        use_live_web: bool = True,
        similarity_threshold: float = 0.65,
        download_oa_pdfs: bool = True,
        exclude_cited_text: Optional[bool] = None,
        max_oa_pdfs: Optional[int] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> ScanResult:
        t0 = time.time()
        warnings: List[str] = list(target_doc.warnings)
        queries: List[str] = []
        threshold = float(max(0.40, min(0.95, similarity_threshold)))
        high_thresh = float(max(threshold + 0.05, self.config.high_risk_threshold))
        eff_exclude_cited = self.config.exclude_cited_text if exclude_cited_text is None else bool(exclude_cited_text)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        corpus_empty = self.corpus_manager.is_empty()
        corpus_badge = self.corpus_manager.get_status_badge()
        effective_local = bool(use_local_corpus and not corpus_empty)
        effective_web = bool(use_live_web)
        if use_local_corpus and corpus_empty:
            warnings.append("Local Corpus is empty (Cold Start). Auto-falling back to Live Academic Search.")
            if not effective_web:
                effective_web = True
                warnings.append("Live Academic Search auto-enabled to avoid a zero-source scan.")

        if len(target_doc.chunks) > self.config.warn_target_chunk_count:
            warnings.append(
                f"Large document ({len(target_doc.chunks)} chunks) processed in full without truncation."
            )

        if not target_doc.chunks:
            warnings.append("No text chunks extracted from target document.")
            return ScanResult(
                target_filename=target_doc.filename,
                target_title=target_doc.title,
                page_count=target_doc.page_count,
                total_chunks=0,
                target_references_count=len(target_doc.references),
                target_citations_count=len(target_doc.in_text_citations),
                citation_style=target_doc.citation_style,
                overall_risk_pct=0.0,
                semantic_match_pct=0.0,
                legacy_sum_sim_pct=0.0,
                citation_overlap_pct=0.0,
                bibliographic_jaccard_pct=0.0,
                citation_lcs_pct=0.0,
                avg_semantic_sim_pct=0.0,
                max_semantic_sim_pct=0.0,
                fusion_mode="Coverage-based (empty document)",
                high_risk_count=0,
                moderate_risk_count=0,
                related_guard_count=0,
                clean_count=0,
                local_match_count=0,
                web_match_count=0,
                local_share_pct=0.0,
                web_share_pct=0.0,
                threshold_used=threshold,
                high_threshold_used=high_thresh,
                used_local_corpus=effective_local,
                used_live_web=effective_web,
                corpus_was_empty=corpus_empty,
                corpus_status_html=corpus_badge,
                warnings=warnings,
                scan_duration_sec=round(time.time() - t0, 2),
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )

        try:
            n_chunks = len(target_doc.chunks)
            target_texts = [c.text for c in target_doc.chunks]

            # 1. Stage 1: Encode target chunks (+ sentence embeddings if enabled)
            if progress_cb:
                progress_cb(0.12, f"Stage 1: Encoding {n_chunks} target chunks (BAAI/bge-m3 FP16)...")
            target_emb = self.model_manager.encode(target_texts, batch_size=self.config.batch_size, normalize=True)

            # Collect candidate passages per target chunk (up to stage1_top_k across local + web)
            per_chunk_candidates: List[List[Dict]] = [[] for _ in range(n_chunks)]
            candidate_pool: Dict[str, Dict] = {}
            databases_searched: List[str] = []

            if effective_local:
                databases_searched.append("Local ChromaDB")
                if progress_cb:
                    progress_cb(0.20, f"Searching Local ChromaDB ({self.corpus_manager.count()} chunks)...")
                local_hits_batch = self.corpus_manager.query_similar(
                    target_emb, top_k=min(self.config.stage1_top_k, max(self.config.local_top_k, 20))
                )
                for q_idx, hits in enumerate(local_hits_batch):
                    for h in hits:
                        cid = h["doc_id"]
                        if cid not in candidate_pool:
                            meta = self.corpus_manager.get_doc_metadata(cid) or {}
                            refs = [ReferenceEntry.from_dict(r) for r in (meta.get("references") or [])]
                            candidate_pool[cid] = {
                                "source_id": cid,
                                "source_category": "Local Corpus",
                                "source_detail": "ChromaDB",
                                "title": meta.get("title") or h["title"],
                                "authors": meta.get("authors") or h["authors"],
                                "year": "",
                                "url": "",
                                "references": refs,
                                "citation_sequence": list(meta.get("citation_sequence") or []),
                                "has_full_text": True,
                            }
                        per_chunk_candidates[q_idx].append(
                            {
                                "source_id": cid,
                                "source_category": "Local Corpus",
                                "source_detail": "ChromaDB",
                                "source_name": h["filename"],
                                "source_url": "",
                                "matched_passage": h["text"],
                                "matched_page": h["page_num"],
                                "similarity": float(h["similarity"]),
                                "has_full_text": True,
                            }
                        )

            if effective_web:
                web_papers, queries, web_warnings = self.live_fetcher.search_and_fetch(
                    target_doc,
                    download_oa_pdfs=download_oa_pdfs,
                    max_oa_pdfs=max_oa_pdfs,
                    progress_cb=progress_cb,
                )
                databases_searched.extend(self.live_fetcher.last_sources_searched)
                warnings.extend(web_warnings)

                web_chunk_texts: List[str] = []
                web_chunk_meta: List[Dict] = []
                for cp in web_papers:
                    if cp.paper_id not in candidate_pool:
                        candidate_pool[cp.paper_id] = {
                            "source_id": cp.paper_id,
                            "source_category": "Live Web",
                            "source_detail": cp.source,
                            "title": cp.title,
                            "authors": cp.authors,
                            "year": cp.year,
                            "url": cp.url,
                            "references": cp.references,
                            "citation_sequence": cp.citation_sequence,
                            "has_full_text": cp.has_full_text,
                        }
                    for ch in cp.chunks:
                        web_chunk_texts.append(ch.text)
                        web_chunk_meta.append(
                            {
                                "source_id": cp.paper_id,
                                "source_detail": cp.source,
                                "source_name": cp.title,
                                "source_url": cp.url,
                                "matched_passage": ch.text,
                                "matched_page": ch.page_num,
                                "has_full_text": cp.has_full_text,
                            }
                        )

                if web_chunk_texts:
                    if progress_cb:
                        progress_cb(0.55, f"Stage 1: Scoring {n_chunks} × {len(web_chunk_texts)} web passages...")
                    web_emb = self.model_manager.encode(web_chunk_texts, batch_size=self.config.batch_size, normalize=True)
                    sim_matrix = np.clip(np.matmul(target_emb, web_emb.T), 0.0, 1.0)
                    top_k_web = min(self.config.stage1_top_k, len(web_chunk_texts))
                    for q_idx in range(n_chunks):
                        row = sim_matrix[q_idx]
                        top_cols = np.argpartition(row, -top_k_web)[-top_k_web:] if top_k_web < len(row) else np.arange(len(row))
                        for col_idx in top_cols:
                            meta = web_chunk_meta[int(col_idx)]
                            per_chunk_candidates[q_idx].append(
                                {
                                    "source_id": meta["source_id"],
                                    "source_category": "Live Web",
                                    "source_detail": meta["source_detail"],
                                    "source_name": meta["source_name"],
                                    "source_url": meta["source_url"],
                                    "matched_passage": meta["matched_passage"],
                                    "matched_page": meta["matched_page"],
                                    "similarity": float(row[int(col_idx)]),
                                    "has_full_text": meta["has_full_text"],
                                }
                            )

            # 2. Exact Fingerprinting Layer (CPU, fast) & Stage-1 Top-M candidate selection
            exact_cache: Dict[Tuple[int, str], Dict] = {}
            rerank_pairs: List[Tuple[int, int, str, str]] = []  # (q_idx, cand_idx, t_text, s_text)
            for q_idx in range(n_chunks):
                cands = per_chunk_candidates[q_idx]
                cands.sort(key=lambda c: c["similarity"], reverse=True)
                # Keep top stage1_top_k
                cands = cands[: self.config.stage1_top_k]
                per_chunk_candidates[q_idx] = cands

                # Compute exact winnowing on top candidates & queue Stage 2 rerank pairs
                for c_idx, c in enumerate(cands[: self.config.stage2_rerank_top_m]):
                    ex = (
                        compute_exact_ngram_overlap(
                            target_texts[q_idx],
                            c["matched_passage"],
                            n=self.config.fingerprint_ngram_n,
                            w=self.config.fingerprint_window_w,
                        )
                        if self.config.enable_exact_layer
                        else {"containment": 0.0, "target_spans": [], "source_spans": []}
                    )
                    c["exact_score"] = float(ex["containment"])
                    c["lexical_overlap"] = self._lexical_jaccard(target_texts[q_idx], c["matched_passage"])
                    c["reranker_score"] = 0.0
                    # Only send promising candidates (sim >= 0.45 or exact hit) to cross-encoder
                    if c["similarity"] >= max(0.42, threshold - 0.20) or c["exact_score"] >= self.config.exact_hit_threshold:
                        rerank_pairs.append((q_idx, c_idx, target_texts[q_idx], c["matched_passage"]))

            # 3. Pre-compute sentence embeddings for promising pairs BEFORE unloading embedder!
            target_sent_cache: Dict[int, Tuple[List[Tuple[str, int, int]], Optional[np.ndarray]]] = {}
            source_sent_cache: Dict[str, Tuple[List[Tuple[str, int, int]], Optional[np.ndarray]]] = {}
            if self.config.enable_sentence_alignment and rerank_pairs:
                if progress_cb:
                    progress_cb(0.65, "Phase 2: Encoding sentences for fine-grained span alignment...")
                q_indices_needed = sorted({p[0] for p in rerank_pairs})
                s_texts_needed = sorted({p[3] for p in rerank_pairs})
                all_sents: List[str] = []
                t_slices: Dict[int, Tuple[int, int, List[Tuple[str, int, int]]]] = {}
                for qi in q_indices_needed:
                    sents = split_sentences_with_offsets(target_texts[qi])
                    s0 = len(all_sents)
                    all_sents.extend(s[0] for s in sents)
                    t_slices[qi] = (s0, len(all_sents), sents)
                s_slices: Dict[str, Tuple[int, int, List[Tuple[str, int, int]]]] = {}
                for st in s_texts_needed:
                    sents = split_sentences_with_offsets(st)
                    s0 = len(all_sents)
                    all_sents.extend(s[0] for s in sents)
                    s_slices[st] = (s0, len(all_sents), sents)

                if all_sents:
                    sent_embs = self.model_manager.encode(all_sents, batch_size=self.config.batch_size, normalize=True)
                    for qi, (a, b, sents) in t_slices.items():
                        target_sent_cache[qi] = (sents, sent_embs[a:b] if b > a else None)
                    for st, (a, b, sents) in s_slices.items():
                        source_sent_cache[st] = (sents, sent_embs[a:b] if b > a else None)

            # 4. Stage 2: Sequential Cross-Encoder Reranking (unload embedder -> load reranker -> unload)
            if self.config.enable_reranker and self.reranker_manager is not None and rerank_pairs:
                if progress_cb:
                    progress_cb(0.75, f"Stage 2: Re-ranking {len(rerank_pairs)} pairs with cross-encoder (FP16)...")
                if self.config.sequential_model_swapping:
                    self.model_manager.unload()
                try:
                    rr_scores = self.reranker_manager.score_pairs([(p[2], p[3]) for p in rerank_pairs])
                    for (qi, ci, _, _), rscore in zip(rerank_pairs, rr_scores):
                        per_chunk_candidates[qi][ci]["reranker_score"] = float(rscore)
                finally:
                    if self.config.sequential_model_swapping:
                        self.reranker_manager.unload()

            # 5. Select best candidate per chunk, align spans, apply guard & exclusions
            if progress_cb:
                progress_cb(0.84, "Aligning spans, applying calibrated guard & source-tied CitePlag...")

            chunk_matches: List[ChunkMatch] = []
            chunk_matched_spans_for_cov: List[List[Tuple[int, int]]] = []
            chunk_excluded_spans_for_cov: List[List[Tuple[int, int]]] = []
            excluded_cited_chars = 0

            source_stats: Dict[str, Dict] = {}
            high_count = mod_count = guard_count = clean_count = 0
            local_matches = web_matches = 0
            all_best_sims: List[float] = []
            legacy_flagged_sim_sum = 0.0

            for q_idx, chunk in enumerate(target_doc.chunks):
                cands = per_chunk_candidates[q_idx]
                excl_spans = list(chunk.quoted_spans) if self.config.exclude_quoted_text else []
                if eff_exclude_cited and chunk.has_citation:
                    excl_spans.append((0, len(chunk.text)))
                    excluded_cited_chars += len(chunk.text)
                chunk_excluded_spans_for_cov.append(excl_spans)

                if not cands:
                    all_best_sims.append(0.0)
                    clean_count += 1
                    chunk_matched_spans_for_cov.append([])
                    chunk_matches.append(
                        ChunkMatch(
                            chunk_id=chunk.chunk_id, page_num=chunk.page_num, section=chunk.section,
                            target_text=chunk.text, target_citations=chunk.citations,
                            best_similarity=0.0, risk_tier="clean", match_type="No Significant Match",
                            source_category="None", source_name="No match found", source_detail="",
                            source_url="", matched_passage="",
                            excluded_by_citation_toggle=bool(eff_exclude_cited and chunk.has_citation),
                        )
                    )
                    continue

                # Score each candidate & pick highest calibrated score
                for c in cands[: self.config.stage2_rerank_top_m]:
                    c["calibrated_score"] = self._compute_calibrated_score(
                        c["similarity"], c.get("reranker_score", 0.0),
                        c.get("exact_score", 0.0), c.get("lexical_overlap", 0.0),
                    )
                best = max(
                    cands[: self.config.stage2_rerank_top_m],
                    key=lambda c: (c.get("calibrated_score", c["similarity"]), c["similarity"]),
                )

                sim = float(best["similarity"])
                ex_score = float(best.get("exact_score", 0.0))
                rr_score = float(best.get("reranker_score", 0.0))
                lex_ov = float(best.get("lexical_overlap", 0.0))
                cal_score = float(best.get("calibrated_score", sim))
                all_best_sims.append(sim)

                # Sentence-level alignment + span merging
                t_sents, t_embs = target_sent_cache.get(q_idx, ([], None))
                s_sents, s_embs = source_sent_cache.get(best["matched_passage"], ([], None))
                aligned_spans = self._align_sentences_for_pair(
                    chunk.text, best["matched_passage"], t_embs, t_sents, s_embs, s_sents, rr_score
                )

                # Decision: exact hit OR calibrated/cosine threshold
                raw_hit = (
                    sim >= threshold
                    or ex_score >= self.config.exact_hit_threshold
                    or (self.config.calibrated_logreg is not None and cal_score >= self.config.calibrated_prob_threshold)
                )
                guard_ok = self._passes_similarity_guard(
                    sim, ex_score, lex_ov, rr_score, has_aligned_sentence=bool(aligned_spans)
                )

                if eff_exclude_cited and chunk.has_citation:
                    tier = "clean"
                    m_type = "Excluded (Cited Passage)"
                    clean_count += 1
                    chunk_matched_spans_for_cov.append([])
                elif raw_hit and not guard_ok:
                    tier = "related"
                    m_type = "Topically Related (Guard)"
                    guard_count += 1
                    chunk_matched_spans_for_cov.append([])
                elif raw_hit and guard_ok:
                    legacy_flagged_sim_sum += sim
                    if sim >= high_thresh or ex_score >= 0.50 or rr_score >= 0.80:
                        tier = "high"
                        high_count += 1
                    else:
                        tier = "moderate"
                        mod_count += 1

                    # If sentence alignment produced no sub-span yet, fall back to full chunk span
                    if not aligned_spans:
                        stype = self.classify_span_from_features(chunk.text, best["matched_passage"], sim, ex_score, lex_ov)
                        aligned_spans = [
                            MatchedSpan(
                                target_char_start=0, target_char_end=len(chunk.text),
                                source_char_start=0, source_char_end=len(best["matched_passage"]),
                                target_text=chunk.text, source_text=best["matched_passage"],
                                semantic_sim=round(sim, 4), exact_score=round(ex_score, 4),
                                lexical_jaccard=round(lex_ov, 4), reranker_score=round(rr_score, 4),
                                fused_score=round(cal_score, 4), span_type=stype,
                                evidence=["Semantic"] + (["Rerank"] if rr_score >= self.config.reranker_accept_threshold else []),
                            )
                        ]
                    m_type = aligned_spans[0].span_type
                    span_intervals = [(sp.target_char_start, sp.target_char_end) for sp in aligned_spans]
                    chunk_matched_spans_for_cov.append(span_intervals)

                    if best["source_category"] == "Local Corpus":
                        local_matches += 1
                    else:
                        web_matches += 1

                    sid = best["source_id"]
                    st = source_stats.setdefault(
                        sid, {"sims": [], "rrs": [], "exs": [], "matched_chunks": 0, "matched_chars": 0}
                    )
                    st["sims"].append(sim)
                    st["rrs"].append(rr_score)
                    st["exs"].append(ex_score)
                    st["matched_chunks"] += 1
                    st["matched_chars"] += sum(b - a for a, b in merge_char_spans(span_intervals, 0))
                else:
                    tier = "clean"
                    m_type = "No Significant Match"
                    clean_count += 1
                    chunk_matched_spans_for_cov.append([])

                ev_badges = []
                if ex_score >= self.config.exact_hit_threshold:
                    ev_badges.append("Exact")
                if sim >= threshold:
                    ev_badges.append("Semantic")
                if rr_score >= self.config.reranker_accept_threshold:
                    ev_badges.append("Rerank")

                chunk_matches.append(
                    ChunkMatch(
                        chunk_id=chunk.chunk_id, page_num=chunk.page_num, section=chunk.section,
                        target_text=chunk.text, target_citations=chunk.citations,
                        best_similarity=round(sim, 4), risk_tier=tier, match_type=m_type,
                        source_category=best["source_category"], source_name=best["source_name"],
                        source_detail=best["source_detail"], source_url=best["source_url"],
                        matched_passage=best["matched_passage"], matched_page=best["matched_page"],
                        exact_match_score=round(ex_score, 4), reranker_score=round(rr_score, 4),
                        lexical_overlap=round(lex_ov, 4), calibrated_score=round(cal_score, 4),
                        excluded_by_citation_toggle=bool(eff_exclude_cited and chunk.has_citation),
                        has_full_text_source=bool(best.get("has_full_text", False)),
                        matched_spans=aligned_spans if tier in ("high", "moderate") else [],
                        evidence_badges=ev_badges,
                    )
                )

            # 6. Phase 1 Coverage Calculation
            cov = compute_text_coverage_pct(
                target_texts,
                chunk_matched_spans_for_cov,
                excluded_spans_per_chunk=chunk_excluded_spans_for_cov,
                excluded_reference_chars=getattr(target_doc, "excluded_reference_chars", 0),
                excluded_cited_chars=excluded_cited_chars,
            )
            legacy_sum_sim_pct = (legacy_flagged_sim_sum / max(n_chunks, 1)) * 100.0
            semantic_match_pct = cov["coverage_pct"] if self.config.enable_coverage_scoring else round(legacy_sum_sim_pct, 2)

            # 7. Phase 1 Source-Tied CitePlag (only for sources with confirmed text matches!)
            candidate_summaries: List[CandidateSummary] = []
            all_shared_refs: List[Dict] = []
            best_bib_jaccard = best_lcs_ratio = best_cite_struct = 0.0
            any_citation_comparable = False
            has_target_citations = bool(target_doc.references or target_doc.in_text_citations)

            confirmed_source_ids = set(source_stats.keys())
            eligible_denom = max(cov["eligible_chars"], 1)

            for sid, info in candidate_pool.items():
                if self.config.enable_source_tied_citations and sid not in confirmed_source_ids:
                    # Only compute citations for sources that actually matched target text!
                    continue
                if sid not in confirmed_source_ids and not info.get("references"):
                    continue

                cand_refs: List[ReferenceEntry] = info["references"]
                cand_seq: List[str] = info["citation_sequence"]
                bib_jacc, shared_pairs, alias_map = self.compute_bibliographic_coupling(
                    target_doc.references, cand_refs
                )
                lcs_r = self.compute_citation_lcs_ratio(target_doc.citation_sequence, cand_seq, alias_map)
                if cand_refs and target_doc.references:
                    any_citation_comparable = True
                if cand_seq and target_doc.citation_sequence:
                    any_citation_comparable = True

                cs_score = (
                    (0.55 * bib_jacc + 0.45 * lcs_r) if (cand_refs and cand_seq)
                    else (bib_jacc if cand_refs else (lcs_r if cand_seq else 0.0))
                )
                if sid in confirmed_source_ids:
                    best_bib_jaccard = max(best_bib_jaccard, bib_jacc)
                    best_lcs_ratio = max(best_lcs_ratio, lcs_r)
                    best_cite_struct = max(best_cite_struct, cs_score)

                for tr, cr in shared_pairs[:30]:
                    all_shared_refs.append(
                        {
                            "source_title": info["title"][:90],
                            "source_category": info["source_category"],
                            "target_ref": tr.title or tr.raw_text[:140],
                            "matched_ref": cr.title or cr.raw_text[:140],
                            "year": tr.year or cr.year,
                            "doi": tr.doi or cr.doi,
                        }
                    )

                st = source_stats.get(sid, {"sims": [], "rrs": [], "exs": [], "matched_chunks": 0, "matched_chars": 0})
                src_cov_pct = (st["matched_chars"] / eligible_denom) * 100.0
                candidate_summaries.append(
                    CandidateSummary(
                        source_id=sid,
                        source_category=info["source_category"],
                        source_detail=info["source_detail"],
                        title=info["title"],
                        authors=info["authors"],
                        year=info["year"],
                        url=info["url"],
                        max_semantic_sim=float(max(st["sims"])) if st["sims"] else 0.0,
                        avg_semantic_sim=float(np.mean(st["sims"])) if st["sims"] else 0.0,
                        matched_chunks=int(st["matched_chunks"]),
                        source_coverage_pct=round(min(100.0, src_cov_pct), 2),
                        bib_jaccard=bib_jacc,
                        lcs_ratio=lcs_r,
                        citation_structural_score=cs_score,
                        shared_refs_count=len(shared_pairs),
                        has_full_text=bool(info["has_full_text"]),
                        max_reranker_score=float(max(st["rrs"])) if st["rrs"] else 0.0,
                        max_exact_score=float(max(st["exs"])) if st["exs"] else 0.0,
                    )
                )

            candidate_summaries.sort(
                key=lambda c: (c.source_coverage_pct, c.max_semantic_sim, c.citation_structural_score),
                reverse=True,
            )

            # Attach source-tied citation notes to confirmed chunk matches
            cite_map = {c.source_id: c for c in candidate_summaries}
            for cm in chunk_matches:
                if cm.risk_tier in ("high", "moderate"):
                    for c_obj in candidate_summaries:
                        if c_obj.title == cm.source_name or cm.source_name in c_obj.title:
                            if c_obj.shared_refs_count > 0:
                                cm.citation_overlap_note = f"{c_obj.shared_refs_count} shared ref(s) · LCS {c_obj.lcs_ratio*100:.0f}%"
                                if "Citation" not in cm.evidence_badges:
                                    cm.evidence_badges.append("Citation")
                            break

            # Hybrid Risk Fusion (citation modifies risk ONLY when confirmed text matches have shared refs)
            citation_overlap_pct = best_cite_struct * 100.0
            if confirmed_source_ids and has_target_citations and any_citation_comparable and citation_overlap_pct > 0.0:
                overall_risk_pct = (
                    self.config.semantic_weight * semantic_match_pct
                    + self.config.citation_weight * citation_overlap_pct
                )
                fusion_mode = f"{self.config.semantic_weight:.2f} × Coverage + {self.config.citation_weight:.2f} × Source-Tied Citation"
            else:
                overall_risk_pct = semantic_match_pct
                fusion_mode = "1.00 × Text Coverage (no source-tied citation overlap)"

            overall_risk_pct = float(max(0.0, min(100.0, overall_risk_pct)))
            total_flagged = local_matches + web_matches
            local_share = (local_matches / total_flagged * 100.0) if total_flagged > 0 else 0.0
            web_share = (web_matches / total_flagged * 100.0) if total_flagged > 0 else 0.0

            ft_count = sum(1 for info in candidate_pool.values() if info.get("has_full_text"))
            tot_cands = len(candidate_pool)
            if tot_cands > 0 and ft_count < tot_cands:
                warnings.append(
                    f"Coverage note: {ft_count} of {tot_cands} candidate sources compared at full-text level "
                    f"(remaining {tot_cands - ft_count} compared via abstract/metadata only)."
                )

            return ScanResult(
                target_filename=target_doc.filename,
                target_title=target_doc.title,
                page_count=target_doc.page_count,
                total_chunks=n_chunks,
                target_references_count=len(target_doc.references),
                target_citations_count=len(target_doc.in_text_citations),
                citation_style=target_doc.citation_style,
                overall_risk_pct=round(overall_risk_pct, 1),
                semantic_match_pct=round(semantic_match_pct, 1),
                legacy_sum_sim_pct=round(legacy_sum_sim_pct, 1),
                citation_overlap_pct=round(citation_overlap_pct, 1),
                bibliographic_jaccard_pct=round(best_bib_jaccard * 100.0, 1),
                citation_lcs_pct=round(best_lcs_ratio * 100.0, 1),
                avg_semantic_sim_pct=round(float(np.mean(all_best_sims)) * 100.0, 1) if all_best_sims else 0.0,
                max_semantic_sim_pct=round(float(np.max(all_best_sims)) * 100.0, 1) if all_best_sims else 0.0,
                fusion_mode=fusion_mode,
                high_risk_count=high_count,
                moderate_risk_count=mod_count,
                related_guard_count=guard_count,
                clean_count=clean_count,
                local_match_count=local_matches,
                web_match_count=web_matches,
                local_share_pct=round(local_share, 1),
                web_share_pct=round(web_share, 1),
                threshold_used=threshold,
                high_threshold_used=high_thresh,
                used_local_corpus=effective_local,
                used_live_web=effective_web,
                corpus_was_empty=corpus_empty,
                corpus_status_html=corpus_badge,
                exclusions_summary=cov,
                exclude_cited_text=eff_exclude_cited,
                databases_searched=list(dict.fromkeys(databases_searched)),
                full_text_candidates_count=ft_count,
                total_candidates_count=tot_cands,
                reference_parse_confidence=getattr(target_doc, "reference_parse_confidence", 0.0),
                truncated=getattr(target_doc, "truncated", False),
                chunk_matches=chunk_matches,
                candidate_summaries=candidate_summaries[:25],
                shared_references=all_shared_refs[:60],
                search_queries=queries,
                warnings=warnings,
                scan_duration_sec=round(time.time() - t0, 2),
                vram_peak_gb=round(get_vram_stats()["peak_gb"], 2),
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )
        finally:
            clear_gpu_cache()


PLAG_ENGINE = HybridPlagiarismEngine(CONFIG, MODEL_MANAGER, CORPUS_MANAGER, LIVE_FETCHER, RERANKER_MANAGER)
print("HybridPlagiarismEngine ready (Winnowing + 2-Stage Rerank + Sentence Alignment + Coverage Scoring).")

# =============================================================================
# CELL 8: ReportGenerator — Exact Span Highlights, Exclusions & Limitations
# =============================================================================
import html
import json
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class ReportGenerator:
    """Builds executive cards, Plotly charts, exact-span HTML diffs, and reproducible exports."""

    LIMITATIONS_HTML = (
        "<div style='margin-top:16px;padding:12px 16px;border-radius:10px;background:#f8fafc;"
        "border:1px solid #cbd5e1;font-size:12px;color:#334155;'>"
        "<strong>⚠️ Scope &amp; Limitations vs. Commercial Tools (Turnitin / iThenticate):</strong>"
        "<ul style='margin:6px 0 0 18px;padding:0;line-height:1.55;'>"
        "<li>Does <b>not</b> search paywalled publisher content (IEEE, Elsevier, Springer, Wiley, closed ACM).</li>"
        "<li>Does <b>not</b> search other students' prior submissions unless manually indexed into Local ChromaDB.</li>"
        "<li>Does <b>not</b> crawl the general web (blogs, GitHub, Wikipedia, commercial sites) — open scholarly APIs only.</li>"
        "<li>Some candidates expose only abstracts/metadata via public APIs; see the Full-Text Coverage note above.</li>"
        "</ul></div>"
    )

    def __init__(self, config: PlagConfig) -> None:
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _risk_palette(pct: float) -> Tuple[str, str, str]:
        if pct >= 55:
            return "CRITICAL / HIGH RISK", "#991b1b", "#fee2e2"
        if pct >= 30:
            return "HIGH / SUBSTANTIAL", "#b91c1c", "#fef2f2"
        if pct >= 15:
            return "MODERATE RISK", "#92400e", "#fef3c7"
        return "LOW RISK", "#166534", "#dcfce7"

    @staticmethod
    def render_exact_spans_html(
        text: str,
        spans: List[Tuple[int, int, str]],
        bg_color: str,
    ) -> str:
        """Highlight exact character-offset spans [(start, end, label), ...] inside text."""
        if not text:
            return "<em>No text available.</em>"
        if not spans:
            return html.escape(text)

        # Normalize and sort non-overlapping spans
        cleaned = sorted(
            ((max(0, a), min(len(text), b), lbl) for a, b, lbl in spans if b > a),
            key=lambda x: (x[0], -x[1]),
        )
        non_overlapping: List[Tuple[int, int, str]] = []
        last_end = 0
        for a, b, lbl in cleaned:
            if a < last_end:
                a = last_end
            if b > a:
                non_overlapping.append((a, b, lbl))
                last_end = b

        out: List[str] = []
        cursor = 0
        for a, b, lbl in non_overlapping:
            if a > cursor:
                out.append(html.escape(text[cursor:a]))
            seg = html.escape(text[a:b])
            out.append(
                f"<mark title='{html.escape(lbl)}' style='background:{bg_color};color:inherit;"
                f"padding:1px 3px;border-radius:3px;border-bottom:2px solid #dc2626;'>{seg}</mark>"
            )
            cursor = b
        if cursor < len(text):
            out.append(html.escape(text[cursor:]))
        return "".join(out)

    def build_summary_cards_html(self, result: ScanResult) -> str:
        label, fg, bg = self._risk_palette(result.overall_risk_pct)
        ex = result.exclusions_summary or {}
        dbs = ", ".join(result.databases_searched) if result.databases_searched else "None"

        excl_html = (
            f"Excluded from denominator: <b>{ex.get('excluded_reference_chars', 0):,}</b> ref chars · "
            f"<b>{ex.get('excluded_quote_chars', 0):,}</b> quoted chars · "
            f"<b>{ex.get('excluded_cited_chars', 0):,}</b> cited chars "
            f"(toggle={'ON' if result.exclude_cited_text else 'OFF'})"
        )

        cov_banner = (
            f"<div style='margin-top:10px;padding:8px 12px;border-radius:8px;background:#eff6ff;"
            f"border:1px solid #93c5fd;color:#1e3a8a;font-size:12px;'>"
            f"<b>🔎 Search Coverage:</b> Databases queried: <b>{html.escape(dbs)}</b> · "
            f"<b>{result.full_text_candidates_count} of {result.total_candidates_count}</b> candidate sources compared at full-text level · "
            f"Reference parse confidence: <b>{result.reference_parse_confidence:.2f}</b>"
            f"</div>"
        )

        warns_html = ""
        if result.warnings:
            items = "".join(f"<li>{html.escape(w)}</li>" for w in result.warnings[:6])
            warns_html = (
                "<div style='margin-top:10px;padding:10px 14px;border-radius:8px;"
                "background:#fffbeb;border:1px solid #f59e0b;color:#92400e;font-size:12px;'>"
                "<strong>⚠️ Pipeline Notes &amp; Coverage Warnings:</strong>"
                f"<ul style='margin:5px 0 0 18px;padding:0;'>{items}</ul></div>"
            )

        return f"""
        <div style="font-family:Inter,system-ui,-apple-system,sans-serif;color:#111827;">
          <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;">
            <div>
              <div style="font-size:17px;font-weight:700;color:#0f172a;">📄 {html.escape(result.target_title)}</div>
              <div style="font-size:12.5px;color:#475569;margin-top:2px;">
                File: <b>{html.escape(result.target_filename)}</b> · {result.page_count} page(s) ·
                {result.total_chunks} chunk(s) · {result.target_references_count} ref(s) ·
                {result.target_citations_count} citation(s) ({html.escape(result.citation_style)}) ·
                {result.scan_duration_sec:.1f}s · Peak VRAM: {result.vram_peak_gb:.2f} GB
              </div>
            </div>
            <div>{result.corpus_status_html}</div>
          </div>

          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;">
            <div style="background:{bg};border:1px solid {fg}33;border-radius:12px;padding:14px 16px;">
              <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;color:{fg};">Overall Plagiarism Risk</div>
              <div style="font-size:32px;font-weight:800;color:{fg};margin:4px 0;">{result.overall_risk_pct:.1f}%</div>
              <div style="font-size:11.5px;font-weight:700;color:{fg};">{label}</div>
              <div style="font-size:11px;color:#334155;margin-top:4px;">{html.escape(result.fusion_mode)}</div>
            </div>

            <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:12px;padding:14px 16px;">
              <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;color:#334155;">Confirmed Span Coverage</div>
              <div style="font-size:30px;font-weight:800;color:#0f172a;margin:4px 0;">{result.semantic_match_pct:.1f}%</div>
              <div style="font-size:12px;color:#475569;">
                <span style="color:#dc2626;font-weight:700;">{result.high_risk_count} High</span> ·
                <span style="color:#d97706;font-weight:700;">{result.moderate_risk_count} Mod</span> ·
                <span style="color:#6366f1;font-weight:700;">{result.related_guard_count} Guarded</span> ·
                <span style="color:#16a34a;font-weight:700;">{result.clean_count} Clean</span>
              </div>
              <div style="font-size:11px;color:#64748b;margin-top:3px;">
                {ex.get('covered_chars', 0):,} / {ex.get('eligible_chars', 0):,} eligible chars
              </div>
            </div>

            <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:12px;padding:14px 16px;">
              <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;color:#334155;">Source-Tied CitePlag</div>
              <div style="font-size:30px;font-weight:800;color:#0f172a;margin:4px 0;">{result.citation_overlap_pct:.1f}%</div>
              <div style="font-size:12px;color:#475569;">
                Bib Jaccard: <b>{result.bibliographic_jaccard_pct:.1f}%</b> ·
                Order LCS: <b>{result.citation_lcs_pct:.1f}%</b>
              </div>
              <div style="font-size:11px;color:#64748b;margin-top:3px;">Shared refs (matched sources): <b>{len(result.shared_references)}</b></div>
            </div>

            <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:12px;padding:14px 16px;">
              <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;color:#334155;">Source Breakdown (Flagged)</div>
              <div style="font-size:22px;font-weight:800;color:#0f172a;margin:6px 0;">
                <span style="color:#4f46e5;">{result.local_match_count} Local</span> /
                <span style="color:#0d9488;">{result.web_match_count} Web</span>
              </div>
              <div style="height:8px;border-radius:999px;background:#e2e8f0;overflow:hidden;display:flex;margin:6px 0;">
                <div style="width:{result.local_share_pct:.1f}%;background:#4f46e5;"></div>
                <div style="width:{result.web_share_pct:.1f}%;background:#0d9488;"></div>
              </div>
              <div style="font-size:11px;color:#64748b;">
                Local: <b>{result.local_share_pct:.0f}%</b> · Live Web: <b>{result.web_share_pct:.0f}%</b>
              </div>
            </div>
          </div>

          <div style="margin-top:8px;font-size:11.5px;color:#475569;">{excl_html}</div>
          {cov_banner}
          {warns_html}
          {self.LIMITATIONS_HTML}
        </div>
        """

    def build_distribution_chart(self, result: ScanResult) -> go.Figure:
        if not result.chunk_matches:
            fig = go.Figure()
            fig.add_annotation(text="No chunks available to plot.", showarrow=False, font=dict(size=14))
            fig.update_layout(height=320, template="plotly_white")
            return fig

        page_buckets: Dict[int, List[float]] = {}
        sec_buckets: Dict[str, List[float]] = {}
        for cm in result.chunk_matches:
            page_buckets.setdefault(cm.page_num, []).append(cm.best_similarity * 100.0)
            sec_buckets.setdefault(cm.section or "Body", []).append(cm.best_similarity * 100.0)

        pages = sorted(page_buckets.keys())
        page_labels = [f"P.{p}" for p in pages]
        page_max = [max(page_buckets[p]) for p in pages]
        sections = list(sec_buckets.keys())[:12]
        sec_max = [max(sec_buckets[s]) for s in sections]

        mod_line = result.threshold_used * 100.0
        high_line = result.high_threshold_used * 100.0

        def bar_color(val: float) -> str:
            if val >= high_line:
                return "#dc2626"
            if val >= mod_line:
                return "#f59e0b"
            return "#22c55e"

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Page-Wise Max Similarity (%)", "Section-Wise Max Similarity (%)"),
            horizontal_spacing=0.10,
        )
        fig.add_trace(
            go.Bar(x=page_labels, y=page_max, marker_color=[bar_color(v) for v in page_max]),
            row=1, col=1,
        )
        fig.add_trace(
            go.Bar(x=sections, y=sec_max, marker_color=[bar_color(v) for v in sec_max]),
            row=1, col=2,
        )
        for col_i in (1, 2):
            fig.add_hline(y=high_line, line_dash="dash", line_color="#dc2626", row=1, col=col_i)
            fig.add_hline(y=mod_line, line_dash="dot", line_color="#d97706", row=1, col=col_i)
        fig.update_yaxes(range=[0, 105], title_text="Similarity (%)", row=1, col=1)
        fig.update_yaxes(range=[0, 105], row=1, col=2)
        fig.update_xaxes(tickangle=-25, row=1, col=2)
        fig.update_layout(height=360, showlegend=False, template="plotly_white", margin=dict(l=55, r=30, t=60, b=65))
        return fig

    def build_sources_dataframe(self, result: ScanResult) -> pd.DataFrame:
        cols = [
            "Source Category", "Origin", "Title / Filename", "Comparison Level",
            "Doc Coverage %", "Max Semantic %", "Max Exact %", "Max Rerank %",
            "Matched Chunks", "Bib Jaccard %", "Citation LCS %", "Shared Refs", "URL",
        ]
        if not result.candidate_summaries:
            return pd.DataFrame(columns=cols)
        rows = [
            {
                "Source Category": c.source_category,
                "Origin": c.source_detail,
                "Title / Filename": c.title[:85],
                "Comparison Level": "Full Text" if c.has_full_text else "Abstract Only",
                "Doc Coverage %": round(c.source_coverage_pct, 1),
                "Max Semantic %": round(c.max_semantic_sim * 100.0, 1),
                "Max Exact %": round(c.max_exact_score * 100.0, 1),
                "Max Rerank %": round(c.max_reranker_score * 100.0, 1),
                "Matched Chunks": c.matched_chunks,
                "Bib Jaccard %": round(c.bib_jaccard * 100.0, 1),
                "Citation LCS %": round(c.lcs_ratio * 100.0, 1),
                "Shared Refs": c.shared_refs_count,
                "URL": c.url or "Local Corpus",
            }
            for c in result.candidate_summaries
        ]
        return pd.DataFrame(rows, columns=cols)

    def build_side_by_side_diff_html(self, result: ScanResult, show_clean: bool = False, max_items: int = 40) -> str:
        chunks = result.chunk_matches
        display = list(chunks) if show_clean else [c for c in chunks if c.risk_tier in ("high", "moderate", "related")]
        display.sort(key=lambda c: (c.risk_tier in ("high", "moderate"), c.best_similarity), reverse=True)
        display = display[:max_items]

        if not display:
            return (
                "<div style='padding:24px;text-align:center;border-radius:10px;"
                "background:#f0fdf4;border:1px solid #86efac;color:#166534;font-family:Inter,system-ui,sans-serif;'>"
                "<h3 style='margin:0 0 6px 0;'>✅ No Confirmed Plagiarism Spans Flagged</h3>"
                f"<p style='margin:0;font-size:13px;'>Checked {result.total_chunks} chunk(s). "
                "Toggle <i>Show clean/guarded chunks</i> to inspect all passages.</p></div>"
            )

        cards: List[str] = []
        for cm in display:
            sim_pct = cm.best_similarity * 100.0
            if cm.risk_tier == "high":
                border, header_bg, badge_bg, hi_bg, tier_lbl = "#ef4444", "#fef2f2", "#dc2626", "#fecaca", "HIGH RISK"
            elif cm.risk_tier == "moderate":
                border, header_bg, badge_bg, hi_bg, tier_lbl = "#f59e0b", "#fffbeb", "#d97706", "#fde68a", "MODERATE"
            elif cm.risk_tier == "related":
                border, header_bg, badge_bg, hi_bg, tier_lbl = "#818cf8", "#eef2ff", "#4f46e5", "#e0e7ff", "GUARDED (TOPIC ONLY)"
            else:
                border, header_bg, badge_bg, hi_bg, tier_lbl = "#cbd5e1", "#f8fafc", "#16a34a", "#dcfce7", "CLEAN"

            ev_html = " ".join(
                f"<span style='background:#e0f2fe;color:#0369a1;padding:2px 7px;border-radius:999px;font-size:10.5px;font-weight:700;'>{html.escape(b)}</span>"
                for b in (cm.evidence_badges or [])
            )
            level_badge = (
                "<span style='background:#dcfce7;color:#166534;padding:2px 7px;border-radius:999px;font-size:10.5px;font-weight:600;'>Full Text</span>"
                if cm.has_full_text_source
                else "<span style='background:#fef3c7;color:#92400e;padding:2px 7px;border-radius:999px;font-size:10.5px;font-weight:600;'>Abstract Only</span>"
            )

            if cm.source_url and cm.source_url.startswith(("http://", "https://")):
                source_title_html = (
                    f"<a href='{html.escape(cm.source_url)}' target='_blank' rel='noopener noreferrer' "
                    f"style='color:#0369a1;text-decoration:none;font-weight:700;'>{html.escape(cm.source_name)} ↗</a>"
                )
            else:
                source_title_html = f"<b>{html.escape(cm.source_name)}</b> (Page {cm.matched_page})"

            # Highlight EXACT merged spans on both sides (Phase 2)
            t_spans = [(sp.target_char_start, sp.target_char_end, f"{sp.span_type} ({sp.fused_score:.2f})") for sp in cm.matched_spans]
            s_spans = [(sp.source_char_start, sp.source_char_end, f"{sp.span_type} ({sp.fused_score:.2f})") for sp in cm.matched_spans]
            left_hl = self.render_exact_spans_html(cm.target_text, t_spans, hi_bg)
            right_hl = self.render_exact_spans_html(cm.matched_passage, s_spans, hi_bg)

            cards.append(
                f"""
                <div style="border:1px solid {border};border-radius:10px;overflow:hidden;margin-bottom:14px;
                            font-family:Inter,system-ui,-apple-system,sans-serif;">
                  <div style="background:{header_bg};padding:8px 14px;display:flex;flex-wrap:wrap;
                              align-items:center;justify-content:space-between;gap:8px;border-bottom:1px solid {border}55;">
                    <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
                      <span style="background:{badge_bg};color:#fff;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:800;">
                        {tier_lbl} · Sem {sim_pct:.1f}% · Ex {cm.exact_match_score*100:.0f}% · RR {cm.reranker_score*100:.0f}%
                      </span>
                      <span style="background:#fff;color:#1e293b;border:1px solid #cbd5e1;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;">
                        {html.escape(cm.match_type)}
                      </span>
                      {ev_html}
                      {level_badge}
                    </div>
                    <div style="font-size:11.5px;color:#475569;font-weight:600;">
                      Page {cm.page_num} · {html.escape(cm.section)} · <code>{html.escape(cm.chunk_id)}</code>
                    </div>
                  </div>
                  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));background:#ffffff;">
                    <div style="padding:12px 14px;border-right:1px solid #e2e8f0;">
                      <div style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748b;margin-bottom:6px;">
                        Uploaded Document Passage (Exact Matched Spans Highlighted)
                      </div>
                      <div style="font-size:13px;line-height:1.58;color:#1e293b;">{left_hl}</div>
                    </div>
                    <div style="padding:12px 14px;background:#fcfdff;">
                      <div style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748b;margin-bottom:6px;">
                        Matched Source — {source_title_html}
                      </div>
                      <div style="font-size:13px;line-height:1.58;color:#1e293b;">{right_hl}</div>
                    </div>
                  </div>
                </div>
                """
            )
        return "".join(cards)

    def export_html_report(self, result: ScanResult) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(result.target_filename).stem)[:40] or "scan"
        out_path = self.output_dir / f"plag_audit_{safe_stem}_{ts}.html"
        fig = self.build_distribution_chart(result)
        try:
            chart_html = fig.to_html(full_html=False, include_plotlyjs=True)
        except Exception:
            chart_html = "<p><em>Chart embedding unavailable.</em></p>"
        summary_html = self.build_summary_cards_html(result)
        diff_html = self.build_side_by_side_diff_html(result, show_clean=False, max_items=60)
        df = self.build_sources_dataframe(result)
        sources_table = df.to_html(index=False, border=0, classes="sources-tbl") if not df.empty else "<p>No matched sources.</p>"

        full_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8" />
<title>Plagiarism Audit Report — {html.escape(result.target_filename)}</title>
<style>
  body {{ font-family: Inter, system-ui, sans-serif; margin: 0; background: #f1f5f9; color: #0f172a; }}
  .container {{ max-width: 1200px; margin: 24px auto; padding: 28px; background: #fff; border-radius: 14px; }}
  .sources-tbl {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  .sources-tbl th {{ background: #f1f5f9; padding: 8px; text-align: left; border-bottom: 2px solid #cbd5e1; }}
  .sources-tbl td {{ padding: 7px 8px; border-bottom: 1px solid #e2e8f0; }}
</style></head><body><div class="container">
  <h1>Hybrid Academic Plagiarism Audit Report</h1>
  <div style="color:#64748b;font-size:12.5px;margin-bottom:16px;">Generated {html.escape(result.timestamp)}</div>
  {summary_html}
  <h2>Similarity Distribution</h2>{chart_html}
  <h2>Matched Sources</h2><div style="overflow-x:auto;">{sources_table}</div>
  <h2>Side-by-Side Exact Span Comparison</h2>{diff_html}
</div></body></html>"""
        out_path.write_text(full_html, encoding="utf-8")
        return str(out_path.resolve())

    def export_json_report(self, result: ScanResult) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(result.target_filename).stem)[:40] or "scan"
        out_path = self.output_dir / f"plag_audit_{safe_stem}_{ts}.json"
        out_path.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8")
        return str(out_path.resolve())


REPORT_GEN = ReportGenerator(CONFIG)
print(f"ReportGenerator initialized (exports saved to '{CONFIG.output_dir}').")

# =============================================================================
# CELL 10: Interactive Multi-Tab Gradio Web App (Public share=True Link)
# =============================================================================
import inspect
import re
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import pandas as pd
import requests


def _extract_file_path(file_obj) -> Optional[str]:
    if file_obj is None:
        return None
    if isinstance(file_obj, str):
        return file_obj
    if isinstance(file_obj, dict):
        return file_obj.get("path") or file_obj.get("name")
    return getattr(file_obj, "name", None) or getattr(file_obj, "path", None)


def _ascii_pdf_safe(text: str) -> str:
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
        "\u2026": "...", "\u2022": "*", "\ufb01": "fi", "\ufb02": "fl",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def _paraphrase_deterministically(text: str) -> str:
    swaps = [
        (r"\bpropose\b", "introduce"), (r"\bproposed\b", "introduced"),
        (r"\bmethod\b", "methodology"), (r"\bmodel\b", "architecture"),
        (r"\bmodels\b", "architectures"), (r"\bresults\b", "findings"),
        (r"\bshow\b", "demonstrate"), (r"\bshows\b", "demonstrates"),
        (r"\bperformance\b", "effectiveness"), (r"\busing\b", "utilizing"),
        (r"\bbased on\b", "grounded in"), (r"\bexperiments\b", "empirical evaluations"),
        (r"\bimportant\b", "crucial"), (r"\bsignificant\b", "substantial"),
        (r"\bsequence\b", "ordered series"), (r"\battention\b", "attentional weighting"),
        (r"\btraining\b", "optimization"), (r"\blarge\b", "extensive"),
    ]
    out = text
    for pat, repl in swaps:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return out


def _build_pdf_from_sections(out_path: Path, title: str, sections: List[Tuple[str, str]], references: List[str]) -> str:
    pdf = fitz.open()
    margin = 50
    page_w, page_h = 595, 842
    page = pdf.new_page(width=page_w, height=page_h)
    y = margin

    def write_block(text: str, fontsize: int = 10, bold: bool = False, spacing: float = 10):
        nonlocal page, y
        safe_txt = _ascii_pdf_safe(text)
        fontname = "hebo" if bold else "helv"
        for _attempt in range(3):
            rect = fitz.Rect(margin, y, page_w - margin, page_h - margin)
            rc = page.insert_textbox(rect, safe_txt, fontsize=fontsize, fontname=fontname, align=0)
            if rc >= 0:
                used = (page_h - margin - y) - rc
                y += max(fontsize * 1.5, used) + spacing
                break
            page = pdf.new_page(width=page_w, height=page_h)
            y = margin
            if len(safe_txt) > 1200:
                safe_txt = safe_txt[:1200] + "..."

    write_block(title, fontsize=15, bold=True, spacing=14)
    for heading, body in sections:
        write_block(heading, fontsize=12, bold=True, spacing=6)
        write_block(body, fontsize=10, bold=False, spacing=12)
    if references:
        write_block("References", fontsize=12, bold=True, spacing=6)
        for ref in references:
            write_block(ref, fontsize=9, bold=False, spacing=6)
    pdf.save(str(out_path))
    pdf.close()
    return str(out_path)


def handle_scan(
    doc_file,
    use_local: bool,
    use_web: bool,
    threshold: float,
    download_oa: bool,
    max_oa_pdfs: int,
    exclude_cited: bool,
    show_clean: bool,
    progress=gr.Progress(track_tqdm=False),
):
    path = _extract_file_path(doc_file)
    if not path:
        return (
            CORPUS_MANAGER.get_status_badge(),
            "<div style='padding:14px;background:#fef2f2;border:1px solid #ef4444;border-radius:8px;color:#991b1b;'>"
            "<b>⚠️ Please upload a PDF, DOCX, or TXT file first.</b></div>",
            None,
            pd.DataFrame(),
            "",
            None,
            None,
        )

    progress(0.05, desc="Parsing document (layout, references, quotes & citations)...")
    target_doc = PDF_PARSER.parse_file(path, max_chunks=CONFIG.max_target_chunks)

    result = PLAG_ENGINE.run_scan(
        target_doc=target_doc,
        use_local_corpus=bool(use_local),
        use_live_web=bool(use_web),
        similarity_threshold=float(threshold),
        download_oa_pdfs=bool(download_oa),
        exclude_cited_text=bool(exclude_cited),
        max_oa_pdfs=int(max_oa_pdfs),
        progress_cb=lambda frac, msg: progress(frac, desc=msg),
    )

    return (
        CORPUS_MANAGER.get_status_badge(),
        REPORT_GEN.build_summary_cards_html(result),
        REPORT_GEN.build_distribution_chart(result),
        REPORT_GEN.build_sources_dataframe(result),
        REPORT_GEN.build_side_by_side_diff_html(result, show_clean=bool(show_clean)),
        REPORT_GEN.export_html_report(result),
        REPORT_GEN.export_json_report(result),
    )


def handle_index_corpus(files, progress=gr.Progress(track_tqdm=False)):
    paths = [p for f in (files or []) if (p := _extract_file_path(f))]
    msg, df, badge = CORPUS_MANAGER.index_pdf_files(
        file_paths=paths,
        parser=PDF_PARSER,
        model_manager=MODEL_MANAGER,
        progress_cb=lambda frac, desc: progress(frac, desc=desc),
    )
    return badge, badge, msg, df


def handle_ingest_folder(folder_path: str, progress=gr.Progress(track_tqdm=False)):
    msg, df, badge = CORPUS_MANAGER.bulk_ingest_folder(
        folder_path=(folder_path or "").strip(),
        parser=PDF_PARSER,
        model_manager=MODEL_MANAGER,
        progress_cb=lambda frac, desc: progress(frac, desc=desc),
    )
    return badge, badge, msg, df


def handle_preindex_arxiv(arxiv_ids_text: str, progress=gr.Progress(track_tqdm=False)):
    ids = [x.strip() for x in re.split(r"[\s,;]+", arxiv_ids_text or "") if x.strip()]
    msg, df, badge = CORPUS_MANAGER.preindex_arxiv_ids(
        arxiv_ids=ids,
        parser=PDF_PARSER,
        model_manager=MODEL_MANAGER,
        progress_cb=lambda frac, desc: progress(frac, desc=desc),
    )
    return badge, badge, msg, df


def handle_refresh_corpus():
    badge = CORPUS_MANAGER.get_status_badge()
    df = CORPUS_MANAGER.list_documents_df()
    msg = f"Refreshed index: {CORPUS_MANAGER.doc_count()} document(s), {CORPUS_MANAGER.count()} chunk(s)."
    return badge, badge, msg, df


def handle_clear_corpus():
    msg, df, badge = CORPUS_MANAGER.clear_corpus()
    return badge, badge, msg, df


def handle_run_demo(index_source_locally: bool, threshold: float, progress=gr.Progress(track_tqdm=False)):
    demo_dir = Path(CONFIG.output_dir) / "demo_samples"
    demo_dir.mkdir(parents=True, exist_ok=True)
    log_lines: List[str] = []

    progress(0.08, desc="Downloading sample arXiv paper (1706.03762)...")
    sample_id = "1706.03762"
    sample_pdf_path = demo_dir / f"sample_arxiv_{sample_id}.pdf"
    source_doc: Optional[ParsedDocument] = None

    try:
        if not sample_pdf_path.exists() or sample_pdf_path.stat().st_size < 10_000:
            r = requests.get(f"https://arxiv.org/pdf/{sample_id}.pdf", headers={"User-Agent": CONFIG.user_agent}, timeout=25)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                sample_pdf_path.write_bytes(r.content)
        if sample_pdf_path.exists():
            source_doc = PDF_PARSER.parse_file(sample_pdf_path, max_chunks=45)
            if source_doc.chunks:
                log_lines.append(f"OK: Loaded arXiv paper '{source_doc.title}' ({len(source_doc.chunks)} chunks).")
    except Exception as exc:
        log_lines.append(f"WARN: Live arXiv download skipped ({exc}); using offline fallback.")

    if source_doc is None or len(source_doc.chunks) < 3:
        fallback_refs = [
            "[1] Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ICLR.",
            "[2] Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation.",
            "[3] Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. NeurIPS.",
        ]
        fallback_sections = [
            ("1. Introduction", "Recurrent neural networks, long short-term memory and gated recurrent neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation [1, 2, 3]. Numerous efforts have continued to push the boundaries of recurrent language models and encoder-decoder architectures across challenging natural language tasks."),
            ("2. Model Architecture", "The Transformer follows an encoder-decoder architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder. Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions simultaneously without recurrence [1]."),
        ]
        fb_pdf = _build_pdf_from_sections(sample_pdf_path, "Attention Is All You Need", fallback_sections, fallback_refs)
        source_doc = PDF_PARSER.parse_file(fb_pdf, max_chunks=45)
        log_lines.append("INFO: Used built-in Transformer reference paper for self-test.")

    if index_source_locally:
        progress(0.18, desc="Indexing sample source paper into Local ChromaDB...")
        ok, idx_msg = CORPUS_MANAGER.index_document(source_doc, MODEL_MANAGER)
        log_lines.append(f"{'OK' if ok else 'SKIP'}: {idx_msg}")

    c1 = source_doc.chunks[0].text
    c2 = source_doc.chunks[min(1, len(source_doc.chunks) - 1)].text
    copied_refs = [f"[{i}] {r.raw_text}" for i, r in enumerate(source_doc.references[:5], 1)] or [
        "[1] Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ICLR."
    ]
    test_sections = [
        ("Abstract", _paraphrase_deterministically(c1)),
        ("1. Related Work", "Our coastal monitoring team deployed acoustic Doppler current profilers along the estuary to measure tidal velocity. " + c2[:350]),
        ("2. Independent Control", "Water turbidity readings were recorded every fifteen minutes across a fourteen-day interval, showing elevated suspended particle concentrations following offshore wind gusts exceeding eighteen knots during spring tide cycles."),
    ]
    test_pdf_path = _build_pdf_from_sections(
        demo_dir / "student_submission_self_test.pdf",
        "Self-Test Draft: Attention Is All You Need Review",
        test_sections,
        copied_refs,
    )
    target_doc = PDF_PARSER.parse_file(test_pdf_path, max_chunks=40)
    log_lines.append(f"OK: Generated self-test PDF ({len(target_doc.chunks)} chunks).")

    result = PLAG_ENGINE.run_scan(
        target_doc=target_doc,
        use_local_corpus=bool(index_source_locally),
        use_live_web=True,
        similarity_threshold=float(threshold),
        download_oa_pdfs=True,
        progress_cb=lambda frac, msg: progress(0.28 + 0.65 * frac, desc=msg),
    )

    progress(1.0, desc="Self-test demo completed!")
    return (
        "\n".join(log_lines),
        CORPUS_MANAGER.get_status_badge(),
        CORPUS_MANAGER.get_status_badge(),
        CORPUS_MANAGER.list_documents_df(),
        REPORT_GEN.build_summary_cards_html(result),
        REPORT_GEN.build_distribution_chart(result),
        REPORT_GEN.build_sources_dataframe(result),
        REPORT_GEN.build_side_by_side_diff_html(result, show_clean=True),
        REPORT_GEN.export_html_report(result),
        REPORT_GEN.export_json_report(result),
    )


CUSTOM_CSS = """
.gradio-container { max-width: 1320px !important; margin: auto; }
.header-banner {
    background: linear-gradient(135deg, #1e293b 0%, #0f766e 100%);
    color: white; padding: 18px 24px; border-radius: 12px; margin-bottom: 12px;
}
.header-banner h1 { margin: 0 0 4px 0; font-size: 24px; color: #ffffff; }
.header-banner p { margin: 0; font-size: 13.5px; color: #e2e8f0; }
"""

blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
blocks_kwargs = {"title": "Hybrid Academic Plagiarism Detector"}
if "theme" in blocks_sig:
    blocks_kwargs["theme"] = gr.themes.Soft()
if "css" in blocks_sig:
    blocks_kwargs["css"] = CUSTOM_CSS

with gr.Blocks(**blocks_kwargs) as demo:
    gr.HTML(
        """
        <div class="header-banner">
          <h1>🛡️ Hybrid Academic Plagiarism Detector (Phases 0–6)</h1>
          <p>Exact Winnowing + 2-Stage BGE-M3 / BGE-Reranker + Sentence Alignment + Source-Tied CitePlag · PDF / DOCX / TXT</p>
        </div>
        """
    )
    global_corpus_badge = gr.HTML(value=CORPUS_MANAGER.get_status_badge())

    with gr.Tabs():
        with gr.Tab("🔍 Plagiarism Scanner"):
            with gr.Row():
                with gr.Column(scale=1):
                    scan_pdf_input = gr.File(
                        label="Upload Target Document (PDF, DOCX, or TXT)",
                        file_types=[".pdf", ".docx", ".txt"],
                        file_count="single",
                    )
                with gr.Column(scale=1):
                    use_local_cb = gr.Checkbox(value=True, label="Search Local Corpus (ChromaDB)")
                    use_web_cb = gr.Checkbox(value=True, label="Search Live Academic APIs (arXiv, S2, OpenAlex, CORE, Crossref, Europe PMC)")
                    download_oa_cb = gr.Checkbox(value=True, label="Download & parse Open-Access full-text PDFs")
                    max_oa_slider = gr.Slider(minimum=4, maximum=40, value=CONFIG.max_oa_pdfs_to_download, step=2, label="Max OA Full-Text PDFs to Download")
                    exclude_cited_cb = gr.Checkbox(value=CONFIG.exclude_cited_text, label="Exclude passages with in-text citations from plagiarism %")
                    show_clean_cb = gr.Checkbox(value=False, label="Show guarded / clean chunks in Diff Viewer")
                    threshold_slider = gr.Slider(minimum=0.45, maximum=0.90, value=CONFIG.default_threshold, step=0.01, label="Similarity Threshold")
                    scan_btn = gr.Button("🚀 Run Hybrid Plagiarism Scan", variant="primary", size="lg")

            scan_summary_html = gr.HTML()
            scan_plot = gr.Plot()
            with gr.Accordion("📋 Matched Sources Breakdown", open=True):
                scan_sources_df = gr.Dataframe(interactive=False, wrap=True)
            gr.Markdown("### 🧾 Side-by-Side Exact Span Diff Viewer")
            scan_diff_html = gr.HTML()
            with gr.Row():
                scan_html_file = gr.File(label="📥 Download HTML Audit Report")
                scan_json_file = gr.File(label="📥 Download Reproducible JSON (with Span Offsets)")

            scan_btn.click(
                fn=handle_scan,
                inputs=[scan_pdf_input, use_local_cb, use_web_cb, threshold_slider, download_oa_cb, max_oa_slider, exclude_cited_cb, show_clean_cb],
                outputs=[global_corpus_badge, scan_summary_html, scan_plot, scan_sources_df, scan_diff_html, scan_html_file, scan_json_file],
            )

        with gr.Tab("📚 Local Corpus Manager"):
            corpus_badge_tab2 = gr.HTML(value=CORPUS_MANAGER.get_status_badge())
            corpus_upload = gr.File(
                label="Upload Reference Files or ZIP Archive (PDF, DOCX, TXT, ZIP)",
                file_types=[".pdf", ".docx", ".txt", ".zip"],
                file_count="multiple",
            )
            with gr.Row():
                folder_input = gr.Textbox(label="Or Bulk-Ingest Local Folder Path", placeholder="/content/reference_pdfs")
                ingest_folder_btn = gr.Button("📁 Ingest Folder")
            with gr.Row():
                arxiv_ids_input = gr.Textbox(label="Or Pre-Index arXiv IDs (comma/space separated)", placeholder="1706.03762, 1810.04805, 2005.14165")
                preindex_arxiv_btn = gr.Button("⬇️ Fetch & Index arXiv IDs")
            with gr.Row():
                index_btn = gr.Button("📥 Index Uploaded Files / ZIP", variant="primary")
                refresh_btn = gr.Button("🔄 Refresh Table")
                clear_btn = gr.Button("🗑️ Clear Corpus", variant="stop")
            corpus_status_log = gr.Textbox(label="Indexing Log", lines=4, interactive=False)
            corpus_table = gr.Dataframe(value=CORPUS_MANAGER.list_documents_df(), interactive=False, wrap=True)

            index_btn.click(handle_index_corpus, inputs=[corpus_upload], outputs=[global_corpus_badge, corpus_badge_tab2, corpus_status_log, corpus_table])
            ingest_folder_btn.click(handle_ingest_folder, inputs=[folder_input], outputs=[global_corpus_badge, corpus_badge_tab2, corpus_status_log, corpus_table])
            preindex_arxiv_btn.click(handle_preindex_arxiv, inputs=[arxiv_ids_input], outputs=[global_corpus_badge, corpus_badge_tab2, corpus_status_log, corpus_table])
            refresh_btn.click(handle_refresh_corpus, inputs=[], outputs=[global_corpus_badge, corpus_badge_tab2, corpus_status_log, corpus_table])
            clear_btn.click(handle_clear_corpus, inputs=[], outputs=[global_corpus_badge, corpus_badge_tab2, corpus_status_log, corpus_table])

        with gr.Tab("⚡ Quick Demo / Self-Test Mode"):
            with gr.Row():
                demo_index_cb = gr.Checkbox(value=True, label="Index sample paper into Local Corpus first")
                demo_thresh_slider = gr.Slider(minimum=0.45, maximum=0.85, value=CONFIG.default_threshold, step=0.01, label="Threshold")
            demo_btn = gr.Button("▶️ Run Sample Demo (30s Self-Test)", variant="primary", size="lg")
            demo_log = gr.Textbox(label="Self-Test Log", lines=4, interactive=False)
            demo_summary_html = gr.HTML()
            demo_plot = gr.Plot()
            demo_sources_df = gr.Dataframe(interactive=False, wrap=True)
            demo_diff_html = gr.HTML()
            with gr.Row():
                demo_html_file = gr.File(label="📥 Demo HTML Report")
                demo_json_file = gr.File(label="📥 Demo JSON Export")

            demo_btn.click(
                fn=handle_run_demo,
                inputs=[demo_index_cb, demo_thresh_slider],
                outputs=[demo_log, global_corpus_badge, corpus_badge_tab2, corpus_table, demo_summary_html, demo_plot, demo_sources_df, demo_diff_html, demo_html_file, demo_json_file],
            )

print("\nLaunching Gradio Web App (inline + public .gradio.live share URL)...")
launch_sig = inspect.signature(demo.launch).parameters
launch_kwargs = {"server_name": "127.0.0.1", "server_port": 7860, "share": False, "inbrowser": True}
if "theme" not in blocks_sig and "theme" in launch_sig:
    launch_kwargs["theme"] = gr.themes.Soft()
if "css" not in blocks_sig and "css" in launch_sig:
    launch_kwargs["css"] = CUSTOM_CSS

demo.queue()
demo.launch(**launch_kwargs)
