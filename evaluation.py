"""Phase 0 Evaluation Harness for the Hybrid Academic Plagiarism Detector.

Builds a reproducible synthetic benchmark from open-access arXiv papers:
  - 30+ source papers (default 32)
  - 30+ disjoint clean negative papers (default 32)
  - Suspicious documents covering 4 attack types with exact character offsets:
      (a) verbatim     — exact multi-sentence/paragraph copy
      (b) light_edit   — controlled synonym swaps & minor word/clause reordering
      (c) paraphrase   — local open-source paraphrase model (no paid APIs),
                         with clearly tagged deterministic fallback if unavailable
      (d) buried_copy  — 1–2 copied sentences inserted inside a long clean paragraph

Metrics reported (overall and per attack type):
  - Chunk-level Precision, Recall, F1
  - Clean-document False Positive Rate (doc-level & chunk-level)
  - PAN-style character-level Precision, Recall, F1, Granularity, and PlagDet
  - PR curve & threshold calibration helpers (used starting in Phase 1)

Designed to run on Google Colab T4 (sequential GPU model loading + cache clear)
with pure-Python/NumPy metric functions that also pass local unit tests.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Default configuration (centralized, no hidden magic numbers)
# ---------------------------------------------------------------------------
DEFAULT_SOURCE_CATEGORIES = ["cs.CL", "cs.LG", "cs.CV", "cs.AI"]
DEFAULT_CLEAN_CATEGORIES = ["physics.comp-ph", "math.ST", "q-bio.QM", "econ.EM", "stat.ML"]
DEFAULT_PARAPHRASE_MODEL = "humarin/chatgpt_paraphraser_on_T5_base"
FALLBACK_PARAPHRASE_MODEL = "Vamsi/T5_Paraphrase_Paws"

ATTACK_TYPES = ("verbatim", "light_edit", "paraphrase", "buried_copy")


@dataclass
class BenchmarkConfig:
    """Configuration for synthetic benchmark construction and evaluation."""

    cache_dir: str = "./benchmark_cache"
    pdf_cache_dir: str = "./benchmark_cache/arxiv_pdfs"
    dataset_dir: str = "./benchmark_cache/dataset"
    benchmark_chroma_dir: str = "./benchmark_cache/chroma_bench_corpus"

    num_source_papers: int = 32       # >= 30 required
    num_clean_papers: int = 32        # >= 30 required
    docs_per_attack: int = 12         # 48 suspicious docs total across 4 attack types
    passages_per_doc: int = 2         # injected spans per suspicious doc
    min_passage_words: int = 40
    max_passage_words: int = 140
    min_buried_sentences: int = 1
    max_buried_sentences: int = 2
    max_clean_base_chunks: int = 12   # keep benchmark runtime tractable on Colab T4
    max_source_chunks: int = 40       # chunks indexed per source paper
    max_pdf_mb: int = 15
    http_timeout: int = 25
    random_seed: int = 42

    # Local open-source paraphrase model (no paid APIs)
    use_neural_paraphraser: bool = True
    paraphrase_model_name: str = DEFAULT_PARAPHRASE_MODEL
    paraphrase_max_new_tokens: int = 256
    paraphrase_batch_size: int = 4

    # Optional PAN evaluation match threshold for span overlap
    chunk_overlap_label_ratio: float = 0.25  # fraction of chunk chars overlapping a GT span

    def ensure_dirs(self) -> None:
        for p in (self.cache_dir, self.pdf_cache_dir, self.dataset_dir, self.benchmark_chroma_dir):
            Path(p).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class GroundTruthSpan:
    """Exact ground-truth span inside a target document."""

    doc_id: str
    attack_type: str            # verbatim | light_edit | paraphrase | buried_copy
    source_paper_id: str
    target_start: int           # inclusive char offset in target full_text
    target_end: int             # exclusive char offset in target full_text
    source_start: int = 0
    source_end: int = 0
    source_text: str = ""
    target_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GroundTruthSpan":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class PredictedSpan:
    """Predicted suspicious span returned by a detector."""

    doc_id: str
    target_start: int
    target_end: int
    score: float = 0.0
    source_id: str = ""
    match_type: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkDocument:
    """A single document in the synthetic benchmark (clean or suspicious)."""

    doc_id: str
    title: str
    text: str
    is_suspicious: bool
    attack_type: str            # "clean" | verbatim | light_edit | paraphrase | buried_copy
    base_paper_id: str
    gt_spans: List[GroundTruthSpan] = field(default_factory=list)
    references: List[str] = field(default_factory=list)
    paraphrase_backend: str = "none"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["gt_spans"] = [s.to_dict() for s in self.gt_spans]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkDocument":
        spans = [GroundTruthSpan.from_dict(s) for s in data.get("gt_spans", [])]
        return cls(
            doc_id=data["doc_id"],
            title=data.get("title", ""),
            text=data.get("text", ""),
            is_suspicious=bool(data.get("is_suspicious", False)),
            attack_type=data.get("attack_type", "clean"),
            base_paper_id=data.get("base_paper_id", ""),
            gt_spans=spans,
            references=list(data.get("references", [])),
            paraphrase_backend=data.get("paraphrase_backend", "none"),
        )


@dataclass
class BenchmarkDataset:
    """Complete serialized benchmark dataset."""

    source_papers: List[Dict[str, Any]]
    documents: List[BenchmarkDocument]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": self.metadata,
            "source_papers": self.source_papers,
            "documents": [d.to_dict() for d in self.documents],
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "BenchmarkDataset":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        docs = [BenchmarkDocument.from_dict(d) for d in raw.get("documents", [])]
        return cls(
            source_papers=list(raw.get("source_papers", [])),
            documents=docs,
            metadata=dict(raw.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Text & Attack Generators (a) verbatim, (b) light_edit, (c) paraphrase, (d) buried_copy
# ---------------------------------------------------------------------------
_LIGHT_EDIT_SYNONYMS: List[Tuple[str, str]] = [
    (r"\bpropose\b", "introduce"),
    (r"\bproposed\b", "introduced"),
    (r"\bmethod\b", "methodology"),
    (r"\bmethods\b", "techniques"),
    (r"\bapproach\b", "strategy"),
    (r"\bmodel\b", "architecture"),
    (r"\bmodels\b", "architectures"),
    (r"\bresults\b", "findings"),
    (r"\bshow\b", "demonstrate"),
    (r"\bshows\b", "demonstrates"),
    (r"\bshowed\b", "demonstrated"),
    (r"\bperformance\b", "effectiveness"),
    (r"\bimprove\b", "enhance"),
    (r"\bimproves\b", "enhances"),
    (r"\bimproved\b", "enhanced"),
    (r"\busing\b", "utilizing"),
    (r"\bused\b", "employed"),
    (r"\bbased on\b", "grounded in"),
    (r"\bexperiments\b", "empirical evaluations"),
    (r"\bevaluate\b", "assess"),
    (r"\bevaluated\b", "assessed"),
    (r"\bimportant\b", "crucial"),
    (r"\bsignificant\b", "substantial"),
    (r"\bsignificantly\b", "substantially"),
    (r"\blarge\b", "extensive"),
    (r"\bsmall\b", "compact"),
    (r"\bhowever\b", "nevertheless"),
    (r"\btherefore\b", "consequently"),
    (r"\bfurthermore\b", "moreover"),
    (r"\bachieve\b", "attain"),
    (r"\bachieves\b", "attains"),
    (r"\bachieved\b", "attained"),
    (r"\bcompare\b", "contrast"),
    (r"\breduce\b", "decrease"),
    (r"\breduces\b", "decreases"),
    (r"\bincrease\b", "elevate"),
    (r"\bincreases\b", "elevates"),
    (r"\bproblem\b", "challenge"),
    (r"\bdata\b", "dataset"),
    (r"\btask\b", "objective"),
    (r"\btasks\b", "objectives"),
    (r"\btraining\b", "optimization"),
    (r"\blearning\b", "modeling"),
    (r"\baccurate\b", "precise"),
    (r"\baccuracy\b", "precision"),
    (r"\befficient\b", "cost-effective"),
    (r"\beffective\b", "capable"),
]


def split_sentences(text: str) -> List[str]:
    """Split English academic prose into sentences while avoiding common abbreviations."""
    if not text or not text.strip():
        return []
    protected = re.sub(
        r"\b(e\.g|i\.e|et al|Fig|Figs|Eq|Eqs|Sec|Vol|No|Dr|Prof|vs|cf|al|approx)\.",
        lambda m: m.group(0).replace(".", "<DOT>"),
        text.strip(),
        flags=re.IGNORECASE,
    )
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.replace("<DOT>", ".").strip()]


def _preserve_case_replace(match: re.Match, replacement: str) -> str:
    src = match.group(0)
    if src.isupper():
        return replacement.upper()
    if src[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def generate_light_edit(text: str, rng: random.Random, swap_prob: float = 0.75) -> str:
    """Attack (b): controlled synonym substitution + light clause/sentence reordering."""
    out = text
    for pattern, repl in _LIGHT_EDIT_SYNONYMS:
        if rng.random() <= swap_prob:
            out = re.sub(
                pattern,
                lambda m, r=repl: _preserve_case_replace(m, r),
                out,
                flags=re.IGNORECASE,
            )
    # Lightly swap two adjacent sentences when >= 3 sentences exist
    sents = split_sentences(out)
    if len(sents) >= 3 and rng.random() < 0.7:
        i = rng.randint(0, len(sents) - 2)
        sents[i], sents[i + 1] = sents[i + 1], sents[i]
        out = " ".join(sents)
    # Optional leading discourse tweak
    if "," in out and rng.random() < 0.4:
        first_comma = out.find(",")
        if 8 < first_comma < 38:
            # swap gentle transition word if present
            out = re.sub(r"^In this paper,", "In the present study,", out, count=1)
            out = re.sub(r"^We note that", "It is observed that", out, count=1)
    return re.sub(r"\s+", " ", out).strip()


def generate_rule_based_paraphrase(text: str, rng: random.Random) -> str:
    """Deterministic fallback paraphraser used ONLY if local neural model is unavailable."""
    out = generate_light_edit(text, rng, swap_prob=0.95)
    sents = split_sentences(out)
    rewritten: List[str] = []
    prefixes = [
        "Specifically, ",
        "Notably, ",
        "In particular, ",
        "From an empirical standpoint, ",
        "More broadly, ",
    ]
    for idx, s in enumerate(sents):
        s_clean = s.strip()
        # Basic active->passive/framing rewrites
        s_clean = re.sub(
            r"^We\s+(demonstrate|introduce|observe|find|confirm)\s+that\s+",
            lambda m: f"The authors {m.group(1)} that ",
            s_clean,
        )
        s_clean = re.sub(
            r"^Our\s+(architecture|methodology|findings|analysis|results)\s+",
            lambda m: f"The presented {m.group(1)} ",
            s_clean,
        )
        if idx == 1 and len(s_clean) > 30 and rng.random() < 0.8:
            s_clean = rng.choice(prefixes) + s_clean[0].lower() + s_clean[1:]
        rewritten.append(s_clean)
    if len(rewritten) >= 2:
        rewritten = rewritten[1:] + [rewritten[0]]
    return re.sub(r"\s+", " ", " ".join(rewritten)).strip()


class LocalParaphraser:
    """Wraps a local open-source T5 paraphraser (no paid APIs) with GPU cleanup."""

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.backend_name = "rule_based_fallback"
        self._tokenizer = None
        self._model = None
        self._device = "cpu"

    def load(self) -> str:
        if not self.config.use_neural_paraphraser:
            self.backend_name = "rule_based_fallback (disabled in config)"
            return self.backend_name
        if self._model is not None:
            return self.backend_name
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            for model_id in (self.config.paraphrase_model_name, FALLBACK_PARAPHRASE_MODEL):
                try:
                    tok = AutoTokenizer.from_pretrained(model_id)
                    kwargs: Dict[str, Any] = {}
                    if self._device == "cuda":
                        kwargs["torch_dtype"] = torch.float16
                    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id, **kwargs).to(self._device)
                    mdl.eval()
                    self._tokenizer = tok
                    self._model = mdl
                    self.backend_name = model_id
                    break
                except Exception:
                    continue
        except Exception:
            self.backend_name = "rule_based_fallback (transformers unavailable)"
        return self.backend_name

    def paraphrase_batch(self, texts: Sequence[str], rng: random.Random) -> Tuple[List[str], str]:
        """Paraphrase texts sentence-by-sentence via local model or tagged fallback."""
        backend = self.load()
        if self._model is None or self._tokenizer is None:
            return [generate_rule_based_paraphrase(t, rng) for t in texts], backend

        import torch

        outputs: List[str] = []
        for passage in texts:
            sents = split_sentences(passage)
            if not sents:
                outputs.append(generate_rule_based_paraphrase(passage, rng))
                continue
            para_sents: List[str] = []
            bs = max(1, int(self.config.paraphrase_batch_size))
            with torch.no_grad():
                for start in range(0, len(sents), bs):
                    chunk = sents[start : start + bs]
                    prompts = [f"paraphrase: {s}" for s in chunk]
                    enc = self._tokenizer(
                        prompts,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt",
                    ).to(self._device)
                    gen = self._model.generate(
                        **enc,
                        max_new_tokens=self.config.paraphrase_max_new_tokens,
                        do_sample=True,
                        top_p=0.92,
                        top_k=50,
                        temperature=0.8,
                        repetition_penalty=1.15,
                    )
                    decoded = self._tokenizer.batch_decode(gen, skip_special_tokens=True)
                    for orig, dec in zip(chunk, decoded):
                        d_clean = re.sub(r"\s+", " ", dec).strip()
                        para_sents.append(d_clean if len(d_clean.split()) >= 4 else orig)
            outputs.append(" ".join(para_sents))
        return outputs, backend

    def unload(self) -> None:
        """Free GPU memory before loading embedding or reranker models."""
        self._model = None
        self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def insert_span_with_offset(
    paragraphs: List[str],
    insert_para_idx: int,
    injected_text: str,
    bury_inside_paragraph: bool = False,
) -> Tuple[str, int, int]:
    """Build full text from paragraphs, insert text, and return exact (full_text, start, end)."""
    out_paras = list(paragraphs)
    if not out_paras:
        out_paras = [""]

    idx = max(0, min(insert_para_idx, len(out_paras) - 1 if bury_inside_paragraph else len(out_paras)))

    if bury_inside_paragraph:
        base_para = out_paras[idx]
        sents = split_sentences(base_para)
        if len(sents) >= 2:
            mid = len(sents) // 2
            prefix = " ".join(sents[:mid]).strip()
            suffix = " ".join(sents[mid:]).strip()
            new_para = f"{prefix} {injected_text.strip()} {suffix}".strip()
            offset_in_para = len(prefix) + 1
        else:
            prefix = base_para.strip()
            new_para = f"{prefix} {injected_text.strip()}".strip() if prefix else injected_text.strip()
            offset_in_para = (len(prefix) + 1) if prefix else 0
        out_paras[idx] = new_para
        full_text = "\n\n".join(out_paras)
        para_start = sum(len(p) + 2 for p in out_paras[:idx])
        start = para_start + offset_in_para
        end = start + len(injected_text.strip())
        return full_text, start, end

    # Standalone inserted paragraph
    inj = injected_text.strip()
    out_paras.insert(idx, inj)
    full_text = "\n\n".join(out_paras)
    start = sum(len(p) + 2 for p in out_paras[:idx])
    end = start + len(inj)
    return full_text, start, end


def build_synthetic_benchmark_from_papers(
    source_papers: List[Dict[str, Any]],
    clean_papers: List[Dict[str, Any]],
    config: BenchmarkConfig,
    paraphraser: Optional[LocalParaphraser] = None,
) -> BenchmarkDataset:
    """Create BenchmarkDataset with 4 attack types & exact ground-truth character offsets.

    Each item in source_papers / clean_papers is a dict:
        {"paper_id": str, "title": str, "paragraphs": List[str], "references": List[str]}
    """
    rng = random.Random(config.random_seed)
    documents: List[BenchmarkDocument] = []

    valid_sources = [p for p in source_papers if p.get("paragraphs")]
    valid_clean = [p for p in clean_papers if p.get("paragraphs")]
    if not valid_sources or not valid_clean:
        raise ValueError("Need non-empty source_papers and clean_papers with extracted paragraphs.")

    # 1. Clean negative documents (zero ground-truth spans)
    for idx, cp in enumerate(valid_clean):
        paras = list(cp["paragraphs"][: config.max_clean_base_chunks])
        full_text = "\n\n".join(paras)
        documents.append(
            BenchmarkDocument(
                doc_id=f"clean_{idx:03d}",
                title=cp.get("title", f"Clean Paper {idx}"),
                text=full_text,
                is_suspicious=False,
                attack_type="clean",
                base_paper_id=cp["paper_id"],
                gt_spans=[],
                references=list(cp.get("references", [])),
            )
        )

    # Helper to sample a source passage of appropriate word length
    def sample_source_passage(src_paper: Dict[str, Any], sentence_slice: bool = False) -> Tuple[str, int, int]:
        paras = src_paper["paragraphs"]
        src_full = "\n\n".join(paras)
        candidates = [
            p for p in paras
            if config.min_passage_words <= len(p.split()) <= config.max_passage_words
        ]
        chosen = rng.choice(candidates) if candidates else max(paras, key=lambda s: len(s.split()))
        if sentence_slice:
            sents = split_sentences(chosen)
            if len(sents) >= 2:
                k = rng.randint(config.min_buried_sentences, min(config.max_buried_sentences, len(sents)))
                start_i = rng.randint(0, len(sents) - k)
                chosen = " ".join(sents[start_i : start_i + k]).strip()
        pos = src_full.find(chosen)
        if pos < 0:
            pos = 0
        return chosen.strip(), pos, pos + len(chosen.strip())

    # Pre-plan all paraphrase passages so GPU model loads ONCE and unloads immediately
    planned_jobs: List[Tuple[str, int, Dict[str, Any], List[Tuple[Dict[str, Any], str, int, int]]]] = []
    para_texts_to_rewrite: List[str] = []
    para_job_slots: List[Tuple[int, int]] = []

    for attack in ATTACK_TYPES:
        for d_idx in range(config.docs_per_attack):
            base = valid_clean[(d_idx + ATTACK_TYPES.index(attack) * 7) % len(valid_clean)]
            picks: List[Tuple[Dict[str, Any], str, int, int]] = []
            used_src = set()
            for p_idx in range(config.passages_per_doc):
                for _ in range(10):
                    sp = rng.choice(valid_sources)
                    if sp["paper_id"] not in used_src or len(valid_sources) <= p_idx:
                        used_src.add(sp["paper_id"])
                        break
                txt, s0, s1 = sample_source_passage(sp, sentence_slice=(attack == "buried_copy"))
                picks.append((sp, txt, s0, s1))
                if attack == "paraphrase":
                    para_texts_to_rewrite.append(txt)
                    para_job_slots.append((len(planned_jobs), p_idx))
            planned_jobs.append((attack, d_idx, base, picks))

    # Generate all paraphrases in one pass, then free GPU VRAM
    paraphrase_map: Dict[Tuple[int, int], str] = {}
    paraphrase_backend = "none"
    if para_texts_to_rewrite:
        if paraphraser is None:
            paraphraser = LocalParaphraser(config)
        rewritten, paraphrase_backend = paraphraser.paraphrase_batch(para_texts_to_rewrite, rng)
        for slot, rw_txt in zip(para_job_slots, rewritten):
            paraphrase_map[slot] = rw_txt
        paraphraser.unload()

    # Build final suspicious documents with exact offsets (multiple insertions adjust cleanly)
    for job_idx, (attack, d_idx, base, picks) in enumerate(planned_jobs):
        base_paras = list(base["paragraphs"][: config.max_clean_base_chunks])
        if len(base_paras) < 3:
            base_paras = base_paras + [" ".join(base_paras[-1].split())] if base_paras else [""]

        doc_id = f"{attack}_{d_idx:03d}"
        cur_paras = list(base_paras)
        # Track injected marker tokens -> exact span payload so sequential shifts never corrupt offsets
        placeholder_payloads: List[Tuple[str, GroundTruthSpan]] = []

        for p_idx, (sp, src_txt, s0, s1) in enumerate(picks):
            if attack == "verbatim":
                injected = src_txt
            elif attack == "light_edit":
                injected = generate_light_edit(src_txt, rng)
            elif attack == "paraphrase":
                injected = paraphrase_map.get((job_idx, p_idx), generate_rule_based_paraphrase(src_txt, rng))
            elif attack == "buried_copy":
                injected = src_txt
            else:
                injected = src_txt

            token = f"__PLAG_MARK_{job_idx}_{p_idx}__"
            bury = attack == "buried_copy"
            if bury:
                # Choose distinct long paragraph for burying
                long_idxs = [i for i, pp in enumerate(cur_paras) if len(pp.split()) >= 50]
                ins_i = long_idxs[p_idx % len(long_idxs)] if long_idxs else (p_idx % len(cur_paras))
            else:
                ins_i = min(len(cur_paras), max(1, (p_idx + 1) * (len(cur_paras) // (len(picks) + 1))))

            new_full, _, _ = insert_span_with_offset(cur_paras, ins_i, token, bury_inside_paragraph=bury)
            cur_paras = new_full.split("\n\n")
            gt = GroundTruthSpan(
                doc_id=doc_id,
                attack_type=attack,
                source_paper_id=sp["paper_id"],
                target_start=0,
                target_end=0,
                source_start=s0,
                source_end=s1,
                source_text=src_txt,
                target_text=injected.strip(),
            )
            placeholder_payloads.append((token, gt))

        # Replace placeholders sequentially and record EXACT character offsets
        assembled = "\n\n".join(cur_paras)
        gt_spans: List[GroundTruthSpan] = []
        for token, gt in placeholder_payloads:
            pos = assembled.find(token)
            if pos < 0:
                continue
            assembled = assembled[:pos] + gt.target_text + assembled[pos + len(token) :]
            gt.target_start = pos
            gt.target_end = pos + len(gt.target_text)
            assert assembled[gt.target_start : gt.target_end] == gt.target_text
            gt_spans.append(gt)

        documents.append(
            BenchmarkDocument(
                doc_id=doc_id,
                title=f"[{attack}] {base.get('title', base['paper_id'])}",
                text=assembled,
                is_suspicious=True,
                attack_type=attack,
                base_paper_id=base["paper_id"],
                gt_spans=gt_spans,
                references=list(base.get("references", [])),
                paraphrase_backend=paraphrase_backend if attack == "paraphrase" else "none",
            )
        )

    return BenchmarkDataset(
        source_papers=valid_sources,
        documents=documents,
        metadata={
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "num_source_papers": len(valid_sources),
            "num_clean_docs": len(valid_clean),
            "num_suspicious_docs": sum(1 for d in documents if d.is_suspicious),
            "docs_per_attack": config.docs_per_attack,
            "passages_per_doc": config.passages_per_doc,
            "paraphrase_backend": paraphrase_backend,
            "random_seed": config.random_seed,
        },
    )


# ---------------------------------------------------------------------------
# arXiv Downloader with Disk Caching (for Colab runs)
# ---------------------------------------------------------------------------
def download_arxiv_benchmark_papers(
    config: BenchmarkConfig,
    pdf_parser: Any,
    source_categories: Sequence[str] = DEFAULT_SOURCE_CATEGORIES,
    clean_categories: Sequence[str] = DEFAULT_CLEAN_CATEGORIES,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Download & parse 30+ source and 30+ disjoint clean arXiv PDFs with disk caching."""
    import arxiv
    import requests

    config.ensure_dirs()
    pdf_dir = Path(config.pdf_cache_dir)
    meta_cache = Path(config.cache_dir) / "arxiv_meta_cache.json"
    session = requests.Session()
    session.headers.update({"User-Agent": "HybridPlagBenchmark/1.0 (academic research evaluation)"})

    cached_meta: Dict[str, Dict[str, Any]] = {}
    if meta_cache.exists():
        try:
            cached_meta = json.loads(meta_cache.read_text(encoding="utf-8"))
        except Exception:
            cached_meta = {}

    def _fetch_group(categories: Sequence[str], target_n: int, exclude_ids: set, label: str) -> List[Dict[str, Any]]:
        collected: List[Dict[str, Any]] = []
        seen = set(exclude_ids)
        client = arxiv.Client(page_size=25, delay_seconds=1.5, num_retries=3)
        per_cat = max(12, math.ceil((target_n * 1.6) / max(len(categories), 1)))

        for cat in categories:
            if len(collected) >= target_n:
                break
            search = arxiv.Search(
                query=f"cat:{cat}",
                max_results=per_cat,
                sort_by=arxiv.SortCriterion.SubmittedDate,
            )
            try:
                results = list(client.results(search))
            except Exception as exc:
                print(f"[WARN] arXiv search failed for {cat}: {exc}")
                continue

            for res in results:
                if len(collected) >= target_n:
                    break
                aid = str(res.entry_id).rstrip("/").split("/")[-1]
                base_aid = re.sub(r"v\d+$", "", aid)
                if base_aid in seen:
                    continue
                seen.add(base_aid)

                pdf_path = pdf_dir / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', base_aid)}.pdf"
                if not pdf_path.exists() or pdf_path.stat().st_size < 5000:
                    pdf_url = str(getattr(res, "pdf_url", "") or f"https://arxiv.org/pdf/{aid}.pdf")
                    if "arxiv.org/abs/" in pdf_url:
                        pdf_url = pdf_url.replace("/abs/", "/pdf/") + ".pdf"
                    ok = False
                    for attempt in range(3):
                        try:
                            with session.get(pdf_url, stream=True, timeout=config.http_timeout) as r:
                                if r.status_code == 200:
                                    buf = bytearray()
                                    for ch in r.iter_content(65536):
                                        if ch:
                                            buf.extend(ch)
                                            if len(buf) > config.max_pdf_mb * 1024 * 1024:
                                                buf = bytearray()
                                                break
                                    if buf[:4] == b"%PDF":
                                        pdf_path.write_bytes(bytes(buf))
                                        ok = True
                                        break
                                elif r.status_code in (429, 503):
                                    time.sleep(2.0 * (attempt + 1))
                        except Exception:
                            time.sleep(1.5 * (attempt + 1))
                    if not ok:
                        continue

                try:
                    parsed = pdf_parser.parse_file(pdf_path, max_chunks=config.max_source_chunks)
                except Exception:
                    continue

                paras = [
                    c.text.strip()
                    for c in parsed.chunks
                    if config.min_passage_words <= c.word_count <= 260
                ]
                if len(paras) < 4:
                    continue

                entry = {
                    "paper_id": f"arxiv:{base_aid}",
                    "title": re.sub(r"\s+", " ", str(res.title or parsed.title)).strip(),
                    "pdf_path": str(pdf_path),
                    "paragraphs": paras[: config.max_source_chunks],
                    "references": [r.raw_text for r in parsed.references[:80]],
                    "category": cat,
                }
                collected.append(entry)
                cached_meta[base_aid] = {"title": entry["title"], "category": cat, "pdf_path": str(pdf_path)}
                if progress_cb:
                    progress_cb(
                        min(1.0, len(collected) / max(target_n, 1)),
                        f"[{label}] Downloaded & parsed {len(collected)}/{target_n}: {base_aid}",
                    )

        try:
            meta_cache.write_text(json.dumps(cached_meta, indent=2), encoding="utf-8")
        except Exception:
            pass
        return collected

    sources = _fetch_group(source_categories, config.num_source_papers, set(), "Sources")
    used_ids = {p["paper_id"].split("arxiv:", 1)[-1] for p in sources}
    clean = _fetch_group(clean_categories, config.num_clean_papers, used_ids, "CleanNeg")
    return sources, clean


# ---------------------------------------------------------------------------
# Metrics: Chunk-level P/R/F1, Clean FPR, PAN-style PlagDet, PR Curve
# ---------------------------------------------------------------------------
def _merge_intervals(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    valid = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    if not valid:
        return []
    merged = [valid[0]]
    for a, b in valid[1:]:
        la, lb = merged[-1]
        if a <= lb:
            merged[-1] = (la, max(lb, b))
        else:
            merged.append((a, b))
    return merged


def _intervals_total_len(intervals: List[Tuple[int, int]]) -> int:
    return sum(b - a for a, b in intervals)


def _intervals_intersection_len(a_list: List[Tuple[int, int]], b_list: List[Tuple[int, int]]) -> int:
    a_m = _merge_intervals(a_list)
    b_m = _merge_intervals(b_list)
    i = j = total = 0
    while i < len(a_m) and j < len(b_m):
        lo = max(a_m[i][0], b_m[j][0])
        hi = min(a_m[i][1], b_m[j][1])
        if hi > lo:
            total += hi - lo
        if a_m[i][1] < b_m[j][1]:
            i += 1
        else:
            j += 1
    return total


def _spans_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


def safe_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def compute_pan_plagdet(
    gt_by_doc: Dict[str, List[GroundTruthSpan]],
    pred_by_doc: Dict[str, List[PredictedSpan]],
) -> Dict[str, float]:
    """Compute official PAN-style character-level Precision, Recall, F1, Granularity, and PlagDet."""
    total_gt_chars = 0
    total_pred_chars = 0
    total_inter_chars = 0
    detected_gt_count = 0
    total_detections_for_detected_gt = 0

    all_doc_ids = set(gt_by_doc.keys()) | set(pred_by_doc.keys())
    for doc_id in all_doc_ids:
        gts = [(s.target_start, s.target_end) for s in gt_by_doc.get(doc_id, []) if s.target_end > s.target_start]
        preds = [(p.target_start, p.target_end) for p in pred_by_doc.get(doc_id, []) if p.target_end > p.target_start]
        gt_merged = _merge_intervals(gts)
        pr_merged = _merge_intervals(preds)
        total_gt_chars += _intervals_total_len(gt_merged)
        total_pred_chars += _intervals_total_len(pr_merged)
        total_inter_chars += _intervals_intersection_len(gt_merged, pr_merged)

        for gs in gts:
            overlapping = sum(1 for ps in pr_merged if _spans_overlap(gs, ps))
            if overlapping > 0:
                detected_gt_count += 1
                total_detections_for_detected_gt += overlapping

    rec = total_inter_chars / total_gt_chars if total_gt_chars > 0 else 0.0
    prec = total_inter_chars / total_pred_chars if total_pred_chars > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    gran = (total_detections_for_detected_gt / detected_gt_count) if detected_gt_count > 0 else 1.0
    plagdet = f1 / math.log2(1.0 + max(1.0, gran)) if f1 > 0 else 0.0

    return {
        "char_precision": round(prec, 4),
        "char_recall": round(rec, 4),
        "char_f1": round(f1, 4),
        "granularity": round(gran, 4),
        "plagdet": round(plagdet, 4),
    }


def locate_chunk_offset(full_text: str, chunk_text: str, search_from: int = 0) -> Tuple[int, int]:
    """Locate a chunk's approximate character span inside full_text."""
    if not chunk_text:
        return (0, 0)
    pos = full_text.find(chunk_text, search_from)
    if pos >= 0:
        return (pos, pos + len(chunk_text))
    pos = full_text.find(chunk_text)
    if pos >= 0:
        return (pos, pos + len(chunk_text))
    # Prefix anchor fallback for minor whitespace normalization differences
    probe = " ".join(chunk_text.split()[:8])
    if len(probe) >= 15:
        pos = full_text.find(probe, search_from)
        if pos < 0:
            pos = full_text.find(probe)
        if pos >= 0:
            return (pos, min(len(full_text), pos + len(chunk_text)))
    return (0, 0)


def chunk_is_ground_truth_positive(
    chunk_span: Tuple[int, int],
    gt_spans: List[GroundTruthSpan],
    min_overlap_ratio: float = 0.25,
) -> bool:
    """Return True if a chunk overlaps any GT span by >= min_overlap_ratio of chunk or GT length."""
    c_len = max(1, chunk_span[1] - chunk_span[0])
    for gt in gt_spans:
        lo = max(chunk_span[0], gt.target_start)
        hi = min(chunk_span[1], gt.target_end)
        if hi <= lo:
            continue
        inter = hi - lo
        gt_len = max(1, gt.target_end - gt.target_start)
        # Handle buried 1-2 sentence copies inside long paragraphs!
        if (inter / c_len) >= min_overlap_ratio or (inter / gt_len) >= 0.50:
            return True
    return False


def compute_pr_curve(y_true: Sequence[int], scores: Sequence[float], num_steps: int = 41) -> Dict[str, Any]:
    """Compute Precision-Recall curve points and PR-AUC (average precision)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or y.sum() == 0:
        return {"thresholds": [], "precisions": [], "recalls": [], "f1s": [], "pr_auc": 0.0, "best_threshold": 0.65, "best_f1": 0.0}

    thresholds = np.linspace(0.0, 1.0, num_steps)
    precs, recs, f1s = [], [], []
    best_f1 = -1.0
    best_thr = 0.65
    for thr in thresholds:
        pred = (s >= thr).astype(np.int32)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        m = safe_prf(tp, fp, fn)
        # Standard PR curve convention: when no positives are predicted, precision = 1.0
        prec_val = 1.0 if (tp + fp) == 0 else m["precision"]
        precs.append(prec_val)
        recs.append(m["recall"])
        f1s.append(m["f1"])
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thr = float(round(thr, 3))

    # Sort by recall ascending for trapezoidal PR-AUC
    order = np.argsort(recs)
    r_sorted = np.asarray(recs)[order]
    p_sorted = np.asarray(precs)[order]
    pr_auc = float(np.trapezoid(p_sorted, r_sorted) if hasattr(np, "trapezoid") else np.trapz(p_sorted, r_sorted))

    return {
        "thresholds": [float(round(t, 3)) for t in thresholds],
        "precisions": precs,
        "recalls": recs,
        "f1s": f1s,
        "pr_auc": round(max(0.0, min(1.0, pr_auc)), 4),
        "best_threshold": best_thr,
        "best_f1": round(max(0.0, best_f1), 4),
    }


def evaluate_predictions(
    chunk_records: List[Dict[str, Any]],
    doc_records: List[Dict[str, Any]],
    gt_by_doc: Dict[str, List[GroundTruthSpan]],
    pred_spans_by_doc: Dict[str, List[PredictedSpan]],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Aggregate chunk-level P/R/F1, clean FPR, PAN PlagDet, and per-attack metrics."""
    tp = fp = fn = tn = 0
    per_attack_counts: Dict[str, List[int]] = {a: [0, 0, 0] for a in ATTACK_TYPES}  # [tp, fp, fn]
    y_true_all: List[int] = []
    y_score_all: List[float] = []

    for r in chunk_records:
        y = int(r["label"])
        p = int(r["predicted"])
        atk = r.get("attack_type", "clean")
        y_true_all.append(y)
        y_score_all.append(float(r.get("score", 0.0)))

        if y == 1 and p == 1:
            tp += 1
            if atk in per_attack_counts:
                per_attack_counts[atk][0] += 1
        elif y == 0 and p == 1:
            fp += 1
            if atk in per_attack_counts:
                per_attack_counts[atk][1] += 1
        elif y == 1 and p == 0:
            fn += 1
            if atk in per_attack_counts:
                per_attack_counts[atk][2] += 1
        else:
            tn += 1

    overall = safe_prf(tp, fp, fn)
    overall["tn"] = tn

    # Clean document false-positive rate (doc-level & chunk-level)
    clean_docs = [d for d in doc_records if d.get("attack_type") == "clean"]
    clean_flagged_docs = sum(1 for d in clean_docs if d.get("flagged_chunks", 0) > 0)
    clean_doc_fpr = clean_flagged_docs / len(clean_docs) if clean_docs else 0.0

    clean_chunks = [r for r in chunk_records if r.get("attack_type") == "clean"]
    clean_chunk_fp = sum(1 for r in clean_chunks if int(r["predicted"]) == 1)
    clean_chunk_fpr = clean_chunk_fp / len(clean_chunks) if clean_chunks else 0.0

    # Per-attack metrics (both chunk-level and PAN PlagDet on docs of that attack type)
    per_attack: Dict[str, Dict[str, Any]] = {}
    for atk in ATTACK_TYPES:
        a_tp, a_fp, a_fn = per_attack_counts[atk]
        m = safe_prf(a_tp, a_fp, a_fn)
        atk_doc_ids = {d["doc_id"] for d in doc_records if d.get("attack_type") == atk}
        atk_gt = {k: v for k, v in gt_by_doc.items() if k in atk_doc_ids}
        atk_pr = {k: v for k, v in pred_spans_by_doc.items() if k in atk_doc_ids}
        m.update(compute_pan_plagdet(atk_gt, atk_pr))
        per_attack[atk] = m

    pan_overall = compute_pan_plagdet(gt_by_doc, pred_spans_by_doc)
    pr_curve = compute_pr_curve(y_true_all, y_score_all)

    return {
        "metadata": metadata or {},
        "overall": {
            **overall,
            **pan_overall,
            "clean_doc_fpr": round(clean_doc_fpr, 4),
            "clean_chunk_fpr": round(clean_chunk_fpr, 4),
            "clean_docs_flagged": clean_flagged_docs,
            "clean_docs_total": len(clean_docs),
            "pr_auc": pr_curve["pr_auc"],
            "best_threshold_f1": pr_curve["best_threshold"],
            "best_f1_on_curve": pr_curve["best_f1"],
        },
        "per_attack": per_attack,
        "pr_curve": pr_curve,
    }


# ---------------------------------------------------------------------------
# End-to-End Benchmark Runner (compatible with unmodified Phase 0 engine!)
# ---------------------------------------------------------------------------
def run_evaluation(
    dataset: BenchmarkDataset,
    pdf_parser: Any,
    corpus_manager_cls: Any,
    engine_cls: Any,
    model_manager: Any,
    config_obj: Any,
    live_fetcher: Any = None,
    bench_config: Optional[BenchmarkConfig] = None,
    save_path: str | Path = "baseline_metrics.json",
    similarity_threshold: Optional[float] = None,
    label: str = "phase0_baseline",
    collect_features: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run the full benchmark against an isolated ChromaDB corpus and save JSON metrics."""
    bc = bench_config or BenchmarkConfig()
    bc.ensure_dirs()
    t0 = time.time()

    # Build isolated benchmark config so we never overwrite the user's live ChromaDB corpus
    import copy

    eval_cfg = copy.deepcopy(config_obj)
    eval_cfg.chroma_persist_dir = bc.benchmark_chroma_dir
    eval_cfg.chroma_collection_name = "bench_source_corpus"
    eval_corpus = corpus_manager_cls(eval_cfg)
    eval_corpus.clear_corpus()

    # Index all 30+ source papers into isolated benchmark ChromaDB
    print(f"[{label}] Indexing {len(dataset.source_papers)} source papers into isolated ChromaDB...")
    for idx, sp in enumerate(dataset.source_papers):
        sp_text = "\n\n".join(sp["paragraphs"])
        sp_doc = pdf_parser.parse_text(
            sp_text,
            filename=f"{sp['paper_id']}.pdf",
            title=sp.get("title", sp["paper_id"]),
            min_words=min(20, eval_cfg.min_paragraph_words),
            max_chunks=bc.max_source_chunks,
        )
        # Attach parsed raw references if present
        if sp.get("references") and not sp_doc.references:
            ref_block = "References\n\n" + "\n".join(sp["references"])
            ref_parsed = pdf_parser.parse_text(ref_block, filename=f"{sp['paper_id']}_refs.txt")
            sp_doc.references = ref_parsed.references
        eval_corpus.index_document(sp_doc, model_manager)
        if (idx + 1) % 10 == 0 or (idx + 1) == len(dataset.source_papers):
            print(f"  Indexed {idx+1}/{len(dataset.source_papers)} source papers ({eval_corpus.count()} chunks)")

    # Instantiate engine against isolated benchmark corpus (live web disabled for determinism)
    eval_engine = engine_cls(eval_cfg, model_manager, eval_corpus, live_fetcher)
    eff_threshold = float(
        similarity_threshold if similarity_threshold is not None else getattr(eval_cfg, "default_threshold", 0.65)
    )

    chunk_records: List[Dict[str, Any]] = []
    doc_records: List[Dict[str, Any]] = []
    gt_by_doc: Dict[str, List[GroundTruthSpan]] = {}
    pred_spans_by_doc: Dict[str, List[PredictedSpan]] = {}
    feature_rows: List[Dict[str, Any]] = []

    print(f"[{label}] Evaluating {len(dataset.documents)} benchmark docs (threshold={eff_threshold:.2f})...")
    for d_idx, bdoc in enumerate(dataset.documents):
        gt_by_doc[bdoc.doc_id] = list(bdoc.gt_spans)
        parsed = pdf_parser.parse_text(
            bdoc.text,
            filename=f"{bdoc.doc_id}.txt",
            title=bdoc.title,
            min_words=min(20, eval_cfg.min_paragraph_words),
            max_chunks=250,
        )
        res = eval_engine.run_scan(
            target_doc=parsed,
            use_local_corpus=True,
            use_live_web=False,
            similarity_threshold=eff_threshold,
            download_oa_pdfs=False,
        )

        # Use explicit spans when present (Phase 2+); otherwise chunk spans (Phase 0 baseline)
        doc_preds: List[PredictedSpan] = []
        cursor = 0
        doc_flagged_chunks = 0

        for cm in res.chunk_matches:
            c_start, c_end = locate_chunk_offset(bdoc.text, cm.target_text, cursor)
            if c_end > c_start:
                cursor = c_start + 1
            gt_label = 1 if chunk_is_ground_truth_positive(
                (c_start, c_end), bdoc.gt_spans, bc.chunk_overlap_label_ratio
            ) else 0
            predicted_flag = 1 if cm.risk_tier != "clean" else 0
            if predicted_flag:
                doc_flagged_chunks += 1

            # Check if detector exposes Phase 2+ matched_spans
            spans_attr = getattr(cm, "matched_spans", None)
            if spans_attr and predicted_flag:
                for sp in spans_attr:
                    sp_s = int(getattr(sp, "target_char_start", 0)) + c_start
                    sp_e = int(getattr(sp, "target_char_end", 0)) + c_start
                    if sp_e > sp_s:
                        doc_preds.append(
                            PredictedSpan(
                                doc_id=bdoc.doc_id,
                                target_start=sp_s,
                                target_end=sp_e,
                                score=float(getattr(sp, "fused_score", cm.best_similarity)),
                                source_id=getattr(cm, "source_name", ""),
                                match_type=getattr(sp, "span_type", cm.match_type),
                            )
                        )
            elif predicted_flag and c_end > c_start:
                doc_preds.append(
                    PredictedSpan(
                        doc_id=bdoc.doc_id,
                        target_start=c_start,
                        target_end=c_end,
                        score=float(cm.best_similarity),
                        source_id=cm.source_name,
                        match_type=cm.match_type,
                    )
                )

            rec = {
                "doc_id": bdoc.doc_id,
                "attack_type": bdoc.attack_type,
                "chunk_id": cm.chunk_id,
                "label": gt_label,
                "predicted": predicted_flag,
                "score": float(getattr(cm, "calibrated_score", cm.best_similarity)),
                "risk_tier": cm.risk_tier,
                "reported_match_type": cm.match_type,
            }
            chunk_records.append(rec)

            if collect_features:
                feature_rows.append(
                    {
                        **rec,
                        "cosine_sim": float(cm.best_similarity),
                        "reranker_score": float(getattr(cm, "reranker_score", 0.0)),
                        "exact_score": float(getattr(cm, "exact_match_score", 0.0)),
                        "lexical_overlap": float(getattr(cm, "lexical_overlap", 0.0)),
                    }
                )

        pred_spans_by_doc[bdoc.doc_id] = doc_preds
        doc_records.append(
            {
                "doc_id": bdoc.doc_id,
                "attack_type": bdoc.attack_type,
                "is_suspicious": bdoc.is_suspicious,
                "flagged_chunks": doc_flagged_chunks,
                "total_chunks": res.total_chunks,
                "overall_risk_pct": res.overall_risk_pct,
                "semantic_match_pct": res.semantic_match_pct,
                "citation_overlap_pct": res.citation_overlap_pct,
            }
        )
        if (d_idx + 1) % 16 == 0 or (d_idx + 1) == len(dataset.documents):
            print(f"  Evaluated {d_idx+1}/{len(dataset.documents)} documents...")

    elapsed = round(time.time() - t0, 2)
    meta = {
        "label": label,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "similarity_threshold": eff_threshold,
        "model_name": getattr(eval_cfg, "model_name", "unknown"),
        "reranker_model": getattr(eval_cfg, "reranker_model_name", "none"),
        "num_source_papers": len(dataset.source_papers),
        "num_eval_docs": len(dataset.documents),
        "num_eval_chunks": len(chunk_records),
        "paraphrase_backend": dataset.metadata.get("paraphrase_backend", "unknown"),
    }
    metrics = evaluate_predictions(chunk_records, doc_records, gt_by_doc, pred_spans_by_doc, meta)
    save_metrics(metrics, save_path)
    print(f"[{label}] Saved metrics to {save_path} ({elapsed:.1f}s)")
    print(format_metrics_table(metrics))
    return metrics, feature_rows


# ---------------------------------------------------------------------------
# Serialization, Reporting Tables, Before/After Diff & Plots
# ---------------------------------------------------------------------------
def save_metrics(metrics: Dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return out


def load_metrics(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def format_metrics_table(metrics: Dict[str, Any]) -> str:
    """Format an ASCII/Markdown summary table of overall and per-attack metrics."""
    ov = metrics["overall"]
    lines = [
        f"| Split | Chunk P | Chunk R | Chunk F1 | Char P | Char R | Char F1 | Granularity | PlagDet |",
        f"| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **OVERALL** | {ov['precision']:.3f} | {ov['recall']:.3f} | {ov['f1']:.3f} | "
        f"{ov['char_precision']:.3f} | {ov['char_recall']:.3f} | {ov['char_f1']:.3f} | "
        f"{ov['granularity']:.3f} | {ov['plagdet']:.3f} |",
    ]
    for atk, m in metrics.get("per_attack", {}).items():
        lines.append(
            f"| {atk} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
            f"{m['char_precision']:.3f} | {m['char_recall']:.3f} | {m['char_f1']:.3f} | "
            f"{m['granularity']:.3f} | {m['plagdet']:.3f} |"
        )
    lines.append(
        f"\nClean Doc FPR: {ov['clean_doc_fpr']:.3f} ({ov.get('clean_docs_flagged', 0)}/{ov.get('clean_docs_total', 0)}) | "
        f"Clean Chunk FPR: {ov['clean_chunk_fpr']:.3f} | PR-AUC: {ov.get('pr_auc', 0.0):.3f}"
    )
    return "\n".join(lines)


def compare_metrics_table(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> str:
    """Generate a before/after Markdown comparison table vs baseline_metrics.json."""
    b_ov = baseline["overall"]
    c_ov = candidate["overall"]
    keys = [
        ("Chunk Precision", "precision"),
        ("Chunk Recall", "recall"),
        ("Chunk F1", "f1"),
        ("Clean Doc FPR", "clean_doc_fpr"),
        ("Clean Chunk FPR", "clean_chunk_fpr"),
        ("Char Precision", "char_precision"),
        ("Char Recall", "char_recall"),
        ("PAN PlagDet", "plagdet"),
        ("PR-AUC", "pr_auc"),
    ]
    lines = [
        "| Metric | Baseline | Current | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for label, k in keys:
        bv = float(b_ov.get(k, 0.0))
        cv = float(c_ov.get(k, 0.0))
        delta = cv - bv
        lines.append(f"| {label} | {bv:.4f} | {cv:.4f} | {delta:+.4f} |")

    lines.append("\n| Attack Type | Base F1 | Curr F1 | Δ F1 | Base PlagDet | Curr PlagDet | Δ PlagDet |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for atk in ATTACK_TYPES:
        bm = baseline.get("per_attack", {}).get(atk, {})
        cm = candidate.get("per_attack", {}).get(atk, {})
        bf1, cf1 = float(bm.get("f1", 0.0)), float(cm.get("f1", 0.0))
        bp, cp = float(bm.get("plagdet", 0.0)), float(cm.get("plagdet", 0.0))
        lines.append(f"| {atk} | {bf1:.4f} | {cf1:.4f} | {cf1-bf1:+.4f} | {bp:.4f} | {cp:.4f} | {cp-bp:+.4f} |")
    return "\n".join(lines)


def plot_benchmark_results(metrics: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None, save_html: Optional[str] = None):
    """Build a Plotly grouped bar chart of per-attack F1 & PlagDet (and PR curve)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    attacks = list(ATTACK_TYPES)
    f1s = [metrics["per_attack"][a]["f1"] for a in attacks]
    pds = [metrics["per_attack"][a]["plagdet"] for a in attacks]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Per-Attack Chunk F1 & PAN PlagDet", "Precision-Recall Curve"),
    )
    fig.add_trace(go.Bar(name="Chunk F1", x=attacks, y=f1s, marker_color="#2563eb"), row=1, col=1)
    fig.add_trace(go.Bar(name="PAN PlagDet", x=attacks, y=pds, marker_color="#0d9488"), row=1, col=1)
    if baseline is not None:
        b_f1s = [baseline["per_attack"][a]["f1"] for a in attacks]
        fig.add_trace(go.Scatter(name="Baseline F1", x=attacks, y=b_f1s, mode="lines+markers", line=dict(color="#dc2626", dash="dash")), row=1, col=1)

    pr = metrics.get("pr_curve", {})
    if pr.get("recalls") and pr.get("precisions"):
        fig.add_trace(
            go.Scatter(
                name=f"PR Curve (AUC={pr.get('pr_auc', 0):.3f})",
                x=pr["recalls"],
                y=pr["precisions"],
                mode="lines",
                line=dict(color="#4f46e5", width=2.5),
            ),
            row=1,
            col=2,
        )

    fig.update_yaxes(range=[0, 1.05], title_text="Score", row=1, col=1)
    fig.update_xaxes(range=[0, 1.02], title_text="Recall", row=1, col=2)
    fig.update_yaxes(range=[0, 1.05], title_text="Precision", row=1, col=2)
    fig.update_layout(barmode="group", height=400, template="plotly_white", title="Benchmark Evaluation Summary")
    if save_html:
        fig.write_html(save_html, include_plotlyjs="cdn")
    return fig


def calibrate_thresholds_from_features(
    feature_rows: List[Dict[str, Any]],
    save_path: str | Path = "calibrated_thresholds.json",
) -> Dict[str, Any]:
    """Calibrate decision threshold via grid search AND logistic regression (Phase 1)."""
    y = np.asarray([int(r["label"]) for r in feature_rows], dtype=np.int32)
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return {"error": "Need both positive and negative labeled chunks for calibration."}

    cos_s = np.asarray([float(r.get("cosine_sim", 0.0)) for r in feature_rows], dtype=np.float64)
    rerank_s = np.asarray([float(r.get("reranker_score", 0.0)) for r in feature_rows], dtype=np.float64)
    exact_s = np.asarray([float(r.get("exact_score", 0.0)) for r in feature_rows], dtype=np.float64)
    lex_s = np.asarray([float(r.get("lexical_overlap", 0.0)) for r in feature_rows], dtype=np.float64)

    pr_cos = compute_pr_curve(y, cos_s, num_steps=81)
    result: Dict[str, Any] = {
        "calibrated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_samples": int(len(y)),
        "num_positives": int(y.sum()),
        "cosine_only_best_threshold": pr_cos["best_threshold"],
        "cosine_only_best_f1": pr_cos["best_f1"],
        "cosine_only_pr_auc": pr_cos["pr_auc"],
    }

    # Fit logistic regression on available features (cosine, reranker, exact, lexical)
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_predict

        X = np.column_stack([cos_s, rerank_s, exact_s, lex_s])
        active_cols = [i for i in range(X.shape[1]) if np.std(X[:, i]) > 1e-8]
        names = ["cosine_sim", "reranker_score", "exact_score", "lexical_overlap"]
        if active_cols:
            Xa = X[:, active_cols]
            clf = LogisticRegression(class_weight="balanced", max_iter=1000)
            n_splits = min(5, int(min(y.sum(), (1 - y).sum())))
            if n_splits >= 2:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                probs = cross_val_predict(clf, Xa, y, cv=cv, method="predict_proba")[:, 1]
                pr_lr = compute_pr_curve(y, probs, num_steps=81)
            else:
                clf.fit(Xa, y)
                probs = clf.predict_proba(Xa)[:, 1]
                pr_lr = compute_pr_curve(y, probs, num_steps=81)
            clf.fit(Xa, y)
            result["logreg"] = {
                "features": [names[i] for i in active_cols],
                "coefs": [round(float(c), 4) for c in clf.coef_[0]],
                "intercept": round(float(clf.intercept_[0]), 4),
                "cv_pr_auc": pr_lr["pr_auc"],
                "best_prob_threshold": pr_lr["best_threshold"],
                "best_f1": pr_lr["best_f1"],
                "pr_curve": pr_lr,
            }
    except Exception as exc:
        result["logreg_sklearn_fallback"] = str(exc)
        # Pure-NumPy L2-regularized logistic regression fallback (zero sklearn dependency)
        X = np.column_stack([cos_s, rerank_s, exact_s, lex_s])
        active_cols = [i for i in range(X.shape[1]) if np.std(X[:, i]) > 1e-8]
        names = ["cosine_sim", "reranker_score", "exact_score", "lexical_overlap"]
        if active_cols:
            Xa = X[:, active_cols]
            mean = Xa.mean(axis=0)
            std = np.maximum(Xa.std(axis=0), 1e-8)
            Xn = (Xa - mean) / std
            w = np.zeros(Xn.shape[1], dtype=np.float64)
            b = 0.0
            pos_w = len(y) / (2.0 * max(1, int(y.sum())))
            neg_w = len(y) / (2.0 * max(1, int((1 - y).sum())))
            sample_w = np.where(y == 1, pos_w, neg_w)
            lr = 0.15
            reg = 1.0
            for _ in range(400):
                z = np.clip(Xn @ w + b, -30.0, 30.0)
                p = 1.0 / (1.0 + np.exp(-z))
                diff = (p - y) * sample_w
                w -= lr * ((Xn.T @ diff) / len(y) + (reg / len(y)) * w)
                b -= lr * float(diff.mean())
            probs = 1.0 / (1.0 + np.exp(-np.clip(Xn @ w + b, -30.0, 30.0)))
            pr_lr = compute_pr_curve(y, probs, num_steps=81)
            # Convert weights back to unstandardized feature space
            raw_w = w / std
            raw_b = float(b - np.sum(raw_w * mean))
            result["logreg"] = {
                "backend": "numpy_l2_fallback",
                "features": [names[i] for i in active_cols],
                "coefs": [round(float(c), 4) for c in raw_w],
                "intercept": round(raw_b, 4),
                "cv_pr_auc": pr_lr["pr_auc"],
                "best_prob_threshold": pr_lr["best_threshold"],
                "best_f1": pr_lr["best_f1"],
                "pr_curve": pr_lr,
            }

    out = Path(save_path)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(
        "evaluation.py loaded.\n"
        "To run the Phase 0 baseline on Google Colab T4:\n"
        "  1. Execute Cells 2–8 of hybrid_plag_prototype.ipynb\n"
        "  2. Run the Phase 0 Evaluation cell (or import download_arxiv_benchmark_papers, "
        "build_synthetic_benchmark_from_papers, run_evaluation from evaluation.py)\n"
        "  3. Outputs: ./benchmark_cache/dataset/ground_truth.json and baseline_metrics.json"
    )
