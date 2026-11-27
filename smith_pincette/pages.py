"""Smith-Pincette-Pages: document type and business fields (order, confirmation, delivery note, invoice, credit note, ...) from document text.

The model reads text. For PDFs pass the text layer of each page; for scans run OCR first and pass the OCR text.
Long pages are read in 2,048-token windows. The document type is voted over the first pages and only the fields
of that type are returned.
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

FILES = ["model.onnx", "config.json", "calibrated_thresholds.json", "tokenizer.json"]
DEFAULT_PROVIDERS = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
TYPE_VOTE_PAGES = 3
_WORDS = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]")


@dataclass
class Field:
    start: int  # character offsets into the page text, end exclusive
    end: int
    label: str
    score: float
    text: str
    page: int = 0


@dataclass
class DocumentResult:
    doc_type: str
    doc_type_scores: Dict[str, float]
    fields: List[Field] = field(default_factory=list)

    def values(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for f in self.fields:
            out.setdefault(f.label, []).append(f.text)
        return out


def _trim(text: str, a: int, b: int) -> Tuple[int, int]:
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return a, b


def _resolve(cands: List[Tuple[int, int, str, float]], pairs) -> List[Tuple[int, int, str, float]]:
    kept: List[Tuple[int, int, str, float]] = []
    for c in sorted(cands, key=lambda s: (-s[3], s[0] - s[1], s[0])):
        clash = [k for k in kept if c[0] < k[1] and k[0] < c[1]]
        if all(k[0] == c[0] and k[1] == c[1] and frozenset((k[2], c[2])) in pairs for k in clash):
            kept.append(c)
    return sorted(kept, key=lambda s: (s[0], s[1], s[2]))


class SmithPincettePages:
    def __init__(self, path: str, providers: Optional[List[str]] = None, window_batch_size: int = 4):
        self.tokenizer = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg.get("decoder") != "docs_v03":
            raise ValueError(f"unknown decoder {cfg.get('decoder')!r}; update the smith-pincette package")
        with open(os.path.join(path, "calibrated_thresholds.json"), encoding="utf-8") as f:
            self.thresholds: Dict[str, float] = json.load(f)
        self.max_tokens, self.overlap, self.default_threshold = cfg["max_tokens"], cfg["overlap"], cfg["threshold"]
        self.width, self.pad_id, self.cls_id, self.sep_id = cfg["max_span_width"], cfg["pad_id"], cfg["cls_id"], cfg["sep_id"]
        self.doc_types: List[str] = cfg["doc_types"]
        self.classes: List[str] = cfg["classes"]
        self.active: Dict[str, List[str]] = cfg["active_classes"]
        self.definitions: Dict[str, str] = cfg.get("definitions", {})
        self.pairs = {frozenset(p) for p in cfg["same_text_pairs"]}
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(os.path.join(path, "model.onnx"), opts, providers=providers or DEFAULT_PROVIDERS)
        self.window_batch_size = window_batch_size

    @property
    def labels(self) -> List[str]:
        """Every field the model can return."""
        return list(self.classes)

    @classmethod
    def from_pretrained(cls, name_or_path: str, revision: Optional[str] = None, **kwargs) -> "SmithPincettePages":
        """name_or_path: a Hugging Face repo id (e.g. "Holocortex/Smith-Pincette-Pages") or a local directory with the model files."""
        if os.path.isdir(name_or_path):
            path = name_or_path
        else:
            from huggingface_hub import snapshot_download

            path = snapshot_download(name_or_path, revision=revision, allow_patterns=FILES)
        return cls(path, **kwargs)

    def _encode(self, text: str):
        words = [(m.start(), m.group()) for m in _WORDS.finditer(text)]
        if not words:
            return [], []
        enc = self.tokenizer.encode([w for _, w in words], is_pretokenized=True, add_special_tokens=False)
        offsets = [(words[i][0] + a, words[i][0] + b) if i is not None else (0, 0) for i, (a, b) in zip(enc.word_ids, enc.offsets)]
        return list(enc.ids), offsets

    def _windows(self, ids, offsets):
        body = self.max_tokens - 2
        stride = max(1, body - self.overlap)
        out, pos = [], 0
        while True:
            end = min(len(ids), pos + body)
            out.append(([self.cls_id] + ids[pos:end] + [self.sep_id], [(0, 0)] + offsets[pos:end] + [(0, 0)]))
            if end >= len(ids):
                return out
            pos += stride

    def _run(self, windows):
        type_logits, probs = [], []
        for c0 in range(0, len(windows), self.window_batch_size):
            chunk = windows[c0:c0 + self.window_batch_size]
            n = max(self.width, max(len(w[0]) for w in chunk))
            ids = np.full((len(chunk), n), self.pad_id, dtype=np.int64)
            mask = np.zeros((len(chunk), n), dtype=np.int64)
            for i, (w, _) in enumerate(chunk):
                ids[i, :len(w)] = w
                mask[i, :len(w)] = 1
            t, p = self.session.run(None, {"input_ids": ids, "attention_mask": mask})
            type_logits.append(t)
            probs += list(p)
        return np.concatenate(type_logits), probs

    def _cutoff(self, label: str, threshold: Optional[float]) -> float:
        return threshold if threshold is not None else self.thresholds.get(label, self.default_threshold)

    def _page(self, text: str):
        """(mean type logits over the page's windows, candidate spans of every class with their scores) for one page."""
        ids, offsets = self._encode(text)
        windows = self._windows(ids, offsets)
        type_logits, probs = self._run(windows)
        return type_logits.mean(axis=0), windows, probs

    def _fields(self, text: str, windows, probs, doc_type: str, threshold: Optional[float], labels) -> List[Tuple[int, int, str, float]]:
        active = [i for i, c in enumerate(self.classes) if c in set(self.active.get(doc_type, ())) and (labels is None or c in labels)]
        best: Dict[Tuple[int, int, str], float] = {}
        for (_, offs), p in zip(windows, probs):
            for ci in active:
                name = self.classes[ci]
                for start, width in zip(*np.nonzero(p[ci] >= self._cutoff(name, threshold))):
                    end = start + width
                    if end >= len(offs) or offs[start][1] <= offs[start][0] or offs[end][1] <= offs[end][0]:
                        continue
                    a, b = _trim(text, offs[start][0], offs[end][1])
                    score = float(p[ci, start, width])
                    if b > a and score > best.get((a, b, name), 0.0):
                        best[(a, b, name)] = score
        return _resolve([(a, b, c, s) for (a, b, c), s in best.items()], self.pairs)

    def extract(self, text: str, threshold: Optional[float] = None, labels: Optional[Iterable[str]] = None,
                doc_type: Optional[str] = None) -> DocumentResult:
        """Document type and fields of one page or one document given as text."""
        return self.extract_pages([text], threshold=threshold, labels=labels, doc_type=doc_type)

    def extract_pages(self, pages: Sequence[str], threshold: Optional[float] = None, labels: Optional[Iterable[str]] = None,
                      doc_type: Optional[str] = None) -> DocumentResult:
        """One document given as the text of its pages: the type is voted over the first pages, fields come from every page.
        threshold: one cutoff for every field instead of the default; labels: keep only these fields;
        doc_type: return this document type's fields instead of the predicted type's (when you know the type). The model still reads the
        text with its own type estimate, so fields it did not find are not recovered."""
        if doc_type is not None and doc_type not in self.doc_types:
            raise ValueError(f"doc_type must be one of {', '.join(self.doc_types)}")
        keep = set(labels) if labels is not None else None
        read = [self._page(t) if t.strip() else None for t in pages]
        votes = [r[0] for r in read if r is not None][:TYPE_VOTE_PAGES]
        if not votes:
            return DocumentResult("other", {})
        logits = np.stack(votes)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores = (e / e.sum(axis=1, keepdims=True)).mean(axis=0)
        doc_type = doc_type or self.doc_types[int(scores.argmax())]
        fields: List[Field] = []
        for page, (text, r) in enumerate(zip(pages, read)):
            if r is not None:
                fields += [Field(a, b, c, s, text[a:b], page) for a, b, c, s in self._fields(text, r[1], r[2], doc_type, threshold, keep)]
        return DocumentResult(doc_type, {t: round(float(s), 4) for t, s in zip(self.doc_types, scores)}, fields)


def pdf_pages(path: str) -> List[str]:
    """Text layer of every page of a born-digital PDF (needs `pip install pypdfium2`). Scans have no text layer: run OCR instead."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    return [p.get_textpage().get_text_bounded().replace("\r\n", "\n").replace("\r", "\n").replace("\x02", "-") for p in pdf]
