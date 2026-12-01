"""Smith-Pincette-Drawings: callouts, their text and their relations on mechanical engineering drawings.

Scope finds 23 classes of callouts, regions and features on a rendered sheet; large sheets are tiled. Lens reads each
callout crop as text and title blocks and tables as JSON (needs torch, transformers and peft). Prism links callouts:
which callout modifies or applies to which, and which features are the same across views.
"""

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

DEFAULT_PROVIDERS = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_PAIR_SOURCES = {"C01", "C02", "C03", "C04", "C05", "C07", "C08", "C11", "C12"}
_MODIFIERS = {"C04", "C05", "C07"}


@dataclass
class Entity:
    id: str
    code: str  # class code, e.g. C02
    name: str  # class name, e.g. hole_or_thread_callout
    box: List[int]  # x1, y1, x2, y2 in sheet pixels
    score: float
    orientation: str  # horizontal, vertical or slanted
    text: str = ""  # callouts (C01-C12), read by Lens
    data: Optional[Dict[str, Any]] = None  # title blocks (R01) and tables (R03), read by Lens as JSON


@dataclass
class Relation:
    source: str  # entity id
    target: str
    type: str  # MODIFIES, APPLIES_TO or SAME_FEATURE_ACROSS_VIEWS
    score: float


@dataclass
class SheetResult:
    width: int
    height: int
    entities: List[Entity] = field(default_factory=list)
    relations: List[Relation] = field(default_factory=list)
    part_type: str = ""
    part_type_scores: Dict[str, float] = field(default_factory=dict)

    @property
    def is_mechanical_drawing(self) -> bool:
        return bool(self.entities)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / union if union > 0 else 0.0


def _tiles(img: Image.Image, size: int, overlap: float) -> List[Tuple[Image.Image, float, int, int, bool]]:
    """(tile, scale, x offset, y offset, is_global): a downscaled whole sheet first, then overlapping full-resolution tiles."""
    w, h = img.size
    scale = min(1.0, size / max(w, h))
    out = [(img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR), scale, 0, 0, True)]
    stride = max(64, round(size * (1.0 - overlap)))
    xs = list(range(0, max(1, w - size + 1), stride))
    if xs[-1] + size < w:
        xs.append(max(0, w - size))
    ys = list(range(0, max(1, h - size + 1), stride))
    if ys[-1] + size < h:
        ys.append(max(0, h - size))
    out += [(img.crop((x, y, min(w, x + size), min(h, y + size))), 1.0, x, y, False) for y in ys for x in xs]
    return out


def _fuse(dets: List[Dict[str, Any]], iou_thr: float) -> List[Dict[str, Any]]:
    """Per class, merge boxes found in several tiles: score-weighted mean box, mean score."""
    fused = []
    for code in dict.fromkeys(d["code"] for d in dets):
        clusters: List[List[Dict[str, Any]]] = []
        boxes: List[List[float]] = []
        for d in sorted((d for d in dets if d["code"] == code), key=lambda d: d["score"], reverse=True):
            best, best_iou = -1, iou_thr
            for i, b in enumerate(boxes):
                v = _iou(d["box"], b)
                if v >= best_iou:
                    best, best_iou = i, v
            if best < 0:
                clusters.append([d])
                boxes.append([float(v) for v in d["box"]])
                continue
            clusters[best].append(d)
            ws = sum(x["score"] for x in clusters[best])
            boxes[best] = [sum(x["box"][k] * x["score"] for x in clusters[best]) / max(1e-6, ws) for k in range(4)]
        for c, b in zip(clusters, boxes):
            fused.append(dict(c[0], box=[int(round(v)) for v in b], score=round(sum(x["score"] for x in c) / len(c), 4)))
    return sorted(fused, key=lambda d: d["score"], reverse=True)


def _upright_crop(img: Image.Image, box: Sequence[int], rotate: bool, pad: int = 8) -> Image.Image:
    import cv2

    x1, y1, x2, y2 = box
    cx, cy, bw, bh = (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(1, x2 - x1), max(1, y2 - y1)
    w, h = (bh, bw) if rotate else (bw, bh)
    cw, ch = max(8, round(w + 2 * pad)), max(8, round(h + 2 * pad))
    m = cv2.getRotationMatrix2D((cx, cy), 90.0 if rotate else 0.0, 1.0)
    m[0, 2] += cw / 2.0 - cx
    m[1, 2] += ch / 2.0 - cy
    out = cv2.warpAffine(np.asarray(img), m, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return Image.fromarray(out)


def _fit_crop(img: Image.Image, min_short: int, max_long: int) -> Image.Image:
    w, h = img.size
    if min(w, h) < 40:
        img = img.resize((max(1, round(w * 2.0)), max(1, round(h * 2.0))), Image.Resampling.BICUBIC)
        w, h = img.size
    if max(w, h) > max_long:
        s = max_long / max(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BILINEAR)
        w, h = img.size
    if w < min_short or h < min_short:
        canvas = Image.new("RGB", (max(w, min_short), max(h, min_short)), (255, 255, 255))
        canvas.paste(img, ((canvas.width - w) // 2, (canvas.height - h) // 2))
        return canvas
    return img


def _json_object(text: str) -> Optional[Dict[str, Any]]:
    text = _FENCE.sub("", _THINK.sub("", text or "").strip()).strip()
    for cand in (text, text[text.find("{"): text.rfind("}") + 1]):
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _callout_text(output: str) -> str:
    obj = _json_object(output)
    raw = obj and (obj.get("raw_text") or obj.get("text") or obj.get("value"))
    return str(raw).strip() if raw is not None else _FENCE.sub("", _THINK.sub("", output or "").strip()).strip()


def _center(b: Sequence[float]) -> Tuple[float, float, float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])


def _view_ids(ents: List[Entity]) -> List[int]:
    """Index of the drawing view (R05) that contains each entity, -1 if none."""
    views = [e.box for e in ents if e.code == "R05"]
    out = []
    for e in ents:
        area = max(1.0, (e.box[2] - e.box[0]) * (e.box[3] - e.box[1]))
        best, best_v = -1, 0.35
        for i, v in enumerate(views):
            iw, ih = min(e.box[2], v[2]) - max(e.box[0], v[0]), min(e.box[3], v[3]) - max(e.box[1], v[1])
            ioa = iw * ih / area if iw > 0 and ih > 0 else 0.0
            if ioa > best_v:
                best, best_v = i, ioa
        out.append(best)
    return out


def _pairs(ents: List[Entity], views: List[int], diag: float, per_source: int, limit: int) -> List[Tuple[int, int]]:
    centers = [_center(e.box)[:2] for e in ents]
    pairs: List[Tuple[int, int]] = []
    for u, eu in enumerate(ents):
        if eu.code not in _PAIR_SOURCES:
            continue
        near = []
        for v, ev in enumerate(ents):
            if u == v or ev.code in ("R01", "R02", "R04", "R05"):
                continue
            dx, dy = centers[v][0] - centers[u][0], centers[v][1] - centers[u][1]
            same = views[u] >= 0 and views[u] == views[v]
            other = views[u] >= 0 and views[v] >= 0 and views[u] != views[v]
            ortho = abs(dx) <= 36.0 or abs(dy) <= 36.0
            fits = ((eu.code in _MODIFIERS and ev.code.startswith(("C0", "C1", "F0"))) or (eu.code.startswith("C") and ev.code.startswith("F0"))
                    or (other and ortho and eu.code in ("F01", "F02", "C01", "C02") and ev.code in ("F01", "F02", "C01", "C02")))
            dist = math.hypot(dx, dy)
            if fits and (dist <= 0.40 * diag or same or (other and ortho)):
                near.append((dist, v))
        for _, v in sorted(near)[:per_source]:
            pairs.append((u, v))
            if len(pairs) >= limit:
                return pairs
    return pairs


def _pair_geometry(a: Sequence[float], b: Sequence[float], w: int, h: int, same_view: bool) -> List[float]:
    ax, ay, aw, ah = _center(a)
    bx, by, bw, bh = _center(b)
    ang = math.atan2(by - ay, bx - ax)
    return [(bx - ax) / w, (by - ay) / h, math.hypot(bx - ax, by - ay) / max(1.0, math.hypot(w, h)), math.sin(ang), math.cos(ang),
            math.log(max(1e-3, aw * ah / max(1.0, bw * bh))), _iou(a, b),
            max(0.0, max(a[0], b[0]) - min(a[2], b[2])) / w, max(0.0, max(a[1], b[1]) - min(a[3], b[3])) / h,
            1.0 if abs(bx - ax) <= 24.0 else 0.0, 1.0 if abs(by - ay) <= 24.0 else 0.0, 1.0 if same_view else 0.0, aw / w, ah / h, bw / w, bh / h]


class SmithPincetteDrawings:
    def __init__(self, path: str, providers: Optional[List[str]] = None, read: bool = True, device: Optional[str] = None):
        providers = providers or DEFAULT_PROVIDERS
        self.path = path
        self.scope_config = json.load(open(os.path.join(path, "scope", "config.json"), encoding="utf-8"))
        self.prism_config = json.load(open(os.path.join(path, "prism", "config.json"), encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # Scope's graph triggers harmless constant-folding notices on load
        self._scope = ort.InferenceSession(os.path.join(path, "scope", "model.onnx"), opts, providers=providers)
        self._prism = ort.InferenceSession(os.path.join(path, "prism", "model.onnx"), opts, providers=providers)
        self._read, self._device, self._lens = read, device, None

    @classmethod
    def from_pretrained(cls, name_or_path: str, revision: Optional[str] = None, **kwargs) -> "SmithPincetteDrawings":
        if not os.path.isdir(name_or_path):
            from huggingface_hub import snapshot_download

            pattern = ["scope/*", "prism/*"] + (["lens/*"] if kwargs.get("read", True) else [])
            name_or_path = snapshot_download(name_or_path, revision=revision, allow_patterns=pattern)
        return cls(name_or_path, **kwargs)

    @property
    def labels(self) -> Dict[str, str]:
        return dict(self.scope_config["label_names"])

    def _locate(self, img: Image.Image, threshold: float) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        cfg = self.scope_config
        tiling, size = cfg["tiling"], cfg["image_size"]
        w, h = img.size
        tiles = _tiles(img, tiling["tile_size"], tiling["overlap"]) if max(w, h) > tiling["large_sheet_px"] else [(img, 1.0, 0, 0, True)]
        small = set(tiling["small_tile_classes"])
        dets, part_scores = [], {}
        for tile, scale, x0, y0, whole in tiles:
            x = np.asarray(tile.resize((size, size), Image.Resampling.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255.0
            logits, boxes, orient, part = self._scope.run(None, {"pixel_values": x})
            if whole:
                p = np.exp(part[0] - part[0].max())
                part_scores = {c: round(float(v), 4) for c, v in zip(cfg["part_types"], p / p.sum())}
            scores = 1.0 / (1.0 + np.exp(-logits[0]))
            for q in np.nonzero(scores.max(-1) >= threshold)[0]:
                code = cfg["labels"][int(scores[q].argmax())]
                if not whole and code not in small:
                    continue
                cx, cy, bw, bh = boxes[0, q]
                b = [(cx - bw / 2) * tile.width, (cy - bh / 2) * tile.height, (cx + bw / 2) * tile.width, (cy + bh / 2) * tile.height]
                b = [v / scale for v in b] if whole else [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
                bx1, by1 = max(0, min(w - 1, int(round(b[0])))), max(0, min(h - 1, int(round(b[1]))))
                box = [bx1, by1, max(bx1 + 1, min(w, int(round(b[2])))), max(by1 + 1, min(h, int(round(b[3]))))]
                dets.append({"code": code, "box": box, "score": round(float(scores[q].max()), 4),
                             "orientation": cfg["orientations"][int(orient[0, q].argmax())]})
        dets = _fuse(dets, cfg["fusion_iou"])
        if not any(d["code"] in cfg["mechanical_anchor_classes"] for d in dets):
            return [], part_scores  # no dimension, callout or feature anywhere: not a mechanical drawing
        return dets, part_scores

    def _load_lens(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        cfg = json.load(open(os.path.join(self.path, "lens", "lens_config.json"), encoding="utf-8"))
        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        proc = AutoProcessor.from_pretrained(cfg["base_model"])
        if proc.tokenizer.pad_token_id is None and proc.tokenizer.eos_token_id is not None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
        base = AutoModelForImageTextToText.from_pretrained(cfg["base_model"], dtype=torch.bfloat16 if device == "cuda" else torch.float32)
        model = PeftModel.from_pretrained(base.to(device).eval(), os.path.join(self.path, "lens")).to(device).eval()
        self._lens = (model, proc, cfg, device)

    def read(self, crop: Image.Image, prompt: str = "callout") -> str:
        """Lens output for one upright crop; prompt is callout, title_block or table (see lens/lens_config.json)."""
        import torch

        if self._lens is None:
            self._load_lens()
        model, proc, cfg, device = self._lens
        msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": cfg["prompts"][prompt]}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        inputs = {k: v.to(device) for k, v in proc(text=[text], images=[crop], return_tensors="pt").items()}
        tokens = cfg["generation"]["max_new_tokens"]["callout" if prompt == "callout" else "region"]
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
        return proc.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def _relations(self, img: Image.Image, ents: List[Entity]) -> List[Relation]:
        cfg = self.prism_config
        if len(ents) < 2:
            return []
        views = _view_ids(ents)
        pairs = _pairs(ents, views, math.hypot(img.width, img.height), cfg["candidates"]["max_neighbors_per_source"], cfg["candidates"]["max_pairs"])
        if not pairs:
            return []
        idx = {c: i for i, c in enumerate(cfg["class_codes"])}
        pad, size = cfg["crop_padding_px"], cfg["crop_size"]
        mean, std = np.array(cfg["crop_mean"], np.float32), np.array(cfg["crop_std"], np.float32)
        crops, geom, src, dst = [], [], [], []
        for u, v in pairs:
            a, b = ents[u].box, ents[v].box
            x1, y1 = max(0, min(a[0], b[0]) - pad), max(0, min(a[1], b[1]) - pad)
            x2, y2 = min(img.width, max(a[2], b[2]) + pad), min(img.height, max(a[3], b[3]) + pad)
            c = img.crop((x1, y1, max(x1 + 4, x2), max(y1 + 4, y2))).resize((size, size), Image.Resampling.BILINEAR)
            crops.append(((np.asarray(c, np.float32) / 255.0 - mean) / std).transpose(2, 0, 1))
            geom.append(_pair_geometry(a, b, max(1, img.width), max(1, img.height), views[u] >= 0 and views[u] == views[v]))
            src.append(idx.get(ents[u].code, cfg["unknown_class_index"]))
            dst.append(idx.get(ents[v].code, cfg["unknown_class_index"]))
        n = len(pairs)
        if n == 1:  # the graph takes at least 2 pairs; a duplicate leaves the attention result of a single pair unchanged
            crops, geom, src, dst = crops * 2, geom * 2, src * 2, dst * 2
        logits = self._prism.run(None, {"crops": np.stack(crops).astype(np.float32), "geometry": np.array(geom, np.float32),
                                        "source_class": np.array(src, np.int64), "target_class": np.array(dst, np.int64)})[0][:n]
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        out = []
        for (u, v), row in zip(pairs, p):
            k = int(row.argmax())
            if cfg["labels"][k] != "NONE" and row[k] >= cfg["confidence_threshold"]:
                out.append(Relation(ents[u].id, ents[v].id, cfg["labels"][k], round(float(row[k]), 4)))
        return out

    def analyze(self, image, threshold: Optional[float] = None, read: Optional[bool] = None, max_reads: int = 120) -> SheetResult:
        """Entities, their text and their relations on one rendered sheet (a PIL image or an image file path)."""
        img = (Image.open(image) if isinstance(image, (str, os.PathLike)) else image).convert("RGB")
        dets, part_scores = self._locate(img, self.scope_config["score_threshold"] if threshold is None else threshold)
        names = self.scope_config["label_names"]
        read = self._read if read is None else read
        ents, reads = [], 0
        for i, d in enumerate(dets):
            e = Entity(f"p{i:03d}", d["code"], names[d["code"]], d["box"], d["score"], d["orientation"])
            bw, bh = e.box[2] - e.box[0], e.box[3] - e.box[1]
            if read and e.code.startswith("C") and bw >= 8 and bh >= 6 and reads < max_reads:
                rotate = (e.orientation == "vertical" and bh > bw * 1.15) or (e.code == "C01" and bh > bw * 1.6)
                e.text = _callout_text(self.read(_fit_crop(_upright_crop(img, e.box, rotate), 64, 640)))
                reads += 1
            elif read and e.code in ("R01", "R03") and bw >= 40 and bh >= 24:
                e.data = _json_object(self.read(_fit_crop(img.crop(tuple(e.box)), 64, 896), "title_block" if e.code == "R01" else "table"))
            ents.append(e)
        result = SheetResult(img.width, img.height, ents, self._relations(img, ents) if ents else [])
        result.part_type_scores = part_scores
        result.part_type = max(part_scores, key=part_scores.get) if part_scores and ents else ""
        return result


def pdf_images(path: str, dpi: int = 180) -> List[Image.Image]:
    """Every page of a PDF rendered as an RGB image (needs `pip install pypdfium2`)."""
    import pypdfium2 as pdfium

    return [p.render(scale=dpi / 72.0).to_pil().convert("RGB") for p in pdfium.PdfDocument(path)]
