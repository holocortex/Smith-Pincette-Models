"""Callouts, their text and their relations on a mechanical drawing with Smith-Pincette-Drawings.

    python examples/08_drawings.py drawing.png             # a rendered or scanned sheet
    python examples/08_drawings.py drawing.pdf             # every page (pip install pypdfium2)
    python examples/08_drawings.py drawing.png --no-read   # find callouts only: no PyTorch needed

Reading text needs: pip install ".[drawings]" (PyTorch, transformers, peft; the GLM-OCR base downloads on first use).
"""

import sys

from smith_pincette import SmithPincetteDrawings, pdf_images

path, read = sys.argv[1], "--no-read" not in sys.argv
model = SmithPincetteDrawings.from_pretrained("Holocortex/Smith-Pincette-Drawings", revision="v0.1", read=read)
sheets = pdf_images(path) if path.lower().endswith(".pdf") else [path]
for n, sheet in enumerate(sheets, 1):
    result = model.analyze(sheet)
    if not result.is_mechanical_drawing:
        print(f"page {n}: no mechanical callouts found")
        continue
    print(f"page {n}: {len(result.entities)} entities, part type {result.part_type}")
    for e in result.entities:
        print(f"  {e.id}  {e.code} {e.name:32s} {e.score:.2f}  {e.box}  {e.text or e.data or ''}")
    for r in result.relations:
        print(f"  {r.source} {r.type} {r.target}  {r.score:.2f}")
