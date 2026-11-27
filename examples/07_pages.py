"""Document type and business fields of a PDF or a text file with Smith-Pincette-Pages.

    python examples/07_pages.py invoice.pdf          # born-digital PDF (pip install pypdfium2)
    python examples/07_pages.py ocr_text.txt         # a scan: pass its OCR text, pages separated by form feeds
"""

import sys

from smith_pincette import SmithPincettePages, pdf_pages

model = SmithPincettePages.from_pretrained("Holocortex/Smith-Pincette-Pages", revision="v0.5")
path = sys.argv[1]
pages = pdf_pages(path) if path.lower().endswith(".pdf") else open(path, encoding="utf-8").read().split("\f")
result = model.extract_pages(pages)
print(f"{result.doc_type} ({result.doc_type_scores[result.doc_type]:.2f})")
for f in result.fields:
    print(f"  page {f.page + 1}  {f.label:28s} {f.text!r}  {f.score:.2f}")
