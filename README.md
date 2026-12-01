# Smith-Pincette Models

Python examples for running the **Smith-Pincette Model Family** locally. Sensitive and Sprint find personal data in text (names,
contact details, addresses, ID and bank numbers, and more) and return exact character spans, so you can mask it before
text reaches logs, LLMs or third parties. Pages reads business document pages (orders, order confirmations, delivery notes,
invoices, credit notes, ...) and returns their type and fields. Drawings reads mechanical engineering drawings: it finds callouts
(dimensions, hole and thread callouts, GD&T frames, surface symbols, title blocks, ...), reads them and links them. Everything runs on
your machine, on CPU or GPU; no text or drawing is sent anywhere.

**This is a preview release (v0.55; Drawings v0.1)**: expect rough edges, and expect the API and models to change.

| Model | Parameters | Use it for |
| :--- | :--- | :--- |
| [Smith-Pincette-Sensitive](https://huggingface.co/Holocortex/Smith-Pincette-Sensitive) v0.55 | 146.7M | the fast default |
| [Smith-Pincette-Sprint](https://huggingface.co/Holocortex/Smith-Pincette-Sprint) v0.55 | 150.5M | new architecture, same 43 classes |
| [Smith-Pincette-Pages](https://huggingface.co/Holocortex/Smith-Pincette-Pages) v0.55 | 141.5M | business documents: type + 153 fields |
| [Smith-Pincette-Drawings](https://huggingface.co/Holocortex/Smith-Pincette-Drawings) v0.1 | 43.1M + 0.8M + adapter | engineering drawings: 23 callout classes, their text, relations |

## Install

Python 3.10 or newer.

```bash
pip install "git+https://github.com/holocortex/Smith-Pincette-Models"
# or, to run the examples from a checkout:
git clone https://github.com/holocortex/Smith-Pincette-Models && cd Smith-Pincette-Models
pip install -e .
```

The models are ONNX graphs and run with [onnxruntime](https://onnxruntime.ai); PyTorch is not needed. The first call
downloads the model from Hugging Face (about 0.6 GB each) into the usual Hugging Face cache.
For NVIDIA GPUs, install `onnxruntime-gpu` instead of `onnxruntime`; the GPU is then used automatically.

## Use

```python
from smith_pincette import SmithPincette

model = SmithPincette.from_pretrained("Holocortex/Smith-Pincette-Sensitive", revision="v0.55")

text = "Please refund Maria Schneider (maria.schneider@example.com), IBAN DE89 3704 0044 0532 0130 00."
for span in model.detect(text):
    print(span.label, round(span.score, 2), span.text)
# person 1.0 Maria Schneider
# email 1.0 maria.schneider@example.com
# iban 1.0 DE89 3704 0044 0532 0130 00

print(model.mask(text))
# Please refund [PERSON] ([EMAIL]), IBAN [IBAN].
```

- `detect(text, labels={"email", "iban"})`: keep only some classes; `model.labels` lists all 43.
- `detect(text, threshold=0.4)`: one flat cutoff instead of the per-class thresholds.
- `mask(text, placeholder="<{label}>")`: choose the replacement.
- `from_pretrained(path)` also takes a local directory with the model files (offline use).
- Pin `revision="v0.55"` to stay on this release when newer versions are published.

## Business document pages (Pages v0.55)

```python
from smith_pincette import SmithPincettePages, pdf_pages   # pdf_pages needs: pip install ".[pdf]"

model = SmithPincettePages.from_pretrained("Holocortex/Smith-Pincette-Pages", revision="v0.55")
result = model.extract_pages(pdf_pages("invoice.pdf"))     # or model.extract(text)
print(result.doc_type)                                      # invoice, credit_note, delivery_note, order_confirmation, purchase_order, ...
for f in result.fields:
    print(f.page, f.label, f.text)                          # e.g. 0 invoice_number RE-2026-0042
```

The model reads text. For scans and photos, run OCR first and pass the OCR text. The type is voted over the first pages and only that
type's fields are returned; `model.labels` lists all 153 fields and `model.definitions` explains each one. When you know the type,
pass it (`model.extract(text, doc_type="order_confirmation")`) to get that type's field set; fields the model did not find are
not recovered by this.

## Engineering drawings (Drawings v0.1)

```python
from smith_pincette import SmithPincetteDrawings, pdf_images   # pdf_images needs: pip install ".[pdf]"

model = SmithPincetteDrawings.from_pretrained("Holocortex/Smith-Pincette-Drawings", revision="v0.1")
result = model.analyze("drawing.png")                         # or a page from pdf_images("drawing.pdf")
for e in result.entities:
    print(e.id, e.code, e.name, e.box, e.text)                 # e.g. p003 C02 hole_or_thread_callout [812, 400, 905, 431] Ø45 ±0.2 THRU
for r in result.relations:
    print(r.source, r.type, r.target)                         # e.g. p007 MODIFIES p003
print(result.part_type)
```

Three models work together: Scope finds callouts, regions and features (large sheets are tiled), Lens reads each callout as text
and title blocks and tables as JSON, Prism links callouts to each other. Scope and Prism are ONNX graphs. Lens is an adapter for
[`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR) and needs PyTorch: `pip install ".[drawings]"` (about 2.5 GB more on
first use). Without it, pass `read=False` to find callouts and relations only. Render PDFs at about 180 dpi (`pdf_images` does).

## Examples

| Script | What it shows |
| :--- | :--- |
| [`01_quickstart.py`](examples/01_quickstart.py) | download a model, print spans and the masked text (`--model` to pick Sensitive or Sprint) |
| [`02_mask_cli.py`](examples/02_mask_cli.py) | mask a file or stdin from the command line |
| [`03_batch_jsonl.py`](examples/03_batch_jsonl.py) | run over a JSONL file, write spans and masked text per record |
| [`04_labels_and_thresholds.py`](examples/04_labels_and_thresholds.py) | list classes, filter classes, flat thresholds |
| [`05_reversible_masking.py`](examples/05_reversible_masking.py) | replace values with numbered placeholders before an LLM call and restore them in the answer |
| [`06_mcp_server.py`](examples/06_mcp_server.py) | local MCP server so coding agents can detect and mask without sending data out (`pip install ".[mcp]"`) |
| [`07_pages.py`](examples/07_pages.py) | document type and fields of a PDF or of OCR text with Pages |
| [`08_drawings.py`](examples/08_drawings.py) | callouts, their text and their relations on a drawing image or PDF with Drawings |

## Limitations

The models are statistical: they miss some sensitive values and flag some harmless ones. Don't use them as the only
safeguard where a leak has legal or safety consequences.

The credential classes (`password`, `secret_key`, `jwt_token`, `private_key`, `hostname_or_endpoint`) are **experimental**
in this preview and miss many values, especially in config and log lines. Don't use the models as a secret scanner.
See the model cards for details.

Very dense text (many values close together, such as long customer lists) is recalled less well; Sprint returns at most
64 spans per 512-token window. Split such text into smaller records.

Pages: line items are its weakest part (many unit prices and line amounts in real tables are missed). Purchase orders, order
confirmations and delivery notes were learned mainly from generated documents: real ones are often typed as invoices, and a document typed
`other` returns no fields. Use it to pre-fill and cross-check, not to post or pay.

The v0.55 models need package 0.5.5 or newer; package 0.5.5 also runs the v0.5-preview models. Pages v0.55 needs package 0.5.5.2 or newer (GitHub tag v0.55.2).

Drawings: finding callouts on real drawings is the weak point of this preview; it works much better on generated sheets than on
real ones, and Prism has been tested on synthetic sheets only. Lens reads a crop but does not check the value: check critical values
(tolerances, fits, threads) before using them for manufacturing or inspection. For DXF, DWG and vector PDFs, reading text and geometry
from the file itself is more exact.

Drawings v0.1 needs package 0.5.5.4 or newer (GitHub tag v0.55.4).

## Support

Provided as is, without support or warranty. Bug reports are welcome as issues; there is no guaranteed response.

## License

Apache-2.0, for the code here and for the model weights. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
