"""Smith-Pincette Model Family: local span extraction for personal data and business document pages (preview)."""

from smith_pincette.pages import DocumentResult, Field, SmithPincettePages, pdf_pages
from smith_pincette.pipeline import Span, SmithPincette

__version__ = "0.5.5.2"  # release v0.55.2: Sensitive and Sprint v0.55, Pages v0.5
__all__ = ["DocumentResult", "Field", "SmithPincette", "SmithPincettePages", "Span", "__version__", "pdf_pages"]
