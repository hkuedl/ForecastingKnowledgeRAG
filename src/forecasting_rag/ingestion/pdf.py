"""Optional layout-aware PDF to page-marked Markdown adapter."""
from pathlib import Path
from ..runtime.artifacts import atomic_write_text


def extract_pdf(pdf_path, destination):
    try:
        import pymupdf4llm
    except ImportError:
        raise RuntimeError('PDF input requires installation with the [pdf] extra') from None
    # Preserve the extractor output, including table/code formatting, per PDF page.
    pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    if not pages:
        raise ValueError('PDF extraction produced no pages')
    source = ''.join(f'<!-- PDF page {i} -->\n\n{page["text"]}\n\n'
                     for i, page in enumerate(pages, 1))
    atomic_write_text(destination, source)
    return source, {'pdf_path': str(Path(pdf_path).resolve()), 'page_count': len(pages),
                    'extractor': 'pymupdf4llm',
                    'limitations': ['No OCR is performed; scanned pages may contain no text.',
                                    'Visual table, equation and reading-order fidelity requires later review.']}
