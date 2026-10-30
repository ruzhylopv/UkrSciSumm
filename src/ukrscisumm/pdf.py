"""Text extraction from PDFs. Requires pdftotext from poppler (brew install poppler)."""
import subprocess


def pdftotext(path):
    """`pdftotext -layout`, one string per PDF page (split on form feeds)."""
    r = subprocess.run(['pdftotext', '-layout', '-enc', 'UTF-8', path, '-'], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(f'pdftotext exit {r.returncode}: {r.stderr.strip()[-300:]}')
    pages = r.stdout.split('\f')
    return pages[:-1] if pages and not pages[-1].strip() else pages  # output ends with a form feed
