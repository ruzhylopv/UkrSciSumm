"""Step 2: extract the text of the dissertation and the autoreferat page by page and run quality checks.

Usage:
  python3 scripts/bronze_to_silver/2_texts.py [--root DIR]

Reads silver/{doc_id}/roles.json from step 1 and the PDFs from bronze/{doc_id}/. Safe to rerun: it overwrites its
own outputs. Documents it quarantines are removed from silver, so rerun step 1 to bring them back.

Text: `pdftotext -layout`, split on form feeds, so every line can be traced to its PDF page. Checks per file:
  broken font  pages whose Cyrillic came out as shifted Latin-Extended/IPA codepoints are repaired by fix_glyphs()
  scan         median < MIN_PAGE_CHARS non-space characters per page -> needs_ocr, quarantine
  Cyrillic     share of Cyrillic among letters after the fix < MIN_CYRILLIC -> quarantine
The clean text drops page numbers, running headers/footers and figure/table debris (lines with almost no words).

Output:
  silver/{doc_id}/{role}.raw.jsonl       pdftotext output as is, one line per page: {"page": 1, "text": ...}
  silver/{doc_id}/{role}.clean.jsonl     glyphs fixed, headers/page numbers/debris removed, same page numbering
  silver/{doc_id}/diagnostics.json       key "text": {role: checks, glyph-fixed pages, what was removed}
  quarantine/{doc_id}.json               stage "text", reason, roles + the text diagnostics
Requires: pdftotext from poppler (brew install poppler)
"""
import json, os, re, statistics, subprocess
from collections import Counter
from common import layers, load, parse_args, quarantine, silver_docs, update_diagnostics

TEXT_ROLES = ('dissertation', 'autoreferat')
MIN_PAGE_CHARS = 200    # median non-space chars per page below this = scanned PDF
MIN_CYRILLIC = 0.5      # share of Cyrillic among letters
MIN_BROKEN = 3          # a page is glyph-broken if it has at least this many shifted letters and more than real Cyrillic
EDGE_LINES = 3          # how many lines at the top/bottom of a page can hold a header or footer
HEADER_SHARE = 0.3      # a top/bottom line repeated on this share of pages is a running header/footer

# Some fonts map Cyrillic to codepoints 0x1D6 below the real ones (а U+0430 -> ɚ U+025A); Ukrainian-only
# letters and the Symbol font's Greek have their own offsets. Seen in ekhnuir-13880/dis_Bliznuk.pdf.
SHIFTED = range(0x023A, 0x027A)  # -> А..я
GLYPH_EXTRAS = {
    'ȯ': 'Є', 'ȱ': 'І', 'Ȳ': 'Ї', 'ʈ': 'Ґ', 'ɽ': 'є', 'ɿ': 'і', 'ʀ': 'ї', 'ʉ': 'ґ', 'ɺ': 'ё', 'ʋ': '№',
    'ǻ': 'Δ', 'ȕ': 'β', 'Ȗ': 'γ', 'ș': 'θ', 'Ȝ': 'λ', 'ȝ': 'μ', 'Ȟ': 'ν', 'ĳ': 'φ', 'ʌ': 'π',
}
GLYPH_TABLE = {**{c: chr(c + 0x1D6) for c in SHIFTED}, **{ord(k): v for k, v in GLYPH_EXTRAS.items()}}
PAGE_NUMBER = re.compile(r'^[-–—\s]*\d{1,4}[-–—\s]*$')


def is_cyrillic(c): return 'Ѐ' <= c <= 'ӿ'
def is_shifted(c): return ord(c) in SHIFTED or c in GLYPH_EXTRAS


def cyrillic_ratio(text):
    letters = [c for c in text if c.isalpha()]
    return sum(map(is_cyrillic, letters)) / (len(letters) or 1)


def is_broken(page):
    """References and English pages mix healthy Latin with broken Cyrillic, so compare against Cyrillic only."""
    shifted = sum(map(is_shifted, page))
    return shifted >= MIN_BROKEN and shifted > sum(map(is_cyrillic, page))


def fix_glyphs(text):
    """Undo the shifted-Cyrillic font mapping. Only call on pages detected as broken: the table is not reversible."""
    return text.translate(GLYPH_TABLE)


def pdftotext(path):
    r = subprocess.run(['pdftotext', '-layout', '-enc', 'UTF-8', path, '-'], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(f'pdftotext exit {r.returncode}: {r.stderr.strip()[-300:]}')
    pages = r.stdout.split('\f')
    return pages[:-1] if pages and not pages[-1].strip() else pages  # output ends with a form feed


def edge_key(line):
    return re.sub(r'\d+', '#', ' '.join(line.split()).lower())


def is_debris(line):
    """Axis labels, table cells, formula fragments: no word of 3+ letters, and either nothing but digits/symbols
    or spread over layout columns. Keeps the tails of prose lines like «с. 125]» or «[279]."""
    s = line.strip()
    if not s or re.search(r'[^\W\d_]{3,}', s): return False
    if re.search(r'\S {3,}\S', s): return True
    return not re.search(r'[^\W\d_]', s) and not re.search(r'[.\]);,]$', s)


def clean_pages(pages):
    split = [p.split('\n') for p in pages]
    edges = lambda ls: [i for i, l in enumerate(ls) if l.strip()][:EDGE_LINES] + \
                       [i for i, l in enumerate(ls) if l.strip()][-EDGE_LINES:]
    counts = Counter(k for ls in split for k in {edge_key(ls[i]) for i in edges(ls)} if not PAGE_NUMBER.match(k.replace('#', '1')))
    min_repeat = max(3, HEADER_SHARE * len(pages))
    headers = {k for k, n in counts.items() if n >= min_repeat}
    removed = {'page_numbers': 0, 'headers': 0, 'debris': 0}
    out = []
    for ls in split:
        nonempty = [i for i, l in enumerate(ls) if l.strip()]
        drop = set()
        for i in edges(ls):
            if edge_key(ls[i]) in headers: drop.add(i); removed['headers'] += 1
        for i in nonempty[:1] + nonempty[-1:]:
            if i not in drop and PAGE_NUMBER.match(ls[i]): drop.add(i); removed['page_numbers'] += 1
        kept = []
        for i, l in enumerate(ls):
            if i in drop: continue
            if is_debris(l): removed['debris'] += 1; continue
            kept.append(' '.join(l.split()))
        out.append(re.sub(r'\n{3,}', '\n\n', '\n'.join(kept)).strip())
    return out, {**removed, 'header_lines': sorted(headers)}


def extract(path):
    raw = pdftotext(path)
    fixed, glyph_pages = [], []
    for n, page in enumerate(raw, 1):
        if is_broken(page):
            page = fix_glyphs(page); glyph_pages.append(n)
        fixed.append(page)
    clean, removed = clean_pages(fixed)
    chars = [len(''.join(p.split())) for p in raw]
    median = statistics.median(chars) if chars else 0
    cyr_raw = cyrillic_ratio(''.join(raw))
    cyr = cyrillic_ratio(''.join(clean))
    diag = {
        'pages': len(raw), 'glyph_fixed_pages': glyph_pages,
        'median_chars_per_page': median, 'low_text_pages': [n for n, c in enumerate(chars, 1) if c < MIN_PAGE_CHARS],
        'needs_ocr': median < MIN_PAGE_CHARS,
        'cyrillic_ratio_raw': round(cyr_raw, 3), 'cyrillic_ratio': round(cyr, 3), 'removed': removed,
    }
    return raw, clean, diag


def text_stage(folder, files):
    out, problems = {}, []
    for f in files:
        if f['role'] not in TEXT_ROLES: continue
        raw, clean, diag = extract(os.path.join(folder, f['file']))
        diag = {'file': f['file'], **diag}
        out[f['role']] = (raw, clean, diag)
        if diag['needs_ocr']: problems.append(f"{f['role']}: needs_ocr (median {diag['median_chars_per_page']} chars/page)")
        elif diag['cyrillic_ratio'] < MIN_CYRILLIC: problems.append(f"{f['role']}: cyrillic ratio {diag['cyrillic_ratio']}")
    return out, '; '.join(problems) or None


def save_pages(path, pages):
    with open(path, 'w', encoding='utf-8') as f:
        for n, text in enumerate(pages, 1):
            f.write(json.dumps({'page': n, 'text': text}, ensure_ascii=False) + '\n')


def main():
    a = parse_args('Step 2: extract page-level text and run quality checks')
    bronze, silver, _ = layers(a.root)
    ok = bad = 0
    for doc_id in silver_docs(silver):
        roles = load(os.path.join(silver, doc_id, 'roles.json'))
        try:
            texts, reason = text_stage(os.path.join(bronze, doc_id), roles['files'])
        except Exception as e:
            texts, reason = {}, f'text extraction failed: {e!r}'
        diag = {role: d for role, (_, _, d) in texts.items()}
        if reason:
            quarantine(a.root, doc_id, 'text', reason, {**roles, 'text': diag})
            bad += 1; print(f'{doc_id}: QUARANTINE ({reason})'); continue

        out = os.path.join(silver, doc_id)
        for role, (raw, clean, _) in texts.items():
            save_pages(os.path.join(out, f'{role}.raw.jsonl'), raw)
            save_pages(os.path.join(out, f'{role}.clean.jsonl'), clean)
        update_diagnostics(silver, doc_id, 'text', diag)
        notes = '; '.join(f"{r}: {d['pages']}p cyr={d['cyrillic_ratio']}"
                          + (f", glyphs fixed on {len(d['glyph_fixed_pages'])}p" if d['glyph_fixed_pages'] else '')
                          for r, d in diag.items())
        ok += 1; print(f'{doc_id}: ok {notes}')
    print(f'\n{ok} kept in silver, {bad} to quarantine')


if __name__ == '__main__':
    main()
