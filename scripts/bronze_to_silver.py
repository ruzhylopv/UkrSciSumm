"""Build the silver layer from bronze. Step 1: assign a role to every file in each bronze document.

Usage:
  python3 bronze_to_silver.py [--root DIR]

Every run rebuilds {root}/silver/ and {root}/quarantine/ from scratch (both are derived from bronze only).

Roles: dissertation, autoreferat, review, other. Signals, most reliable first; the first one that answers wins:
  title   text of the title page (first page with real text): «Автореферат дисертації…», «Дисертація на здобуття…»,
          «Кваліфікаційна наукова праця», «ВІДГУК офіційного опонента»
  name    file name (dis_, aref_, Відзив, «Дисертація», «Автореферат», «Відгук»)
  desc    dc.description of the bitstream in bitstreams.json
  pages   page count: autoreferat 16–40, dissertation > 100
A document goes to quarantine unless it has exactly one dissertation and exactly one autoreferat.

Output:
  silver/{doc_id}/roles.json     per-file role, the signal that decided it, every signal's vote, page count
  quarantine/{doc_id}.json       reason + the same per-file roles
Requires: pip install pymupdf
"""
import argparse, json, os, re, shutil, sys
import pymupdf

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
ROLES = ('dissertation', 'autoreferat', 'review', 'other')
MIN_TITLE_CHARS = 100  # a page with less text is a scan or blank cover, not a usable title page

# Order matters: a review talks about «дисертацію», an autoreferat says «дисертації на здобуття».
TEXT_PATTERNS = [
    ('review', re.compile(r'\b(відгук|відзив)\b\W+(\w+\W+){0,3}опонент', re.I)),
    ('autoreferat', re.compile(r'\bавтореферат\b\W+дисертаці', re.I)),
    ('dissertation', re.compile(r'кваліфікаційна\W+наукова\W+праця|\bдисертація\b', re.I)),
]
NAME_PATTERNS = [
    ('review', re.compile(r'відгук|відзив|opponent|review', re.I)),
    ('autoreferat', re.compile(r'^aref|автореферат|autoref', re.I)),
    ('dissertation', re.compile(r'^dis[_\-. ]|дисертац|dissert', re.I)),
]


def match(patterns, text):
    for role, rx in patterns:
        if text and rx.search(text): return role
    return None


def squash(text):
    """Collapse whitespace and undo letter-spacing like «А В Т О Р Е Ф Е Р А Т»."""
    text = ' '.join(text.split())
    return re.sub(r'(?<!\w)(?:\w ){3,}\w(?!\w)', lambda m: m.group(0).replace(' ', ''), text)


def by_pages(n):
    if n is None: return None
    if 16 <= n <= 40: return 'autoreferat'
    if n > 100: return 'dissertation'
    return None


def title_page(doc):
    for i, page in enumerate(doc):
        if i >= 3: break
        text = squash(page.get_text())
        if len(text) >= MIN_TITLE_CHARS: return text
    return None


def describe(bitstreams):
    out = {}
    for bs in bitstreams:
        vals = (bs.get('metadata') or {}).get('dc.description') or []
        out[bs['name']] = ' '.join(v.get('value') or '' for v in vals).strip()
    return out


def classify(path, description):
    name = os.path.basename(path)
    rec = {'file': name, 'pages': None, 'error': None}
    title = None
    try:
        with pymupdf.open(path) as doc:
            rec['pages'] = doc.page_count
            title = title_page(doc)
    except Exception as e:
        rec['error'] = repr(e)
    votes = {
        'title': match(TEXT_PATTERNS, title),
        'name': match(NAME_PATTERNS, os.path.splitext(name)[0]),
        'desc': match(TEXT_PATTERNS, description) or match(NAME_PATTERNS, description),
        'pages': by_pages(rec['pages']),
    }
    decided = next((s for s, v in votes.items() if v), None)
    rec['role'] = votes[decided] if decided else 'other'
    rec['decided_by'] = decided
    rec['votes'] = votes
    rec['conflict'] = len({v for v in votes.values() if v}) > 1
    rec['has_text'] = title is not None
    return rec


def gate(files):
    counts = {r: sum(f['role'] == r for f in files) for r in ROLES}
    d, a = counts['dissertation'], counts['autoreferat']
    if d == 1 and a == 1: return counts, None
    if d == 0 and a == 0: reason = 'no dissertation and no autoreferat'
    elif a == 0: reason = 'dissertation without autoreferat'
    elif d == 0: reason = 'autoreferat without dissertation'
    else: reason = f'ambiguous: {d} dissertation(s), {a} autoreferat(s)'
    return counts, reason


def process(folder):
    doc_id = os.path.basename(folder)
    bs_path = os.path.join(folder, 'bitstreams.json')
    desc = describe(json.load(open(bs_path, encoding='utf-8'))) if os.path.exists(bs_path) else {}
    pdfs = sorted(f for f in os.listdir(folder) if f.lower().endswith('.pdf'))
    files = [classify(os.path.join(folder, f), desc.get(f, '')) for f in pdfs]
    counts, reason = gate(files)
    return doc_id, {'doc_id': doc_id, 'counts': counts, 'files': files}, reason


def save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.normpath(DATA_ROOT))
    a = ap.parse_args()
    bronze, silver, quarantine = (os.path.join(a.root, d) for d in ('bronze', 'silver', 'quarantine'))
    if not os.path.isdir(bronze): sys.exit(f'no bronze layer at {bronze}')
    for d in (silver, quarantine):
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)

    ok = bad = 0
    for name in sorted(os.listdir(bronze)):
        folder = os.path.join(bronze, name)
        if not os.path.isdir(folder): continue
        doc_id, result, reason = process(folder)
        roles = ', '.join(f"{r}={n}" for r, n in result['counts'].items() if n)
        if reason:
            save(os.path.join(quarantine, f'{doc_id}.json'), {'reason': reason, 'stage': 'roles', **result})
            bad += 1; print(f'{doc_id}: QUARANTINE ({reason}) [{roles}]')
        else:
            save(os.path.join(silver, doc_id, 'roles.json'), result)
            ok += 1; print(f'{doc_id}: ok [{roles}]')
        for f in result['files']:
            if f['conflict'] or f['error']:
                print(f"  ! {f['file']}: role={f['role']} by {f['decided_by']}, votes={f['votes']}"
                      + (f", error={f['error']}" if f['error'] else ''))
    print(f'\n{ok} to silver, {bad} to quarantine')


if __name__ == '__main__':
    main()
