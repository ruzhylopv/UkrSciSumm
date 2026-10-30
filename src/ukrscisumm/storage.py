"""JSON files and page-per-line JSONL files ({"page": 1, "text": ...})."""
import json, os
from itertools import islice


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save(path, obj):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def write_pages(path, pages):
    """pages: list of page texts; page numbers start at 1 and match the PDF."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for n, text in enumerate(pages, 1):
            f.write(json.dumps({'page': n, 'text': text}, ensure_ascii=False) + '\n')


def read_pages(path, limit=None):
    """[{"page": n, "text": ...}, ...], optionally only the first `limit` pages; [] if the file is missing."""
    if not os.path.exists(path): return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in islice(f, limit)]


PAGE_JOIN = '\n'


def read_text(path):
    """The whole document as one string: page texts joined with PAGE_JOIN. Returns (text, starts), where starts[n - 1]
    is the offset of page n. Character offsets in dissertation.json / autoreferat.json point into this string."""
    pages = [p['text'] for p in read_pages(path)]
    starts, pos = [], 0
    for t in pages:
        starts.append(pos); pos += len(t) + len(PAGE_JOIN)
    return PAGE_JOIN.join(pages), starts
