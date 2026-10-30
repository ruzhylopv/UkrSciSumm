"""Step 4: recover the structure of the dissertation and the autoreferat.

Usage:
  uv run python scripts/bronze_to_silver/4_structure.py [--root DIR]

Reads silver/{doc_id}/{role}.clean.jsonl from step 2. Safe to rerun. Reviews are out of scope.

Every section keeps its bounds: {"start", "end", "pages": [first, last], "text"}. start/end are character offsets into
the clean pages joined with "\\n" (ukrscisumm.storage.read_text), and text == joined[start:end]. Bibliography,
appendices and per-chapter reference lists keep bounds only, no text.

Dissertation: annotation_uk, annotation_en, publications, toc (entries with printed page numbers), introduction,
  chapters[{n, title, headings[{number, title, start, page}], body, conclusions, references}], conclusions{items},
  bibliography, appendices.
  The table of contents is parsed first: it gives the full titles, so headings wrapped over several lines in the body
  are read up to the ToC title, and subheadings missing their number in the body are found by their title.
Autoreferat: general_characteristic (+ the stated number of chapters), main_content, introduction_summary,
  chapter_summaries{n}, conclusions{items}, publications, annotations{uk, ru, en}.
  Chapter summaries start at «У першому розділі», «Другий розділ ‒», «У розділі 3»; with no such markers, at a line
  that starts with the dissertation's chapter title.

Quarantine: no chapters or no general conclusions in the dissertation, no conclusions in the autoreferat, or the
number of chapters found in the dissertation differs from the number the autoreferat states.

Output:
  silver/{doc_id}/dissertation.json
  silver/{doc_id}/autoreferat.json
  silver/{doc_id}/diagnostics.json   key "structure": what was found, chapter counts, warnings
  quarantine/{doc_id}.json           stage "structure"
"""
import bisect, os, re
from ukrscisumm.pipeline import layers, parse_args, quarantine, silver_docs, update_diagnostics
from ukrscisumm.storage import load, read_text, save
from ukrscisumm.text import squash

PARSER = 'structure/1'
FRONT_PAGES = 40     # annotations, publications and the ToC are within the first pages
MAX_TITLE_LINES = 6  # a heading never wraps over more lines than this
MAX_PREAMBLE = 0.3   # share of a conclusions section that may precede its point 1
LEADERS = re.compile(r'(\.{4,}|…{2,}|_{4,}|·{4,})')

NUM = r'(\d{1,2}|[IVXІХ]{1,5})'  # Arabic or Roman, with Cyrillic І and Х
ORDINALS = {'перш': 1, 'друг': 2, 'трет': 3, 'четверт': 4, 'п[’\'ʼ]?ят': 5, 'шост': 6, 'сьом': 7, 'восьм': 8}
COUNTS = {'двох': 2, 'трьох': 3, 'чотирьох': 4, 'п[’\'ʼ]?яти': 5, 'шести': 6, 'семи': 7, 'восьми': 8}


def rx(pattern): return re.compile(pattern, re.I)


def lone(pattern): return rx(r'^\s*' + pattern + r'\s*[.:]?\s*$')


# Dissertation headings. «lone» ones must be the whole line, so prose like «висновки. Разом з…» never matches.
D_ANNOT_UK = lone(r'анотація')
D_ANNOT_EN = lone(r'(abstract|summary|annotation)')
D_PUBS = rx(r'^\s*(список|перелік)\s+(\w+\s+){0,2}(праць|публікацій)\b')
D_TOC = lone(r'зміст')
D_ABBR = rx(r'^\s*(перелік|список)\s+(умовних\s+)?(скорочень|позначень)\b')
D_INTRO = lone(r'вступ')
D_CHAPTER = rx(r'^\s*розділ\s+' + NUM + r'\b\.?\s*(.*)$')
D_CH_CONCL = rx(r'^\s*висновки\s+(до|по)\s+(розділу\s*' + NUM + r'|' + NUM + r'[\s-]*(го\s+)?розділу)\b\.?')
D_CH_REFS = rx(r'^\s*(список\s+(використаних\s+)?(джерел|літератури)|джерела\s+(та|і)\s+література).{0,40}\bрозділу\b')
D_CONCL = lone(r'(загальні\s+)?висновки')
D_BIB = rx(r'^\s*(список\s+(використан\w+|цитован\w+)\s+(джерел|літератур)\w*|список\s+літератури|'
           r'джерела\s+(та|і)\s+література|література)\b(?!.*\bрозділу\b).{0,60}$')
D_APPX = rx(r'^\s*додат(ок|ки)\b.{0,30}$')
D_SECTION = re.compile(r'^\s*(\d{1,2}(?:\. ?\d{1,2}){1,2})\.?\s*(?=[^\W\d_]|[«"“])(.+)$')  # «1.1.», «1. 1»

# Autoreferat headings.
A_GENERAL = rx(r'^\s*загальна\s+характеристика\b')
A_MAIN = rx(r'^\s*основний\s+зміст\b')
A_CONCL = lone(r'(загальні\s+)?висновки')
A_PUBS = rx(r'^\s*((список|перелік)\s+(\w+\s+){0,2}(праць|публікацій)|(основні\s+)?(положення|результати)\b.{0,80}'
            r'(опубліковано|викладено))')
A_ANNOT = {'uk': lone(r'анотація'), 'ru': lone(r'аннотация'), 'en': lone(r'(abstract|summary|annotation)')}
A_BACK = rx(r'підписано\s+до\s+друку|^\s*автореферат\s*$')
A_INTRO_MARK = rx(r'^\s*(у|в)\s+вступі\b')
SENTENCE = r'(?:^\s*|(?<=[.!?] ))'
A_CH_MARKS = [
    rx(SENTENCE + r'(?:(?:у|в)\s+)?(' + '|'.join(ORDINALS) + r')\w*\s+розділ'),
    rx(SENTENCE + r'(?:(?:у|в)\s+)?розділ\w*\s+' + NUM + r'\b'),
]
A_COUNT = rx(r'(\d{1,2}|' + '|'.join(COUNTS) + r')\s+розділ')
ITEM = re.compile(r'^\s*(\d{1,2})[.)]\s+\S', re.M)


def to_int(s):
    """«3» -> 3, «IV» / Cyrillic «ІV» -> 4."""
    if s.isdigit(): return int(s)
    vals = {'I': 1, 'V': 5, 'X': 10}
    s = s.upper().replace('І', 'I').replace('Х', 'X')
    n = 0
    for a, b in zip(s, s[1:] + ' '):
        n += -vals[a] if vals.get(b, 0) > vals[a] else vals[a]
    return n


def ordinal(word):
    return next(n for stem, n in ORDINALS.items() if re.match(stem, word, re.I))


def not_toc(m):
    """A heading in the body, not a ToC line: no dot leaders and no page number at the end («РОЗДІЛ 1» ends with
    the chapter number, not a page)."""
    s = m.string
    return not LEADERS.search(s) and (not re.search(r'\s\d{1,3}\s*$', s) or re.fullmatch(r'\s*розділ\s+\S+\s*', s, re.I))


def section_number(m): return m.group(1).replace(' ', '')


def norm(s):
    """Letters and digits only, lowercase: compares a heading wrapped over lines with its ToC title."""
    return re.sub(r'[\W_]', '', s.lower())


def is_upper(s):
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 3 and sum(c.isupper() for c in letters) / len(letters) >= 0.8


class Doc:
    """The joined clean text, its lines with offsets, and spans that know their pages."""

    def __init__(self, path):
        self.text, self.starts = read_text(path)
        self.lines, pos = [], 0
        for line in self.text.split('\n'):
            self.lines.append((pos, line)); pos += len(line) + 1
        self.line_starts = [p for p, _ in self.lines]
        self.n_pages = len(self.starts)

    def page(self, offset): return bisect.bisect_right(self.starts, offset)

    def line_at(self, offset): return bisect.bisect_right(self.line_starts, offset) - 1

    def end_of(self, i): return self.lines[i][0] + len(self.lines[i][1])

    def page_line(self, n):
        """Index of the first line of page n (or len(lines) past the end)."""
        return self.line_at(self.starts[n - 1]) if n <= self.n_pages else len(self.lines)

    def bounds(self, start, end):
        """Trim whitespace; None for an empty span."""
        s = self.text[start:end]
        start, end = start + len(s) - len(s.lstrip()), end - len(s) + len(s.rstrip())
        return {'start': start, 'end': end, 'pages': [self.page(start), self.page(end - 1)]} if end > start else None

    def span(self, start, end):
        b = self.bounds(start, end)
        return {**b, 'text': self.text[b['start']:b['end']]} if b else None

    def find(self, pattern, lo=0, hi=None, test=None):
        """First line index in [lo, hi) matching pattern (and test(match), if given), with its match."""
        for i in range(lo, len(self.lines) if hi is None else min(hi, len(self.lines))):
            m = pattern.search(self.lines[i][1])
            if m and (test is None or test(m)): return i, m
        return None, None

    def title(self, i, first, toc_title=None, hi=None):
        """Read a heading that starts on line i with `first` and may wrap. A following line belongs to it if it continues
        the ToC title, or if it is all caps after an all-caps line (the ToC wording may differ: «методологія, методи»
        vs «МЕТОДОЛОГІЯ І МЕТОДИ»). Blank lines are skipped until the ToC title is read in full.
        Returns (title, index of the line after it)."""
        parts, j, hi = [first] if first.strip() else [], i + 1, min(hi or len(self.lines), i + 1 + MAX_TITLE_LINES)
        target = norm(toc_title or '')
        while j < hi:
            line = self.lines[j][1]
            if not line.strip():
                if parts and not target: break
                j += 1; continue
            joined = norm(' '.join(parts + [line]))
            # the ToC may be cut short («…квітень» for «…квітень 1918 р.)»): a line may run past it
            fits = target and joined and (target.startswith(joined) or joined.startswith(target))
            caps = is_upper(line) and (not parts or is_upper(parts[-1]))
            if not (fits or caps): break
            parts.append(line); j += 1
            if target and joined.startswith(target): break
        title = re.sub(r'(\w)- (\w)', r'\1-\2', squash(' '.join(parts))).strip(' .')
        return title or squash(toc_title or ''), j


def items(doc, sec):
    """Numbered points 1., 2., 3. … of a conclusions section. Numbering must run 1, 2, 3 without gaps, which skips
    numbers inside the prose; a second «1.» (the start of a publication list) ends it. A list that starts late
    (preamble over MAX_PREAMBLE of the section) is a periodization inside prose conclusions, not their points."""
    if not sec: return {'preamble': None, 'items': []}
    found, want = [], 1
    for m in ITEM.finditer(doc.text, sec['start'], sec['end']):
        if int(m.group(1)) == want: found.append(m.start()); want += 1
        elif found and int(m.group(1)) == 1: break
    if len(found) < 2 or found[0] - sec['start'] > MAX_PREAMBLE * (sec['end'] - sec['start']):
        return {'preamble': None, 'items': []}
    ends = found[1:] + [sec['end']]
    return {'preamble': doc.span(sec['start'], found[0]),
            'items': [{'n': k, **doc.span(a, b)} for k, (a, b) in enumerate(zip(found, ends), 1)]}


# ---------------------------------------------------------------- dissertation: table of contents

def toc_kind(title):
    if m := D_CHAPTER.match(title): return 'chapter', to_int(m.group(1))
    if m := D_CH_CONCL.match(title): return 'chapter_conclusions', to_int(m.group(3) or m.group(4))
    if D_CH_REFS.match(title): return 'chapter_references', None
    if m := D_SECTION.match(title): return 'section', section_number(m)
    for kind, pattern in (('introduction', D_INTRO), ('conclusions', D_CONCL), ('abbreviations', D_ABBR),
                          ('bibliography', D_BIB), ('appendices', D_APPX)):
        if pattern.match(title): return kind, None
    return 'other', None


def parse_toc(doc, lo, hi):
    """Entries end with a printed page number, after dot leaders or spaces; titles may wrap over lines."""
    entries, buf = [], []

    def flush(page):
        title = re.sub(r'(\w)- (\w)', r'\1-\2', squash(LEADERS.sub(' ', ' '.join(buf)))).strip(' .…:')
        buf.clear()
        if not title: return
        kind, key = toc_kind(title)
        if kind == 'other' and page is None and entries: entries[-1]['title'] += ' ' + title; return  # orphan wrap
        entries.append({'kind': kind, 'key': key, 'title': title, 'page': page})

    for i in range(lo + 1, hi):
        line = doc.lines[i][1].strip()
        if not line: continue
        if buf and toc_kind(line)[0] != 'other': flush(None)  # a new entry starts, the previous had no page
        m = re.match(r'^(.*?)(?:\s*[.…_·]{2,}\s*|\s+)(\d{1,3})$', line)
        if m and not re.fullmatch(r'розділ\s+\S+', m.group(1).strip(), re.I):
            buf.append(m.group(1)); flush(int(m.group(2)))
        else: buf.append(line)
    if buf: flush(None)
    for e in entries:  # titles without their «Розділ 1.» / «1.1.» prefix
        if e['kind'] == 'chapter': e['title'] = D_CHAPTER.match(e['title']).group(2).strip(' .') or e['title']
        if e['kind'] == 'section': e['title'] = D_SECTION.match(e['title']).group(2).strip(' .')
    return entries


# ---------------------------------------------------------------- dissertation

def front(doc, toc_i, body_i):
    """Annotations and the publication list before the ToC; each ends where the next front heading starts."""
    hi = toc_i if toc_i is not None else doc.page_line(FRONT_PAGES)
    found = {}
    for key, pattern in (('annotation_uk', D_ANNOT_UK), ('annotation_en', D_ANNOT_EN), ('publications', D_PUBS)):
        i, _ = doc.find(pattern, 0, hi)
        if i is not None: found[key] = i
    stops = sorted(list(found.values()) + [x for x in (toc_i, body_i) if x is not None])
    out = {}
    for key in ('annotation_uk', 'annotation_en', 'publications'):
        i = found.get(key)
        nxt = next((s for s in stops if s > i), None) if i is not None else None
        out[key] = doc.span(doc.end_of(i), doc.lines[nxt][0]) if nxt is not None else None
    return out


def find_chapters(doc, lo, hi, toc):
    """Chapter headings in order 1, 2, 3…; the first heading for the expected number after the previous one wins."""
    toc_titles = {e['key']: e['title'] for e in toc if e['kind'] == 'chapter'}
    heads, want, i = [], 1, lo
    while True:
        test = lambda m, w=want: to_int(m.group(1)) == w and not_toc(m) and \
                                 (not m.group(2) or re.match(r'[«"“(]?[^\W\d_]', m.group(2)) and
                                  (m.group(2)[0].isupper() or not m.group(2)[0].isalpha()))
        i, m = doc.find(D_CHAPTER, i, hi, test)
        if i is None: break
        title, body_i = doc.title(i, m.group(2), toc_titles.get(want), hi)
        heads.append({'n': want, 'line': i, 'title': title, 'body_line': body_i})
        want += 1; i = body_i
    return heads


def find_headings(doc, n, lo, hi, toc):
    """Numbered subheadings n.1, n.2, n.2.1… in increasing order; ToC subheadings the body prints without a number
    (or glued to the text) are then searched by their title."""
    toc_titles = {e['key']: e['title'] for e in toc if e['kind'] == 'section' and e['key'].split('.')[0] == str(n)}
    out, last = [], ()
    for i in range(lo, hi):
        m = D_SECTION.match(doc.lines[i][1])
        if not m or not not_toc(m) or len(m.group(0)) > 250: continue
        number = section_number(m)
        key = tuple(map(int, number.split('.')))
        if key[0] != n or key <= last: continue
        title, _ = doc.title(i, m.group(2), toc_titles.get(number), hi)
        out.append({'number': number, 'title': title, 'start': doc.lines[i][0] + len(doc.lines[i][1]) -
                    len(doc.lines[i][1].lstrip()), 'page': doc.page(doc.lines[i][0]), 'found_by': 'number'})
        last = key
    have = {h['number'] for h in out}
    for number, title in toc_titles.items():
        if number in have: continue
        words = re.findall(r'[^\W\d_]{2,}', title)[:5]
        if len(words) < 2: continue
        pattern = rx(r'^\s*(' + re.escape(number) + r'\.?\s*)?' + r'\W+'.join(map(re.escape, words)))
        i, _ = doc.find(pattern, lo, hi)
        if i is not None:
            out.append({'number': number, 'title': title, 'start': doc.lines[i][0], 'page': doc.page(doc.lines[i][0]),
                        'found_by': 'toc_title'})
    return sorted(out, key=lambda h: tuple(map(int, h['number'].split('.'))))


def parse_dissertation(doc):
    warnings = []
    toc_i, _ = doc.find(D_TOC, 0, doc.page_line(FRONT_PAGES))
    after_toc = (toc_i or -1) + 1
    intro_i, _ = doc.find(D_INTRO, after_toc, test=not_toc)
    abbr_i, _ = doc.find(D_ABBR, after_toc, intro_i, not_toc)
    body_i = abbr_i if abbr_i is not None else intro_i
    toc = parse_toc(doc, toc_i, body_i if body_i is not None else doc.page_line(FRONT_PAGES)) if toc_i is not None else []
    if toc_i is None: warnings.append('no table of contents')

    chapters_from = body_i if body_i is not None else after_toc
    heads = find_chapters(doc, chapters_from, None, toc)
    last_i = heads[-1]['body_line'] if heads else chapters_from
    last_cc, _ = doc.find(D_CH_CONCL, last_i) if heads else (None, None)
    concl_i, _ = doc.find(D_CONCL, last_cc if last_cc is not None else last_i)
    bib_i, _ = doc.find(D_BIB, concl_i if concl_i is not None else last_i)
    appx_i, _ = doc.find(D_APPX, bib_i if bib_i is not None else last_i)
    tail = [x for x in (concl_i, bib_i, appx_i) if x is not None]
    end_line = lambda i: doc.lines[i][0] if i is not None and i < len(doc.lines) else len(doc.text)

    chapters = []
    for k, h in enumerate(heads):
        hi = heads[k + 1]['line'] if k + 1 < len(heads) else (tail[0] if tail else len(doc.lines))
        cc_i, _ = doc.find(D_CH_CONCL, h['body_line'], hi, lambda m: to_int(m.group(3) or m.group(4)) == h['n'])
        if cc_i is None: cc_i, _ = doc.find(D_CH_CONCL, h['body_line'], hi, lambda m: not (m.group(3) or m.group(4)))
        refs_i, _ = doc.find(D_CH_REFS, cc_i if cc_i is not None else h['body_line'], hi)
        body_hi = cc_i if cc_i is not None else (refs_i if refs_i is not None else hi)
        conclusions = None
        if cc_i is not None:  # «Висновки до розділу 4. Кооперований сектор…»: the run-in text belongs to it
            m = D_CH_CONCL.match(doc.lines[cc_i][1])
            conclusions = doc.span(doc.lines[cc_i][0] + m.end(), end_line(refs_i if refs_i is not None else hi))
        else: warnings.append(f"chapter {h['n']}: no «Висновки до розділу»")
        chapters.append({
            'n': h['n'], 'title': h['title'],
            **doc.bounds(doc.lines[h['line']][0], end_line(hi)),
            'headings': find_headings(doc, h['n'], h['body_line'], body_hi, toc),
            'body': doc.span(doc.lines[h['body_line']][0] if h['body_line'] < len(doc.lines) else len(doc.text),
                             end_line(body_hi)),
            'conclusions': conclusions,
            'references': doc.bounds(doc.lines[refs_i][0], end_line(hi)) if refs_i is not None else None,
        })

    stop = lambda i: next((x for x in tail if x > i), None)
    conclusions = doc.span(doc.end_of(concl_i), end_line(stop(concl_i))) if concl_i is not None else None
    toc_chapters = sorted(e['key'] for e in toc if e['kind'] == 'chapter')
    if toc and toc_chapters != [c['n'] for c in chapters]:
        warnings.append(f"chapters in ToC {toc_chapters} vs body {[c['n'] for c in chapters]}")
    for key, i in (('introduction', intro_i), ('bibliography', bib_i), ('appendices', appx_i)):
        if i is None: warnings.append(f'no {key}')
    return {
        **front(doc, toc_i, body_i),
        'toc': {**doc.bounds(doc.lines[toc_i][0], end_line(body_i)), 'entries': toc} if toc_i is not None else None,
        'introduction': doc.span(doc.end_of(intro_i), end_line(heads[0]['line'] if heads else stop(intro_i)))
                        if intro_i is not None else None,
        'chapters': chapters,
        'conclusions': {**conclusions, **items(doc, conclusions)} if conclusions else None,
        'bibliography': doc.bounds(doc.lines[bib_i][0], end_line(appx_i)) if bib_i is not None else None,
        'appendices': doc.bounds(doc.lines[appx_i][0], len(doc.text)) if appx_i is not None else None,
    }, warnings


# ---------------------------------------------------------------- autoreferat

def chapter_markers(doc, lo, hi, dis_chapters):
    """[(n, offset, how)] in increasing n and offset."""
    text = doc.text[lo:hi]
    hits = []
    for pattern in A_CH_MARKS:
        for m in re.finditer(pattern.pattern, text, re.I | re.M):
            n = ordinal(m.group(1)) if pattern is A_CH_MARKS[0] else to_int(m.group(1))
            hits.append((m.start() + len(m.group(0)) - len(m.group(0).lstrip()) + lo, n, 'marker'))
    if not hits:  # no «У першому розділі»: a line that starts with the dissertation's chapter title
        for c in dis_chapters:
            words = re.findall(r'[^\W\d_]+', c['title'])[:4]
            if len(words) < 2: continue
            # «Результати та обговорення» is printed as «Результати досліджень та їх обговорення»
            patterns = [r'^\s*' + r'\W+(?:\w+\W+){0,2}'.join(map(re.escape, words))]
            if re.search(r'огляд', c['title'], re.I): patterns.append(r'^\s*(?:(?:у|в)\s+)?огляд\w*\s+літератури')
            for pattern in patterns:
                i, _ = doc.find(rx(pattern), doc.line_at(lo), doc.line_at(hi) + 1)
                if i is not None and lo <= doc.lines[i][0] < hi:
                    hits.append((doc.lines[i][0] + len(doc.lines[i][1]) - len(doc.lines[i][1].lstrip()), c['n'], 'title'))
                    break
    out, want = [], 1
    for pos, n, how in sorted(hits):
        if n >= want and (not out or pos > out[-1][1]):
            out.append((n, pos, how)); want = n + 1
    return out


def parse_autoreferat(doc, dis_chapters):
    warnings = []
    gen_i, _ = doc.find(A_GENERAL)
    main_i, _ = doc.find(A_MAIN, gen_i or 0)
    concl_i, _ = doc.find(A_CONCL, main_i if main_i is not None else (gen_i or 0))
    after = concl_i if concl_i is not None else (main_i or 0)
    pubs_i, _ = doc.find(A_PUBS, after)
    annot = {k: doc.find(p, after)[0] for k, p in A_ANNOT.items()}
    last_annot = max([i for i in annot.values() if i is not None], default=None)
    back_i, _ = doc.find(A_BACK, last_annot + 1) if last_annot is not None else (None, None)
    back_i = doc.page_line(doc.page(doc.lines[back_i][0])) if back_i is not None else None  # the whole back cover
    anchors = sorted(i for i in (gen_i, main_i, concl_i, pubs_i, back_i, *annot.values()) if i is not None)
    end_line = lambda i: doc.lines[i][0] if i is not None else len(doc.text)
    nxt = lambda i: next((a for a in anchors if a > i), None)
    section = lambda i: doc.span(doc.end_of(i), end_line(nxt(i))) if i is not None else None

    general, main, conclusions = section(gen_i), section(main_i), section(concl_i)
    stated = None
    if general and (m := A_COUNT.search(general['text'])):
        w = m.group(1)
        stated = int(w) if w.isdigit() else next(n for stem, n in COUNTS.items() if re.fullmatch(stem, w, re.I))

    summaries, intro_summary = {}, None
    if main:
        marks = chapter_markers(doc, main['start'], main['end'], dis_chapters)
        ends = [p for _, p, _ in marks[1:]] + [main['end']]
        summaries = {str(n): {**doc.span(p, e), 'found_by': how} for (n, p, how), e in zip(marks, ends)}
        i, _ = doc.find(A_INTRO_MARK, doc.line_at(main['start']), doc.line_at(main['end']) + 1)
        if i is not None:
            intro_summary = doc.span(doc.lines[i][0], marks[0][1] if marks else main['end'])
        missing = [c['n'] for c in dis_chapters if str(c['n']) not in summaries]
        if missing: warnings.append(f'no chapter summary for chapters {missing}')
    for key, i in (('general_characteristic', gen_i), ('main_content', main_i), ('publications', pubs_i)):
        if i is None: warnings.append(f'no {key}')
    return {
        'general_characteristic': general, 'stated_chapters': stated,
        'main_content': doc.bounds(main['start'], main['end']) if main else None,
        'introduction_summary': intro_summary,
        'chapter_summaries': summaries,
        'conclusions': {**conclusions, **items(doc, conclusions)} if conclusions else None,
        'publications': section(pubs_i),
        'annotations': {k: section(i) for k, i in annot.items()},
    }, warnings


# ---------------------------------------------------------------- main

def gate(dis, aref):
    problems = []
    if not dis['chapters']: problems.append('dissertation: no chapters found')
    if not dis['conclusions']: problems.append('dissertation: no general conclusions')
    if not aref['conclusions']: problems.append('autoreferat: no conclusions')
    stated = aref['stated_chapters']
    if dis['chapters'] and stated and stated != len(dis['chapters']):
        problems.append(f"chapter count: {len(dis['chapters'])} in the dissertation, autoreferat states {stated}")
    return '; '.join(problems) or None


def summary(dis, aref, dis_warn, aref_warn):
    return {
        'parser': PARSER,
        'dissertation': {
            'chapters': len(dis['chapters']),
            'toc_chapters': len([e for e in (dis['toc'] or {}).get('entries', []) if e['kind'] == 'chapter']),
            'headings': sum(len(c['headings']) for c in dis['chapters']),
            'chapter_conclusions': sum(c['conclusions'] is not None for c in dis['chapters']),
            'conclusion_items': len((dis['conclusions'] or {}).get('items', [])),
            'found': [k for k in ('annotation_uk', 'annotation_en', 'publications', 'toc', 'introduction',
                                  'conclusions', 'bibliography', 'appendices') if dis[k]],
            'warnings': dis_warn,
        },
        'autoreferat': {
            'stated_chapters': aref['stated_chapters'],
            'chapter_summaries': sorted(map(int, aref['chapter_summaries'])),
            'summaries_found_by': sorted({s['found_by'] for s in aref['chapter_summaries'].values()}),
            'conclusion_items': len((aref['conclusions'] or {}).get('items', [])),
            'annotations': [k for k, v in aref['annotations'].items() if v],
            'found': [k for k in ('general_characteristic', 'main_content', 'introduction_summary', 'conclusions',
                                  'publications') if aref[k]],
            'warnings': aref_warn,
        },
    }


def main():
    a = parse_args('Step 4: recover the structure of the dissertation and the autoreferat')
    _, silver, _ = layers(a.root)
    ok = bad = 0
    for doc_id in silver_docs(silver):
        folder = os.path.join(silver, doc_id)
        try:
            dis, dis_warn = parse_dissertation(Doc(os.path.join(folder, 'dissertation.clean.jsonl')))
            aref, aref_warn = parse_autoreferat(Doc(os.path.join(folder, 'autoreferat.clean.jsonl')), dis['chapters'])
            reason, diag = gate(dis, aref), summary(dis, aref, dis_warn, aref_warn)
        except Exception as e:
            reason, diag = f'structure parsing failed: {e!r}', {'parser': PARSER}
        if reason:
            quarantine(a.root, doc_id, 'structure', reason, {**load(os.path.join(folder, 'roles.json')), 'structure': diag})
            bad += 1; print(f'{doc_id}: QUARANTINE ({reason})'); continue

        head = {'doc_id': doc_id, 'parser': PARSER, 'offsets': 'characters in the clean pages joined with "\\n"'}
        save(os.path.join(folder, 'dissertation.json'), {**head, 'role': 'dissertation', **dis})
        save(os.path.join(folder, 'autoreferat.json'), {**head, 'role': 'autoreferat', **aref})
        update_diagnostics(silver, doc_id, 'structure', diag)
        d, r = diag['dissertation'], diag['autoreferat']
        print(f"{doc_id}: ok dis {d['chapters']} ch, {d['headings']} headings, {d['chapter_conclusions']} ch.concl, "
              f"{d['conclusion_items']} items | aref summaries {r['chapter_summaries']} by {r['summaries_found_by']}, "
              f"{r['conclusion_items']} items, annot {r['annotations']}"
              + ''.join(f'\n  ! {w}' for w in d['warnings'] + r['warnings']))
        ok += 1
    print(f'\n{ok} kept in silver, {bad} to quarantine')


if __name__ == '__main__':
    main()
