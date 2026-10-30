"""Step 3: collect document metadata into silver/{doc_id}/meta.json.

Usage:
  uv run python scripts/bronze_to_silver/3_meta.py [--root DIR]

Reads bronze/{doc_id}/item.json + collection.json and the first pages of the clean text from step 2. Safe to rerun.

Sources:
  repository  item.json: title, author, keywords, language, publisher; dc.identifier.citation: degree level/field,
              specialty, year; collection.json: council code and field, e.g. «Д 64.051.13 (Фізико-математичні науки)»
  pdf         title pages (autoreferat first, then dissertation): specialty code and name, defense date, council,
              where the work was done, author's full name, title-page year
  derived     field by specialty code, defense year, human-readable slug
Every field is {"value", "provenance", "source"}. When sources disagree (e.g. dc.date.issued 2017 vs a defense on
1 February 2018) one value is still chosen by a fixed priority, and all candidates go to "conflicts".
Nothing is quarantined here; missing fields are listed in diagnostics.json under "meta".

Output:
  silver/{doc_id}/meta.json
  silver/{doc_id}/diagnostics.json   key "meta": missing fields, number of conflicts
"""
import json, os, re
from ukrscisumm.degrees import field_for_code, parse_council, parse_degree
from ukrscisumm.pipeline import layers, parse_args, silver_docs, update_diagnostics
from ukrscisumm.storage import load, read_pages, save
from ukrscisumm.text import MONTHS, has_cyrillic, is_ukrainian, squash, strip_name, translit

TITLE_PAGES = 3  # the title page and its back side; some PDFs start with a blank cover
SPECIALTY_OLD = re.compile(r'(\d{2}\.\d{2}\.\d{2})')
SPECIALTY_NEW = re.compile(r'(?:спеціальн\w*|^)\s*[:–—-]?\s*(\d{3})\b', re.I | re.M)


def field(value, provenance, source):
    return {'value': value, 'provenance': provenance, 'source': source} if value not in (None, '', []) else None


# ---------------------------------------------------------------- repository

def dc(item, key):
    return [v['value'].strip() for v in item.get('metadata', {}).get(key, []) if (v.get('value') or '').strip()]


def from_repository(item, coll):
    r = {}
    titles = dc(item, 'dc.title')
    r['title'] = field(titles[0].rstrip('. ') if titles else None, 'repository', 'dc.title')
    en = [t for t in dc(item, 'dc.title.alternative') if not has_cyrillic(t)]
    r['title_en'] = field(en[0].rstrip('. ') if en else None, 'repository', 'dc.title.alternative')
    authors = dc(item, 'dc.contributor.author')
    uk = [a for a in authors if is_ukrainian(a)]
    r['author'] = field((uk or authors or [None])[0], 'repository', 'dc.contributor.author')
    subjects = dc(item, 'dc.subject')
    r['keywords'] = field([s for s in subjects if not s.startswith('Research Subject Categories')], 'repository', 'dc.subject')
    r['subject_categories'] = field([s.split('::', 1)[1] for s in subjects if s.startswith('Research Subject Categories::')],
                                    'repository', 'dc.subject')
    r['language'] = field((dc(item, 'dc.language.iso') or [None])[0], 'repository', 'dc.language.iso')
    publisher = (dc(item, 'dc.publisher') or [None])[0]
    r['institution'] = field(publisher and re.sub(r'^Харків\s*:\s*', '', publisher), 'repository', 'dc.publisher')
    r['source_url'] = field((dc(item, 'dc.identifier.uri') or [None])[0], 'repository', 'dc.identifier.uri')
    issued = (dc(item, 'dc.date.issued') or [''])[0]
    r['year_issued'] = field(int(issued[:4]) if re.match(r'\d{4}', issued) else None, 'repository', 'dc.date.issued')

    cit = squash((dc(item, 'dc.identifier.citation') or [''])[0])
    level, degree_field = parse_degree(cit)
    r['degree_level'] = field(level, 'repository', 'dc.identifier.citation')
    r['degree_field'] = field(degree_field, 'repository', 'dc.identifier.citation')
    m = re.search(r'спеціальн\w*\s+(\d{2}\.\d{2}\.\d{2}|\d{3})\s*(.*?)(?=\s*[/(]|\s+[–-]\s+Харків|$)', cit, re.I)
    if m:
        r['specialty_code'] = field(m.group(1), 'repository', 'dc.identifier.citation')
        r['specialty_name'] = field(strip_name(m.group(2)) or None, 'repository', 'dc.identifier.citation')
    m = re.search(r'\b((?:19|20)\d{2})\.?\s*(?:[-–]\s*\d+\s*с\.?)?\s*$', cit)
    r['year_citation'] = field(int(m.group(1)) if m else None, 'repository', 'dc.identifier.citation')

    name = squash(coll.get('name') or '')
    r['council'] = field(parse_council(name), 'repository', 'collection.json name')
    m = re.search(r'\(([^)]+)\)', name)
    r['council_field'] = field(m.group(1).lower() if m else None, 'repository', 'collection.json name')
    return r


# ---------------------------------------------------------------- pdf

def specialty_on(text):
    for line in text.split('\n'):
        m = SPECIALTY_OLD.search(line)
        if m and not re.search(r'УДК|\d{2}\.\d{2}\.\d{4}', line):
            return m.group(1), strip_name(line[m.end():])
        m = SPECIALTY_NEW.search(line)
        if m and re.match(r'\s*[–—-]?\s*[«"“]?[А-ЯІЇЄҐ]', line[m.end():]):
            return m.group(1), strip_name(line[m.end():])
    return None, None


def defense_on(text):
    m = re.search(r'Захист(?:\s+дисертації)?\s+відбудеться\s+(.{0,80}?)\s+(?:о|об)\s+[\d_]', text)
    if not m: return None, None
    s = m.group(1)
    year = re.search(r'\b((?:19|20)\d{2})\b', s)
    day = re.search(r'(\d{1,2})\s*[»”"“]?\s*(' + '|'.join(MONTHS) + r')', s)
    year = int(year.group(1)) if year else None
    date = f'{year}-{MONTHS[day.group(2)]:02d}-{int(day.group(1)):02d}' if day and year else None
    return date, year


def done_at_on(text):
    m = re.search(r'Робот[ау]\s+викона\w*\s+(.+?)(?=\s+Науков\w+\s+(?:керівник|консультант)|\s+Офіційн|$)', text)
    return strip_name(m.group(1))[:400] if m else None


def full_name_on(text, surname):
    if not surname: return None
    for line in text.split('\n'):
        words = line.split()
        if len(words) == 3 and words[0].lower() == surname.lower() and all(re.fullmatch(r"[\w'’ʼ-]+", w) for w in words):
            return ' '.join(w.capitalize() if w.isupper() else w for w in words)
    return None


def title_year_on(text):
    lines = [l for l in text.split('\n') if l.strip()]
    m = re.search(r'[–—-]?\s*((?:19|20)\d{2})\s*(?:р\.?)?\s*$', lines[-1]) if lines else None
    return int(m.group(1)) if m else None


def from_pdf(silver, doc_id, surname):
    """First hit wins, autoreferat before dissertation, page by page. Also returns every hit for conflicts."""
    found = {k: [] for k in ('specialty_code', 'specialty_name', 'defense_date', 'defense_year_line', 'council',
                             'done_at', 'author_full', 'degree_level', 'degree_field', 'year_title_page')}
    for role in ('autoreferat', 'dissertation'):
        pages = read_pages(os.path.join(silver, doc_id, f'{role}.clean.jsonl'), TITLE_PAGES)
        for p in pages:
            text, flat, src = p['text'], squash(p['text']), f"{role} p.{p['page']}"
            code, name = specialty_on(text)
            if code:
                found['specialty_code'].append(field(code, 'pdf', src))
                found['specialty_name'].append(field(name or None, 'pdf', src))
            date, year = defense_on(flat)
            if date: found['defense_date'].append(field(date, 'pdf', src))
            if year: found['defense_year_line'].append(field(year, 'pdf', src))
            found['council'].append(field(parse_council(flat, r'спеціалізованої\s+вченої\s+ради\s+'), 'pdf', src))
            done = done_at_on(flat)
            if done: found['done_at'].append(field(done, 'pdf', src))
            full = full_name_on(text, surname)
            if full: found['author_full'].append(field(full, 'pdf', src))
            level, degree_field = parse_degree(flat, r'ступеня\s+')
            found['degree_level'].append(field(level, 'pdf', src))
            found['degree_field'].append(field(degree_field, 'pdf', src))
            if p is pages[0]:
                y = title_year_on(text)
                if y: found['year_title_page'].append(field(y, 'pdf', src))
    return {k: [v for v in vs if v] for k, vs in found.items()}


# ---------------------------------------------------------------- merge

def norm(v): return squash(str(v)).lower().replace('«', '').replace('»', '') if isinstance(v, str) else v


def pick(name, candidates, conflicts):
    """First non-empty candidate wins; disagreeing candidates are recorded, not dropped."""
    candidates = [c for c in candidates if c]
    if len({json.dumps(norm(c['value']), ensure_ascii=False) for c in candidates}) > 1:
        conflicts.append({'field': name, 'candidates': candidates})
    return candidates[0] if candidates else None


def build(doc_id, item, coll, silver):
    repo = from_repository(item, coll)
    surname = (repo['author'] or {}).get('value', '').split(',')[0].strip() or None
    pdf = from_pdf(silver, doc_id, surname)
    conflicts, meta = [], {'doc_id': doc_id}

    for k in ('title', 'title_en', 'author', 'keywords', 'subject_categories', 'language', 'institution', 'source_url'):
        meta[k] = repo[k]
    meta['author_full'] = pick('author_full', pdf['author_full'][:1], conflicts)
    # The title page states the specialty exactly; the citation was typed in by hand later.
    meta['specialty_code'] = pick('specialty_code', [*pdf['specialty_code'][:1], repo.get('specialty_code')], conflicts)
    meta['specialty_name'] = pick('specialty_name', [*pdf['specialty_name'][:1], repo.get('specialty_name')], conflicts)
    meta['degree_level'] = pick('degree_level', [repo.get('degree_level'), *pdf['degree_level'][:1]], conflicts)
    meta['degree_field'] = pick('degree_field', [repo.get('degree_field'), *pdf['degree_field'][:1], repo['council_field']], conflicts)
    meta['council'] = pick('council', [repo['council'], *pdf['council'][:1]], conflicts)
    meta['defense_date'] = pick('defense_date', pdf['defense_date'][:1], conflicts)
    meta['done_at'] = pick('done_at', pdf['done_at'][:1], conflicts)

    code = (meta['specialty_code'] or {}).get('value')
    branch, how = field_for_code(code)
    meta['field'] = field(branch, 'derived', how)

    # Defense year: the defense date, else the year on the defense line, else the title page, else the repository.
    years = [*(pdf['defense_date'][:1] or pdf['defense_year_line'][:1]), *pdf['year_title_page'],
             repo['year_citation'], repo['year_issued']]
    years = [y if y is None or isinstance(y['value'], int) else {**y, 'value': int(y['value'][:4])} for y in years]
    chosen = pick('year', years, conflicts)
    meta['defense_year'] = field(chosen['value'], 'derived', f"{chosen['provenance']}: {chosen['source']}") if chosen else None

    surname_lat = translit(surname or 'unknown').replace(' ', '-')
    meta['slug'] = field(f"{(chosen or {}).get('value', 'nodate')}_{surname_lat}_{code or 'nocode'}", 'derived',
                         'defense_year + transliterated surname (КМУ 2010) + specialty_code')
    meta['conflicts'] = conflicts
    return meta


REQUIRED = ('title', 'author', 'specialty_code', 'degree_level', 'council', 'defense_year', 'field')


def main():
    a = parse_args('Step 3: collect metadata into meta.json')
    bronze, silver, _ = layers(a.root)
    slugs = {}
    for doc_id in silver_docs(silver):
        item = load(os.path.join(bronze, doc_id, 'item.json'))
        coll_path = os.path.join(bronze, doc_id, 'collection.json')
        meta = build(doc_id, item, load(coll_path) if os.path.exists(coll_path) else {}, silver)
        slug = meta['slug']['value']
        if slug in slugs:  # two theses by the same surname, year and specialty
            meta['slug']['value'] = slug = f"{slug}_{doc_id.rsplit('-', 1)[-1]}"
        slugs[slug] = doc_id
        save(os.path.join(silver, doc_id, 'meta.json'), meta)
        missing = [k for k in REQUIRED if not meta.get(k)]
        update_diagnostics(silver, doc_id, 'meta', {'missing': missing, 'conflicts': len(meta['conflicts'])})
        print(f"{doc_id}: {slug}" + (f"  missing={missing}" if missing else '')
              + ''.join(f"\n  conflict {c['field']}: " + ' vs '.join(f"{x['value']!r} ({x['source']})" for x in c['candidates'])
                        for c in meta['conflicts']))


if __name__ == '__main__':
    main()
