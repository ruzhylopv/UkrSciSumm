"""Step 3: collect document metadata into silver/{doc_id}/meta.json.

Usage:
  python3 scripts/bronze_to_silver/3_meta.py [--root DIR]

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
from common import layers, load, parse_args, save, silver_docs, update_diagnostics

TITLE_PAGES = 3  # the title page and its back side; some PDFs start with a blank cover
MONTHS = {m: i for i, m in enumerate(('січня', 'лютого', 'березня', 'квітня', 'травня', 'червня', 'липня', 'серпня',
                                      'вересня', 'жовтня', 'листопада', 'грудня'), 1)}
LEVELS = {'кандидата': 'candidate', 'доктора': 'doctor', 'доктора філософії': 'phd'}

# Specialty codes before 2016 (ВАК, «01.04.07»): the first two digits are the branch of science.
BRANCHES_OLD = {
    '01': 'фізико-математичні науки', '02': 'хімічні науки', '03': 'біологічні науки', '04': 'геологічні науки',
    '05': 'технічні науки', '06': 'сільськогосподарські науки', '07': 'історичні науки', '08': 'економічні науки',
    '09': 'філософські науки', '10': 'філологічні науки', '11': 'географічні науки', '12': 'юридичні науки',
    '13': 'педагогічні науки', '14': 'медичні науки', '15': 'фармацевтичні науки', '16': 'ветеринарні науки',
    '17': 'мистецтвознавство', '18': 'архітектура', '19': 'психологічні науки', '20': 'військові науки',
    '21': 'національна безпека', '22': 'соціологічні науки', '23': 'політичні науки',
    '24': 'фізичне виховання та спорт', '25': 'державне управління', '26': 'культурологія',
    '27': 'соціальні комунікації',
}
# Specialties since 2016 («091 Біологія»): the first two digits are the field of knowledge.
BRANCHES_NEW = {
    '01': 'Освіта/Педагогіка', '02': 'Культура і мистецтво', '03': 'Гуманітарні науки', '04': 'Богослов’я',
    '05': 'Соціальні та поведінкові науки', '06': 'Журналістика', '07': 'Управління та адміністрування',
    '08': 'Право', '09': 'Біологія', '10': 'Природничі науки', '11': 'Математика та статистика',
    '12': 'Інформаційні технології', '13': 'Механічна інженерія', '14': 'Електрична інженерія',
    '15': 'Автоматизація та приладобудування', '16': 'Хімічна та біоінженерія', '17': 'Електроніка та телекомунікації',
    '18': 'Виробництво та технології', '19': 'Архітектура та будівництво', '20': 'Аграрні науки та продовольство',
    '21': 'Ветеринарна медицина', '22': 'Охорона здоров’я', '23': 'Соціальна робота', '24': 'Сфера обслуговування',
    '25': 'Воєнні науки, національна безпека, безпека державного кордону', '26': 'Цивільна безпека', '27': 'Транспорт',
    '28': 'Публічне управління та адміністрування', '29': 'Міжнародні відносини',
}

# Official Ukrainian transliteration (КМУ 2010); the first value is for the start of a word.
TRANSLIT = {
    'а': 'a', 'б': 'b', 'в': 'v', 'г': 'h', 'ґ': 'g', 'д': 'd', 'е': 'e', 'є': ('ye', 'ie'), 'ж': 'zh', 'з': 'z',
    'и': 'y', 'і': 'i', 'ї': ('yi', 'i'), 'й': ('y', 'i'), 'к': 'k', 'л': 'l', 'м': 'm', 'н': 'n', 'о': 'o',
    'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'у': 'u', 'ф': 'f', 'х': 'kh', 'ц': 'ts', 'ч': 'ch', 'ш': 'sh',
    'щ': 'shch', 'ь': '', 'ю': ('yu', 'iu'), 'я': ('ya', 'ia'), "'": '', '’': '', 'ʼ': '',
}

SPECIALTY_OLD = re.compile(r'(\d{2}\.\d{2}\.\d{2})')
SPECIALTY_NEW = re.compile(r'(?:спеціальн\w*|^)\s*[:–—-]?\s*(\d{3})\b', re.I | re.M)
DEGREE = re.compile(r'(кандидата|доктора)\s+(філософії|[\w-]+\s+наук)', re.I)
COUNCIL = re.compile(r'\b([ДКС]Ф?)\s*(\d{2}\.\d{3}\.\d{2,3})')


def field(value, provenance, source):
    return {'value': value, 'provenance': provenance, 'source': source} if value not in (None, '', []) else None


def squash(text): return ' '.join(text.split())


def strip_name(s):
    """Trim dashes, punctuation and quotes around a name, keeping quotes that are part of it («Полтавський …»)."""
    s = re.sub(r'^[\s:–—-]+|[\s.,;]+$', '', s)
    for o, c in (('«', '»'), ('“', '”'), ('„', '“'), ('"', '"')):
        if s.startswith(o) and s.endswith(c) and s.count(o) + s.count(c) <= 2: s = s[1:-1]
        elif s.startswith(o) and s.count(c) < s.count(o): s = s[1:]
        elif s.endswith(c) and s.count(o) < s.count(c): s = s[:-1]
    return s.strip(' .,;')


def nominative(degree_field):
    """«фізико-математичних наук» -> «фізико-математичні науки» (the citation uses the genitive)."""
    return re.sub(r'(\w)их\b', r'\1і', degree_field.lower()).replace('наук', 'науки').replace('наукии', 'науки')


def translit(text):
    words = []
    for w in re.findall(r"[\w'’ʼ]+", text.lower()):
        out = []
        for i, c in enumerate(w):
            t = TRANSLIT.get(c, c)
            if c == 'г' and i and w[i - 1] == 'з': t = 'gh'  # «зг» -> «zgh», not «zh»
            out.append(t[0 if i == 0 else 1] if isinstance(t, tuple) else t)
        words.append(''.join(out))
    return ' '.join(words)


def first(meta_values):
    return next((v['value'] for v in meta_values if v), None)


# ---------------------------------------------------------------- repository

def dc(item, key):
    return [v['value'].strip() for v in item.get('metadata', {}).get(key, []) if (v.get('value') or '').strip()]


def is_ukrainian(s): return bool(re.search(r'[іїєґІЇЄҐ]', s)) or not re.search(r'[ыэъё]', s, re.I) and bool(re.search(r'[а-я]', s, re.I))


def from_repository(item, coll):
    r = {}
    titles = dc(item, 'dc.title')
    r['title'] = field(titles[0].rstrip('. ') if titles else None, 'repository', 'dc.title')
    en = [t for t in dc(item, 'dc.title.alternative') if not re.search(r'[а-яіїє]', t, re.I)]
    r['title_en'] = field(en[0].rstrip('. ') if en else None, 'repository', 'dc.title.alternative')
    authors = dc(item, 'dc.contributor.author')
    uk = [a for a in authors if re.search(r'[а-яіїє]', a, re.I) and is_ukrainian(a)]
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
    m = DEGREE.search(cit)
    if m:
        r['degree_level'] = field(LEVELS['доктора філософії' if m.group(2).lower() == 'філософії' else m.group(1).lower()],
                                  'repository', 'dc.identifier.citation')
        if m.group(2).lower() != 'філософії':
            r['degree_field'] = field(nominative(m.group(2)), 'repository', 'dc.identifier.citation')
    m = re.search(r'спеціальн\w*\s+(\d{2}\.\d{2}\.\d{2}|\d{3})\s*(.*?)(?=\s*[/(]|\s+[–-]\s+Харків|$)', cit, re.I)
    if m:
        r['specialty_code'] = field(m.group(1), 'repository', 'dc.identifier.citation')
        r['specialty_name'] = field(strip_name(m.group(2)) or None, 'repository', 'dc.identifier.citation')
    m = re.search(r'\b((?:19|20)\d{2})\.?\s*(?:[-–]\s*\d+\s*с\.?)?\s*$', cit)
    r['year_citation'] = field(int(m.group(1)) if m else None, 'repository', 'dc.identifier.citation')

    name = squash(coll.get('name') or '')
    m = COUNCIL.search(name)
    r['council'] = field(f'{m.group(1)} {m.group(2)}' if m else None, 'repository', 'collection.json name')
    m = re.search(r'\(([^)]+)\)', name)
    r['council_field'] = field(m.group(1).lower() if m else None, 'repository', 'collection.json name')
    return r


# ---------------------------------------------------------------- pdf

def read_pages(silver, doc_id, role):
    path = os.path.join(silver, doc_id, f'{role}.clean.jsonl')
    if not os.path.exists(path): return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for _, l in zip(range(TITLE_PAGES), f)]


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
        pages = read_pages(silver, doc_id, role)
        for p in pages:
            text, flat, src = p['text'], squash(p['text']), f"{role} p.{p['page']}"
            code, name = specialty_on(text)
            if code:
                found['specialty_code'].append(field(code, 'pdf', src))
                found['specialty_name'].append(field(name or None, 'pdf', src))
            date, year = defense_on(flat)
            if date: found['defense_date'].append(field(date, 'pdf', src))
            if year: found['defense_year_line'].append(field(year, 'pdf', src))
            m = re.search(r'спеціалізованої\s+вченої\s+ради\s+' + COUNCIL.pattern, flat)
            if m: found['council'].append(field(f'{m.group(1)} {m.group(2)}', 'pdf', src))
            done = done_at_on(flat)
            if done: found['done_at'].append(field(done, 'pdf', src))
            full = full_name_on(text, surname)
            if full: found['author_full'].append(field(full, 'pdf', src))
            m = re.search(r'ступеня\s+' + DEGREE.pattern, flat, re.I)
            if m:
                phd = m.group(2).lower() == 'філософії'
                found['degree_level'].append(field(LEVELS['доктора філософії' if phd else m.group(1).lower()], 'pdf', src))
                if not phd: found['degree_field'].append(field(nominative(m.group(2)), 'pdf', src))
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
    if code and '.' in code:
        meta['field'] = field(BRANCHES_OLD.get(code[:2]), 'derived', f'specialty_code {code} (ВАК branch {code[:2]})')
    elif code:
        meta['field'] = field(BRANCHES_NEW.get(code[:2]), 'derived', f'specialty_code {code} (field of knowledge {code[:2]})')
    else:
        meta['field'] = None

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
