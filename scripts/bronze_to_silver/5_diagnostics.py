"""Step 5: final checks before the gold layer, and a report on the documents that fail them.

Usage:
  uv run python scripts/bronze_to_silver/5_diagnostics.py [--root DIR]

Reads everything steps 1–4 wrote to silver/{doc_id}/ and the PDFs in bronze/{doc_id}/. Safe to rerun. Nothing is
quarantined or removed: a failing document stays in silver with "gate": {"passed": false} so the parser can be fixed
and the step rerun. Gold takes only documents that passed.

Checks:
  dissertation      exactly one dissertation (roles.json)
  text              its text was extracted and is not a scan: no needs_ocr, enough Cyrillic (also for the autoreferat)
  structure         step 4 parsed both files without an error
  chapters          at least MIN_CHAPTERS chapters in the dissertation
  summaries         with an autoreferat: its chapter summaries are numbered exactly as the dissertation's chapters
                    (same count, same numbers). This is the data point gold is built on (chapter -> chapter summary),
                    so every failure gets a debug block: chapters from the body and the ToC, the count the autoreferat
                    states, the summaries found, the lines mentioning «розділ» that were not taken, and which side
                    (dissertation chapters or autoreferat summaries) is the likely culprit.

Output:
  silver/{doc_id}/diagnostics.json   keys "inputs" (SHA-256 of the PDFs), "versions", "gate"
  silver/_gate.json                  every document: passed, failed checks, debug block for chapter mismatches
  silver/_gate.md                    the same for reading, chapter mismatches first
On every run the terminal shows which documents started or stopped passing since the previous _gate.json.
"""
import bisect, hashlib, os, re, subprocess
from ukrscisumm.pipeline import layers, parse_args, silver_docs, update_diagnostics
from ukrscisumm.storage import load, read_text, save
from ukrscisumm.text import squash

MIN_CHAPTERS = 2
MIN_CYRILLIC = 0.5   # same threshold as step 2
MAX_CANDIDATES = 30  # «розділ» lines listed per file in a mismatch report
CHECKS = ('dissertation', 'text', 'structure', 'chapters', 'summaries')
DIS_HEAD = re.compile(r'^\s*розділ\b', re.I)
AREF_MENTION = re.compile(r'(?<!під)розділ', re.I)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def pdftotext_version():
    r = subprocess.run(['pdftotext', '-v'], capture_output=True, text=True)
    m = re.search(r'version\s+(\S+)', r.stderr + r.stdout)
    return m.group(1) if m else None


def load_if(path): return load(path) if os.path.exists(path) else None


# ---------------------------------------------------------------- chapter mismatch debug

def lines_matching(path, pattern, lo=0, hi=None):
    """[(page, offset, line)] for lines of the joined clean text in [lo, hi) that match pattern."""
    text, starts = read_text(path)
    out, pos = [], 0
    for line in text.split('\n'):
        if pos >= lo and (hi is None or pos < hi) and pattern.search(line):
            out.append((bisect.bisect_right(starts, pos), pos, squash(line)))
        pos += len(line) + 1
    return out


def suspects(n_dis, n_toc, stated, n_sum):
    """Which parser to look at first. The ToC and the count the autoreferat states are independent of the chapter
    parser, so when they agree with each other and not with it, the dissertation side is wrong."""
    out = []
    if (n_toc and n_dis != n_toc) or (stated and n_dis != stated): out.append('dissertation chapters')
    if n_sum != n_dis and (not out or (stated and n_sum != stated)): out.append('autoreferat summaries')
    return out or ['unknown']


def mismatch(folder, dis, aref):
    chapters = dis['chapters']
    toc = [e for e in (dis.get('toc') or {}).get('entries', []) if e['kind'] == 'chapter']
    summaries = aref['chapter_summaries']
    dis_nums, sum_nums = [c['n'] for c in chapters], sorted(map(int, summaries))
    taken = {c['start'] for c in chapters}
    dis_lines = [{'page': p, 'line': l[:150], 'taken': o in taken}
                 for p, o, l in lines_matching(os.path.join(folder, 'dissertation.clean.jsonl'), DIS_HEAD)]
    main = aref.get('main_content')
    starts = {s['start'] for s in summaries.values()}
    aref_lines = [{'page': p, 'line': l[:150], 'taken': any(o <= s <= o + len(l) for s in starts)}
                  for p, o, l in lines_matching(os.path.join(folder, 'autoreferat.clean.jsonl'), AREF_MENTION,
                                                main['start'], main['end'])] if main else []
    return {
        'counts': {'dissertation': len(chapters), 'toc': len(toc), 'stated_in_autoreferat': aref['stated_chapters'],
                   'summaries': len(summaries)},
        'suspect': suspects(len(chapters), len(toc), aref['stated_chapters'], len(summaries)),
        'missing_summaries': [n for n in dis_nums if n not in sum_nums],
        'extra_summaries': [n for n in sum_nums if n not in dis_nums],
        'dissertation_chapters': [{'n': c['n'], 'title': c['title'], 'pages': c['pages']} for c in chapters],
        'toc_chapters': [{'n': e['key'], 'title': e['title'], 'page': e['page']} for e in toc],
        'summaries': [{'n': int(n), 'found_by': s['found_by'], 'pages': s['pages'], 'head': squash(s['text'][:150])}
                      for n, s in sorted(summaries.items(), key=lambda kv: int(kv[0]))],
        'main_content_pages': main['pages'] if main else None,
        'dissertation_lines': dis_lines[:MAX_CANDIDATES],
        'autoreferat_lines': aref_lines[:MAX_CANDIDATES],
    }


# ---------------------------------------------------------------- checks

def check(ok, detail): return {'ok': bool(ok), 'detail': detail}


def gate(folder, roles, diag):
    counts = roles['counts']
    has_aref = counts.get('autoreferat', 0) == 1
    checks, debug = {}, None
    checks['dissertation'] = check(counts.get('dissertation') == 1, f"{counts.get('dissertation', 0)} dissertation(s)")

    text = diag.get('text', {})
    bad = [f"{r}: " + ('missing' if r not in text else 'needs_ocr' if text[r]['needs_ocr'] else
                       f"cyrillic {text[r]['cyrillic_ratio']}")
           for r in ('dissertation', 'autoreferat') if (r == 'dissertation' or has_aref) and
           (r not in text or text[r]['needs_ocr'] or text[r]['cyrillic_ratio'] < MIN_CYRILLIC)]
    checks['text'] = check(not bad, '; '.join(bad) or 'ok')

    st = diag.get('structure', {})
    dis = load_if(os.path.join(folder, 'dissertation.json'))
    aref = load_if(os.path.join(folder, 'autoreferat.json')) if has_aref else None
    checks['structure'] = check(dis and not st.get('error') and (aref or not has_aref),
                                st.get('error') or ('ok' if dis else 'step 4 output missing'))
    if not dis: return checks, debug

    n = len(dis['chapters'])
    checks['chapters'] = check(n >= MIN_CHAPTERS, f'{n} chapter(s)')
    if aref:
        dis_nums = [c['n'] for c in dis['chapters']]
        sum_nums = sorted(map(int, aref['chapter_summaries']))
        ok = n > 0 and sum_nums == dis_nums
        checks['summaries'] = check(ok, f'{len(sum_nums)} summaries {sum_nums} for {n} chapters {dis_nums}')
        if not ok: debug = mismatch(folder, dis, aref)
    return checks, debug


# ---------------------------------------------------------------- report

def md_report(results, changes):
    out = ['# Gate before gold', '']
    passed = [d for d, r in results.items() if r['passed']]
    out.append(f'{len(passed)} of {len(results)} documents pass.')
    for name in CHECKS:
        failed = [d for d, r in results.items() if name in r['failed']]
        if failed: out.append(f'- `{name}` fails for {len(failed)}: ' + ', '.join(failed))
    if changes['fixed'] or changes['broke']:
        out += ['', f"Since the previous run: now pass {changes['fixed'] or '—'}, now fail {changes['broke'] or '—'}"]
    mism = {d: r for d, r in results.items() if r.get('chapter_mismatch')}
    if mism: out += ['', '## Chapter / summary mismatches', '']
    for d, r in mism.items():
        m = r['chapter_mismatch']
        c = m['counts']
        out += [f'### {d}', '',
                f"dissertation **{c['dissertation']}**, ToC {c['toc']}, autoreferat states {c['stated_in_autoreferat']}, "
                f"summaries **{c['summaries']}** → suspect: **{', '.join(m['suspect'])}**",
                f"missing summaries {m['missing_summaries']}, extra {m['extra_summaries']}, "
                f"main content on pages {m['main_content_pages']}", '',
                '| n | dissertation chapter | pages | ToC title | ToC page |', '|---|---|---|---|---|']
        toc = {e['n']: e for e in m['toc_chapters']}
        for k in sorted({x['n'] for x in m['dissertation_chapters']} | set(toc)):
            ch = next((x for x in m['dissertation_chapters'] if x['n'] == k), {})
            out.append(f"| {k} | {ch.get('title', '—')} | {ch.get('pages', '—')} | {toc.get(k, {}).get('title', '—')} "
                       f"| {toc.get(k, {}).get('page', '—')} |")
        out += ['', 'Summaries found:', '']
        out += [f"- {s['n']} ({s['found_by']}, p. {s['pages']}): {s['head']}" for s in m['summaries']] or ['- none']
        for key, label in (('dissertation_lines', 'Dissertation lines starting with «розділ»'),
                           ('autoreferat_lines', 'Autoreferat main-content lines mentioning «розділ»')):
            out += ['', f'{label} (✓ = taken):', '']
            out += [f"- p. {x['page']} {'✓' if x['taken'] else '·'} {x['line']}" for x in m[key]] or ['- none']
        out.append('')
    others = {d: r for d, r in results.items() if r['failed'] and not r.get('chapter_mismatch')}
    if others: out += ['', '## Other failures', '']
    out += [f"- {d}: " + '; '.join(f"{k}: {r['checks'][k]['detail']}" for k in r['failed']) for d, r in others.items()]
    return '\n'.join(out) + '\n'


def main():
    a = parse_args('Step 5: final checks before gold, report on failures')
    bronze, silver, _ = layers(a.root)
    versions = {'pdftotext': pdftotext_version()}
    report_json, report_md = os.path.join(silver, '_gate.json'), os.path.join(silver, '_gate.md')
    previous = (load_if(report_json) or {}).get('documents', {})

    results = {}
    for doc_id in silver_docs(silver):
        folder = os.path.join(silver, doc_id)
        roles = load(os.path.join(folder, 'roles.json'))
        diag = load_if(os.path.join(folder, 'diagnostics.json')) or {}
        inputs = {f['file']: {'role': f['role'], 'sha256': sha256(os.path.join(bronze, doc_id, f['file']))}
                  for f in roles['files'] if os.path.exists(os.path.join(bronze, doc_id, f['file']))}
        checks, debug = gate(folder, roles, diag)
        failed = [k for k in CHECKS if k in checks and not checks[k]['ok']]
        result = {'passed': not failed, 'failed': failed, 'checks': checks}
        update_diagnostics(silver, doc_id, 'inputs', inputs)
        update_diagnostics(silver, doc_id, 'versions', {**versions, 'structure': diag.get('structure', {}).get('parser')})
        update_diagnostics(silver, doc_id, 'gate', {**result, 'chapter_mismatch': debug})
        results[doc_id] = {**result, **({'chapter_mismatch': debug} if debug else {})}
        if failed:
            print(f'{doc_id}: FAIL ' + '; '.join(f"{k}: {checks[k]['detail']}" for k in failed)
                  + (f"\n  suspect: {', '.join(debug['suspect'])}" if debug else ''))

    was = {d: r['passed'] for d, r in previous.items()}
    changes = {'fixed': sorted(d for d, r in results.items() if r['passed'] and was.get(d) is False),
               'broke': sorted(d for d, r in results.items() if not r['passed'] and was.get(d) is True)}
    save(report_json, {'versions': versions, 'changes': changes, 'documents': results})
    with open(report_md, 'w', encoding='utf-8') as f: f.write(md_report(results, changes))

    n_pass = sum(r['passed'] for r in results.values())
    print(f'\n{n_pass} of {len(results)} pass the gate')
    for name in CHECKS:
        n = sum(name in r['failed'] for r in results.values())
        if n: print(f'  {name}: {n} fail')
    if previous: print(f"since the previous run: now pass {changes['fixed'] or '—'}, now fail {changes['broke'] or '—'}")
    print(f'report: {report_md}')


if __name__ == '__main__':
    main()
