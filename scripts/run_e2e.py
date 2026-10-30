"""End to end: fetch a list of handles into bronze, run bronze -> silver steps 1–5, report how many survive each layer.

Usage:
  uv run python scripts/run_e2e.py data/handles1.txt [--root DIR] [--skip-fetch] [--report-only]

Every step runs as its own script, in order, and its output goes to the terminal as usual; a step that exits with an
error stops the run. The funnel is then counted from what is on disk, not from the step logs, for the documents in the
handles file only (bronze may hold more; step 1 processes all of it):
  input       unique handle URLs in the file
  bronze      fetched: bronze/{doc_id}/receipt.json exists
  roles       step 1 found one dissertation + one autoreferat (else quarantine, stage "roles")
  text        step 2 extracted usable text (else quarantine, stage "text")
  structure   step 4 parsed both files without an error
  gate        step 5 passed: ready for gold
Every document that drops out is listed under the layer it was lost at, with the reason.

Output:
  silver/_funnel.json   counts per layer + every lost document with its reason
  silver/_funnel.md     the same for reading
--report-only recounts from disk without running anything; --skip-fetch runs steps 1–5 on what bronze already has.

TODO: the run stops at silver for now. Once the silver -> gold steps exist, add them to the run and a "gold" layer
to the funnel (documents that made it into gold/benchmark/pairs.jsonl), so the report covers bronze -> silver -> gold.
"""
import argparse, datetime, os, subprocess, sys
from ukrscisumm.pipeline import DATA_ROOT, layers
from ukrscisumm.storage import load, save
from bronze_injection import doc_id_of

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
LAYERS = ['input', 'bronze', 'roles', 'text', 'structure', 'gate']
STEPS = ['1_roles.py', '2_texts.py', '3_meta.py', '4_structure.py', '5_diagnostics.py']


def doc_ids(bronze, urls):
    """{url: doc_id}. A fetched item is found by the URL its receipt.json was given (a hdl.handle.net link only says
    which repository it is in once resolved); one not fetched yet gets the id its URL would have."""
    fetched = {}
    for d in os.listdir(bronze) if os.path.isdir(bronze) else []:
        if r := load_if(os.path.join(bronze, d, 'receipt.json')):
            for key in ('given_url', 'handle_url'):
                if key in r: fetched[r[key]] = d
    return {u: fetched.get(u) or doc_id_of(u) for u in urls}


def read_handles(path):
    urls = [l.strip() for l in open(path, encoding='utf-8') if l.strip() and not l.startswith('#')]
    return list(dict.fromkeys(urls))


def run(script, *args):
    print(f"\n{'=' * 20} {os.path.relpath(script, SCRIPTS)} {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable, script, *args])
    if r.returncode: sys.exit(f'{os.path.basename(script)} exited with {r.returncode}, stopping')


def load_if(path):
    return load(path) if os.path.exists(path) else None


def funnel(root, urls):
    bronze, silver, quarantine = layers(root)
    gate = (load_if(os.path.join(silver, '_gate.json')) or {}).get('documents', {})
    alive = {d: u for u, d in doc_ids(bronze, urls).items()}
    counts, lost = {'input': len(alive)}, {}

    def keep(stage, why):
        """why(doc_id) -> reason it is lost at this stage, or None if it goes on."""
        for d in list(alive):
            if (reason := why(d)) is not None:
                lost.setdefault(stage, []).append({'doc_id': d, 'url': alive.pop(d), 'reason': reason})
        counts[stage] = len(alive)

    def quarantined(stage):
        def why(d):
            q = load_if(os.path.join(quarantine, f'{d}.json'))
            if q and q.get('stage') == stage: return q.get('reason', '?')
            if stage == 'roles' and not os.path.exists(os.path.join(silver, d, 'roles.json')):
                return 'not in silver (step 1 not run since the fetch?)'
            return None
        return why

    keep('bronze', lambda d: None if os.path.exists(os.path.join(bronze, d, 'receipt.json')) else 'not fetched')
    keep('roles', quarantined('roles'))
    keep('text', quarantined('text'))

    def structure(d):
        if not os.path.exists(os.path.join(silver, d, 'roles.json')): return 'not in silver'
        st = (load_if(os.path.join(silver, d, 'diagnostics.json')) or {}).get('structure')
        if st is None: return 'step 4 not run'
        return st.get('error')
    keep('structure', structure)

    def gated(d):
        g = gate.get(d)
        if g is None: return 'not in _gate.json (step 5 not run?)'
        return None if g['passed'] else ', '.join(g['failed'])
    keep('gate', gated)

    return {'counts': counts, 'lost': lost, 'passed': sorted(alive)}


def md(report):
    c, lines = report['counts'], [f"# Funnel: {report['handles']}", '', f"{report['at']}", '', '| layer | docs | lost |',
                                  '|---|---|---|']
    prev = None
    for s in LAYERS:
        lines.append(f"| {s} | {c[s]} | {'' if prev is None else prev - c[s]} |"); prev = c[s]
    for s in LAYERS:
        if report['lost'].get(s):
            lines += ['', f'## lost at {s}', *[f"- {x['doc_id']}: {x['reason']}" for x in report['lost'][s]]]
    lines += ['', '## passed the gate', *[f'- {d}' for d in report['passed']]]
    return '\n'.join(lines) + '\n'


def print_report(report):
    c, w = report['counts'], max(map(len, LAYERS))
    print(f"\n{'=' * 20} funnel for {report['handles']}")
    prev = None
    for s in LAYERS:
        drop = '' if prev is None or prev == c[s] else f'   (-{prev - c[s]})'
        print(f'  {s:<{w}}  {c[s]:>4}{drop}'); prev = c[s]
    for s in LAYERS:
        for x in report['lost'].get(s, []):
            print(f"  lost at {s:<{w}}  {x['doc_id']}: {x['reason']}")


def main():
    ap = argparse.ArgumentParser(description='Fetch handles into bronze, run bronze -> silver, report the funnel')
    ap.add_argument('handles', help='file with item handle URLs, one per line, «#» starts a comment')
    ap.add_argument('--root', default=DATA_ROOT)
    ap.add_argument('--skip-fetch', action='store_true', help='do not fetch, use what bronze already has')
    ap.add_argument('--report-only', action='store_true', help='run nothing, only count from disk')
    a = ap.parse_args()
    urls = read_handles(a.handles)
    root = ['--root', a.root]

    if not a.report_only:
        if not a.skip_fetch: run(os.path.join(SCRIPTS, 'bronze_injection.py'), '--from-file', a.handles, *root)
        for step in STEPS: run(os.path.join(SCRIPTS, 'bronze_to_silver', step), *root)

    report = {'handles': os.path.relpath(a.handles), 'at': datetime.datetime.now().isoformat(timespec='seconds'),
              **funnel(a.root, urls)}
    _, silver, _ = layers(a.root)
    save(os.path.join(silver, '_funnel.json'), report)
    with open(os.path.join(silver, '_funnel.md'), 'w', encoding='utf-8') as f: f.write(md(report))
    print_report(report)
    print(f"report: {os.path.join(silver, '_funnel.md')}")


if __name__ == '__main__':
    main()
