"""Fetch a DSpace 7 item into the bronze layer AS-IS: raw API JSON + original files.

Usage:
  python3 fetch_dspace.py https://ekhnuir.karazin.ua/handle/123456789/13880 [more handle URLs...] [--root DIR]
  python3 fetch_dspace.py --from-file handles.txt [--root DIR]

Creates {root}/bronze/{repo}-{handle_suffix}/ (root defaults to the repo's data/) with:
  item.json         raw /server/api/core/items/{uuid} response (all metadata, every field a list)
  collection.json   raw owning collection (its name holds the council, e.g. "Д 64.051.13 (...)")
  bitstreams.json   raw list of files in the ORIGINAL bundle
  <original file names>.pdf   downloaded unchanged
  receipt.json      what was fetched, from where, when, sha256 of each file
Nothing is renamed, parsed or normalized here; that happens in the silver layer.
Requires: pip install requests
"""
import argparse, datetime, hashlib, json, os, re, sys, time
from urllib.parse import urlparse
import requests

UA = 'thesis-summarization-benchmark/0.1 (research; contact: CHANGE_ME@example.com)'
PAUSE = 1.5  # seconds between requests; be gentle with university servers
DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')  # repo's data/, regardless of cwd


def get(session, url, **kw):
    time.sleep(PAUSE)
    r = session.get(url, timeout=60, **kw)
    r.raise_for_status()
    return r


def fetch(handle_url, root, session):
    u = urlparse(handle_url)
    m = re.search(r'/handle/(\d+/\d+)', u.path)
    if not m: raise ValueError(f'not a handle URL: {handle_url}')
    handle = m.group(1)
    base = f'{u.scheme}://{u.netloc}/server/api'
    doc_id = f"{u.netloc.split('.')[0]}-{handle.split('/')[1]}"   # e.g. ekhnuir-13880
    folder = os.path.join(root, 'bronze', doc_id)
    if os.path.exists(os.path.join(folder, 'receipt.json')):
        print(f'{doc_id}: already fetched, skipping'); return
    os.makedirs(folder, exist_ok=True)

    item = get(session, f'{base}/pid/find', params={'id': handle}).json()   # redirects to the item
    save(folder, 'item.json', item)
    links = item.get('_links', {})
    coll = get(session, links['owningCollection']['href']).json() if 'owningCollection' in links else {}
    save(folder, 'collection.json', coll)

    bundles = get(session, links['bundles']['href']).json()['_embedded']['bundles']
    original = [b for b in bundles if b.get('name') == 'ORIGINAL']
    bitstreams = []
    for b in original:
        href = b['_links']['bitstreams']['href']
        while href:  # paginated
            page = get(session, href, params={'size': 100}).json()
            bitstreams += page.get('_embedded', {}).get('bitstreams', [])
            href = page.get('_links', {}).get('next', {}).get('href')
    save(folder, 'bitstreams.json', bitstreams)

    files = []
    for bs in bitstreams:
        name = safe_name(bs['name'])
        r = get(session, bs['_links']['content']['href'], stream=True)
        h, path = hashlib.sha256(), os.path.join(folder, name)
        with open(path, 'wb') as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk); h.update(chunk)
        md5_expected = (bs.get('checkSum') or {}).get('value')
        md5_actual = hashlib.md5(open(path, 'rb').read()).hexdigest()
        files.append({'name': name, 'bytes': os.path.getsize(path), 'sha256': h.hexdigest(),
                      'md5_ok': md5_expected == md5_actual if md5_expected else None})

    save(folder, 'receipt.json', {
        'handle_url': handle_url, 'handle': handle, 'item_uuid': item.get('uuid'),
        'api_base': base, 'fetched_at': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'files': files})
    print(f'{doc_id}: {len(files)} files, collection="{coll.get("name", "")}"')


def safe_name(name):
    return re.sub(r'[\\/:*?"<>|]', '_', name).strip() or 'file.bin'


def save(folder, name, obj):
    with open(os.path.join(folder, name), 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('urls', nargs='*'); ap.add_argument('--from-file'); ap.add_argument('--root', default=os.path.normpath(DATA_ROOT))
    a = ap.parse_args()
    urls = list(a.urls)
    if a.from_file:
        urls += [l.strip() for l in open(a.from_file, encoding='utf-8') if l.strip() and not l.startswith('#')]
    if not urls: ap.error('give handle URLs or --from-file')
    s = requests.Session(); s.headers['User-Agent'] = UA
    failed = []
    for url in urls:
        try:
            fetch(url, a.root, s)
        except Exception as e:  # keep going; report at the end
            failed.append((url, repr(e))); print(f'FAILED {url}: {e}', file=sys.stderr)
    if failed:
        print(f'\n{len(failed)} failed:', *[f'  {u}  {e}' for u, e in failed], sep='\n')


if __name__ == '__main__':
    main()