"""Fetch DSpace 7 items into the bronze layer AS-IS: raw API JSON + original files. Single items or whole collections.

Usage:
  uv run python scripts/bronze_injection.py https://ekhnuir.karazin.ua/handle/123456789/13880 [more handle URLs...]
Item URLs are repository handle URLs (.../handle/{prefix}/{suffix}) or global resolver links
(https://hdl.handle.net/{prefix}/{suffix}), which are followed to the repository they redirect to.
  uv run python scripts/bronze_injection.py --from-file handles.txt
  uv run python scripts/bronze_injection.py --collection 123456789/10744 [--collection ...] [--list-only] [--via oai]
Common options: [--root DIR] [--host https://ekhnuir.karazin.ua]

--collection takes a collection or a community: a handle (123456789/10744), its handle URL, a .../collections/{uuid}
or .../communities/{uuid} page URL, or a bare uuid (--host says which repository a bare handle or uuid is on).
  1. resolve it to a uuid (pid/find for a handle);
  2. a community is expanded into its collections, recursively through subcommunities;
  3. list the items of every collection: REST discovery search scoped to the collection, page by page; with
     --via oai, or if REST fails, OAI-PMH ListIdentifiers for the set col_{handle} with its resumptionToken.
     REST is the reference: on ekhnuir the OAI index lags (30.10.2026: 16 of the 30 items of 123456789/10744);
  4. drop duplicates (an item can sit in several collections) and save the list with the date to
     {root}/handles/{date}_{scope}.txt, then print what is new or gone since the previous list for the same scope:
     new items are fresh defenses for the test set. --list-only stops here; the file works with --from-file.
  5. fetch every item.

Each item goes to {root}/bronze/{repo}-{handle_suffix}/ (root defaults to the repo's data/):
  item.json         raw /server/api/core/items/{uuid} response (all metadata, every field a list)
  collection.json   raw owning collection (its name holds the council, e.g. "Д 64.051.13 (...)")
  bitstreams.json   raw list of files in the ORIGINAL bundle
  <original file names>.pdf   downloaded unchanged
  receipt.json      what was fetched, from where, when, sha256 of each file
An item counts as fetched only once receipt.json is written, so an interrupted run can simply be restarted: it skips
the finished items and refetches a half-done one. Nothing is renamed, parsed or normalized here; that happens in silver.

A collection of 300 items is ~1500 requests, about an hour with the pause; run it in the background, e.g.
  nohup uv run python scripts/bronze_injection.py --collection 123456789/23532 > fetch.log 2>&1 &
Requires: uv sync (installs requests and the ukrscisumm package from src/)
"""
import argparse, datetime, glob, hashlib, os, re, sys, time
import xml.etree.ElementTree as ET
from urllib.parse import urlparse
import requests
from ukrscisumm.pipeline import DATA_ROOT
from ukrscisumm.storage import save

UA = 'thesis-summarization-benchmark/0.1 (research at Ukrainian Catholic University;Non-commercial;contact: ruzhylo.pn@ucu.edu.ua)'
PAUSE = 1.5  # seconds between requests; be gentle with university servers
HOST = 'https://ekhnuir.karazin.ua'
PAGE_SIZE = 100
UUID = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')
OAI = {'o': 'http://www.openarchives.org/OAI/2.0/'}
GENERIC_HOST_LABELS = {'www', 'dspace', 'repository', 'ir', 'eprints', 'elib', 'lib', 'library'}


def get(session, url, **kw):
    time.sleep(PAUSE)
    r = session.get(url, timeout=60, **kw)
    r.raise_for_status()
    return r


# ---------------------------------------------------------------- one item

def resolve_handle(session, url):
    """A global resolver link (https://hdl.handle.net/11300/12049) -> the repository's own handle URL it redirects to
    (https://dspace.onua.edu.ua/handle/11300/12049). Repository URLs are returned as is."""
    if urlparse(url).netloc != 'hdl.handle.net': return url
    location = get(session, url, allow_redirects=False).headers.get('location', '')
    if '/handle/' not in urlparse(location).path: raise ValueError(f'{url} redirects to {location!r}, not a handle URL')
    return location


def doc_id_of(handle_url):
    """{repo}-{handle suffix}: ekhnuir.karazin.ua/handle/123456789/13880 -> ekhnuir-13880; generic host labels are
    skipped, so dspace.onua.edu.ua/handle/11300/12049 -> onua-12049."""
    u = urlparse(handle_url)
    repo = next((l for l in u.netloc.split('.') if l not in GENERIC_HOST_LABELS), u.netloc)
    return f"{repo}-{u.path.rstrip('/').rsplit('/', 1)[-1]}"


def fetch(given_url, root, session):
    handle_url = resolve_handle(session, given_url)
    u = urlparse(handle_url)
    m = re.search(r'/handle/(\d+/\d+)', u.path)
    if not m: raise ValueError(f'not a handle URL: {handle_url}')
    handle = m.group(1)
    base = f'{u.scheme}://{u.netloc}/server/api'
    doc_id = doc_id_of(handle_url)
    folder = os.path.join(root, 'bronze', doc_id)
    if os.path.exists(os.path.join(folder, 'receipt.json')):
        print(f'{doc_id}: already fetched, skipping'); return
    os.makedirs(folder, exist_ok=True)

    item = get(session, f'{base}/pid/find', params={'id': handle}).json()   # redirects to the item
    save(os.path.join(folder, 'item.json'), item)
    links = item.get('_links', {})
    coll = get(session, links['owningCollection']['href']).json() if 'owningCollection' in links else {}
    save(os.path.join(folder, 'collection.json'), coll)

    bundles = get(session, links['bundles']['href']).json()['_embedded']['bundles']
    original = [b for b in bundles if b.get('name') == 'ORIGINAL']
    bitstreams = []
    for b in original:
        href = b['_links']['bitstreams']['href']
        while href:  # paginated
            page = get(session, href, params={'size': 100}).json()
            bitstreams += page.get('_embedded', {}).get('bitstreams', [])
            href = page.get('_links', {}).get('next', {}).get('href')
    save(os.path.join(folder, 'bitstreams.json'), bitstreams)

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

    save(os.path.join(folder, 'receipt.json'), {
        'given_url': given_url, 'handle_url': handle_url, 'handle': handle, 'item_uuid': item.get('uuid'),
        'api_base': base, 'fetched_at': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'files': files})
    print(f'{doc_id}: {len(files)} files, collection="{coll.get("name", "")}"')


def safe_name(name):
    return re.sub(r'[\\/:*?"<>|]', '_', name).strip() or 'file.bin'


# ---------------------------------------------------------------- collections

def resolve(session, ref, default_host):
    """(host, DSpace object) for a collection/community given as a handle, handle URL, page URL or uuid."""
    u = urlparse(ref)
    host = f'{u.scheme}://{u.netloc}' if u.scheme else default_host
    api = f'{host}/server/api'
    m = re.search(r'/(collections|communities)/(' + UUID.pattern + ')', ref)
    if m: return host, get(session, f'{api}/core/{m.group(1)}/{m.group(2)}').json()
    if m := re.search(r'(?:^|/handle/)(\d+/\d+)$', ref.rstrip('/')):
        return host, get(session, f'{api}/pid/find', params={'id': m.group(1)}).json()
    if UUID.fullmatch(ref):
        for kind in ('collections', 'communities'):
            try: return host, get(session, f'{api}/core/{kind}/{ref}').json()
            except requests.HTTPError: pass
    raise ValueError(f'not a collection or community: {ref}')


def hal_list(session, href, key):
    """Every object of a paginated HAL list."""
    while href:
        page = get(session, href, params={'size': PAGE_SIZE} if 'size=' not in href else None).json()
        yield from page.get('_embedded', {}).get(key, [])
        href = page.get('_links', {}).get('next', {}).get('href')


def collections_of(session, dso):
    """A collection is itself; a community is all collections inside it, through subcommunities."""
    if dso['type'] == 'collection': return [dso]
    if dso['type'] != 'community': raise ValueError(f"{dso.get('handle')} is a {dso['type']}, not a collection")
    out = list(hal_list(session, dso['_links']['collections']['href'], 'collections'))
    for sub in hal_list(session, dso['_links']['subcommunities']['href'], 'subcommunities'):
        out += collections_of(session, sub)
    return out


def items_rest(session, host, coll):
    """Handles of the items in a collection: discovery search scoped to it, page by page."""
    page, total = 0, 1
    while page < total:
        r = get(session, f'{host}/server/api/discover/search/objects',
                params={'scope': coll['uuid'], 'dsoType': 'ITEM', 'size': PAGE_SIZE, 'page': page}).json()
        result = r['_embedded']['searchResult']
        yield from (o['_embedded']['indexableObject']['handle'] for o in result['_embedded']['objects'])
        page, total = page + 1, result['page']['totalPages']


def items_oai(session, host, coll):
    """The same through OAI-PMH: set col_{prefix}_{suffix}, pages chained by resumptionToken; deleted records skipped."""
    params = {'verb': 'ListIdentifiers', 'metadataPrefix': 'oai_dc', 'set': 'col_' + coll['handle'].replace('/', '_')}
    while params:
        root = ET.fromstring(get(session, f'{host}/server/oai/request', params=params).content)
        err = root.find('o:error', OAI)
        if err is not None:
            if err.get('code') == 'noRecordsMatch': return
            raise RuntimeError(f"OAI-PMH {err.get('code')}: {err.text}")
        for h in root.iterfind('.//o:header', OAI):
            if h.get('status') != 'deleted':
                yield h.findtext('o:identifier', namespaces=OAI).rsplit(':', 1)[-1]
        token = root.findtext('.//o:resumptionToken', namespaces=OAI)
        params = {'verb': 'ListIdentifiers', 'resumptionToken': token} if token else None


def list_items(session, host, coll, via):
    if via == 'rest':
        try: return list(items_rest(session, host, coll))
        except (requests.RequestException, KeyError) as e:
            print(f"  REST search failed for {coll['handle']} ({e!r}), falling back to OAI-PMH", file=sys.stderr)
    return list(items_oai(session, host, coll))


def collect(session, refs, default_host, via):
    """([resolved collections/communities], [(collection, [item URLs])]), every item listed once, under the first
    collection it was found in."""
    seen, groups, scopes = set(), [], []
    for ref in refs:
        host, dso = resolve(session, ref, default_host)
        scopes.append(dso)
        colls = collections_of(session, dso)
        print(f"{dso['type']} {dso['handle']} «{dso['name']}»: {len(colls)} collection(s)")
        for coll in colls:
            urls = [f'{host}/handle/{h}' for h in list_items(session, host, coll, via)]
            new = [u for u in urls if u not in seen]
            seen.update(new)
            groups.append((coll, new))
            print(f"  {coll['handle']} «{coll['name']}»: {len(urls)} items, {len(new)} not listed before")
    return scopes, groups


def save_list(root, refs, scopes, groups, via):
    """{root}/handles/{date}_{scope}.txt, scope = the resolved handles, so the same collection given as a handle, URL
    or uuid gets the same name. «#» lines say where the items come from; --from-file reads the file as is.
    Returns (path, previous list for the same scope or None)."""
    scope = '+'.join(d['handle'].replace('/', '_') for d in scopes)
    folder = os.path.join(root, 'handles')
    os.makedirs(folder, exist_ok=True)
    previous = sorted(glob.glob(os.path.join(folder, f'*_{scope}.txt')))
    path = os.path.join(folder, f'{datetime.date.today().isoformat()}_{scope}.txt')
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    lines = [f'# listed {now} via {via} from: ' + ' '.join(refs),
             f'# {sum(len(u) for _, u in groups)} items in {len(groups)} collection(s)']
    for coll, urls in groups:
        lines += ['', f"# collection {coll['handle']} {coll['uuid']} «{coll['name']}»: {len(urls)}", *urls]
    with open(path, 'w', encoding='utf-8') as f: f.write('\n'.join(lines) + '\n')
    previous = [p for p in previous if p != path]
    return path, previous[-1] if previous else None


def read_list(path):
    return [l.strip() for l in open(path, encoding='utf-8') if l.strip() and not l.startswith('#')]


def dedupe(urls):
    return list(dict.fromkeys(urls))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description='Fetch DSpace items or whole collections into bronze')
    ap.add_argument('urls', nargs='*', help='item handle URLs')
    ap.add_argument('--from-file', help='file with item handle URLs, one per line, «#» starts a comment')
    ap.add_argument('--collection', action='append', default=[], help='collection or community; can repeat')
    ap.add_argument('--via', choices=('rest', 'oai'), default='rest', help='how to list a collection (default rest, '
                    'falls back to oai on error)')
    ap.add_argument('--list-only', action='store_true', help='save the list of collection items, fetch nothing')
    ap.add_argument('--host', default=HOST, help='repository of bare handles/uuids given to --collection')
    ap.add_argument('--root', default=DATA_ROOT)
    a = ap.parse_args()
    s = requests.Session(); s.headers['User-Agent'] = UA

    urls = list(a.urls) + (read_list(a.from_file) if a.from_file else [])
    if a.collection:
        scopes, groups = collect(s, a.collection, a.host, a.via)
        path, previous = save_list(a.root, a.collection, scopes, groups, a.via)
        listed = [u for _, us in groups for u in us]
        print(f'\n{len(listed)} items listed -> {path}')
        if previous:
            old = set(read_list(previous))
            new, gone = [u for u in listed if u not in old], sorted(old - set(listed))
            print(f'since {os.path.basename(previous)}: {len(new)} new, {len(gone)} gone',
                  *[f'  + {u}' for u in new], *[f'  - {u}' for u in gone], sep='\n')
        if a.list_only: return
        urls += listed
    if not urls: ap.error('give handle URLs, --from-file or --collection')

    urls = dedupe(urls)
    failed = []
    for k, url in enumerate(urls, 1):
        try:
            print(f'[{k}/{len(urls)}] ', end='', flush=True)
            fetch(url, a.root, s)
        except Exception as e:  # keep going; report at the end
            failed.append((url, repr(e))); print(f'FAILED {url}: {e}', file=sys.stderr)
    if failed:
        print(f'\n{len(failed)} failed (rerun the same command to retry them):', *[f'  {u}  {e}' for u, e in failed],
              sep='\n')


if __name__ == '__main__':
    main()
