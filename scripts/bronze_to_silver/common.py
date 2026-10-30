"""Shared paths and I/O for the bronze -> silver steps.

Every step reads the previous step's output from silver/{doc_id}/. A step that rejects a document writes
quarantine/{doc_id}.json and removes silver/{doc_id}/, so later steps never see it.
"""
import argparse, json, os, shutil

DATA_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))


def parse_args(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--root', default=DATA_ROOT)
    return ap.parse_args()


def layers(root):
    return tuple(os.path.join(root, d) for d in ('bronze', 'silver', 'quarantine'))


def silver_docs(silver):
    """doc_ids that survived every step so far (they have roles.json)."""
    if not os.path.isdir(silver): return []
    return sorted(d for d in os.listdir(silver) if os.path.exists(os.path.join(silver, d, 'roles.json')))


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def update_diagnostics(silver, doc_id, key, value):
    """Each step owns one key of silver/{doc_id}/diagnostics.json."""
    path = os.path.join(silver, doc_id, 'diagnostics.json')
    diag = load(path) if os.path.exists(path) else {}
    diag[key] = value
    save(path, diag)


def quarantine(root, doc_id, stage, reason, details):
    _, silver, quarantine_dir = layers(root)
    save(os.path.join(quarantine_dir, f'{doc_id}.json'), {**details, 'doc_id': doc_id, 'stage': stage, 'reason': reason})
    shutil.rmtree(os.path.join(silver, doc_id), ignore_errors=True)
