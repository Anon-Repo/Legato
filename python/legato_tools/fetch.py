"""legato-fetch: download a model's artifacts (its pack: the cells
legato-bench runs, legato-check's cells and reference data) into the local
artifact store, where legato-bench and legato-check look for them.

    legato-fetch --list
    legato-fetch --model Qwen/Qwen3-8B [--model ...]
    legato-fetch --all

The packs and their index (index.json: a file, its size and sha256 a
model) are the release's downloads (--url; default $LEGATO_ARTIFACTS_URL,
else the release's; a file:// directory works too). The store: --dest
(default $LEGATO_ARTIFACTS, else ~/.cache/legato/artifacts). A pack is
checked against the index before it is unpacked; a model already there
from the same pack is skipped. Nothing else is written.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request

VERSION = "0.1"
DEFAULT_URL = "https://github.com/Anon-Repo/Legato/releases/download/h100-v1"
MARK = ".legato-pack"          # in a model's directory: the sha256 of its pack


def default_store():
    """legato_rt.store's default root (tests/unit/test_release.py checks)."""
    return (os.environ.get("LEGATO_ARTIFACTS")
            or os.path.join(os.path.expanduser("~"), ".cache", "legato", "artifacts"))


def _open(url):
    req = urllib.request.Request(url, headers={"User-Agent": f"legato-fetch/{VERSION}"})
    try:
        return urllib.request.urlopen(req, timeout=60)
    except (urllib.error.URLError, OSError) as e:
        raise SystemExit(f"legato-fetch: cannot read {url}: {e} (--url or LEGATO_ARTIFACTS_URL "
                         "names where the packs are)")


def read_index(url):
    with _open(url.rstrip("/") + "/index.json") as r:
        index = json.load(r)
    if index.get("format") != 1:
        raise SystemExit(f"legato-fetch: {url}/index.json: format {index.get('format')}, "
                         "this legato-fetch reads format 1")
    return index


def entry(index, model):
    """The index entry of a hub id (Qwen/Qwen3-8B) or its last part."""
    want = model.split("/")[-1].lower()
    for e in index["models"]:
        if e["name"].lower() == want:
            return e
    raise SystemExit(f"legato-fetch: no pack for {model}; the release has "
                     + ", ".join(e["model"] for e in index["models"]))


def fetched(dest, e):
    """'yes' (this pack), 'other' (another pack of the model) or ''."""
    try:
        with open(os.path.join(dest, e["name"], MARK)) as f:
            return "yes" if f.read().strip() == e["sha256"] else "other"
    except OSError:
        return ""


def download(url, path, e):
    """The pack at url into path, checked against its index entry."""
    h, got, start, shown = hashlib.sha256(), 0, time.time(), 0.0
    total = e["bytes"]
    with _open(url) as r, open(path, "wb") as f:
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
            h.update(block)
            got += len(block)
            now = time.time()
            if now - shown >= 5 or got == total:
                shown = now
                rate = got / max(now - start, 1e-3) / 1e6
                print(f"legato-fetch: {e['name']}: {got / 1e6:.0f} of {total / 1e6:.0f} MB "
                      f"({100 * got / max(total, 1):.0f} %, {rate:.1f} MB/s)",
                      file=sys.stderr, flush=True)
    if got != total or h.hexdigest() != e["sha256"]:
        raise SystemExit(f"legato-fetch: {e['file']}: {got} bytes, sha256 {h.hexdigest()}; "
                         f"the index says {total} bytes, sha256 {e['sha256']} (download it again)")


def unpack(path, dest, e):
    """The pack into dest/<name> (in place of an older one): its members
    all under <name>/, no absolute or outside links (tarfile's data filter)."""
    name = e["name"]
    tmp = os.path.join(dest, f".{name}.new")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with tarfile.open(path, "r:gz") as tar:
        for m in tar.getmembers():
            if m.name != name and not m.name.startswith(name + "/"):
                raise SystemExit(f"legato-fetch: {e['file']}: {m.name} is not under {name}/")
        tar.extractall(tmp, filter="data")
    with open(os.path.join(tmp, name, MARK), "w") as f:
        f.write(e["sha256"] + "\n")
    final, old = os.path.join(dest, name), os.path.join(dest, f".{name}.old")
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(final):
        os.rename(final, old)
    os.rename(os.path.join(tmp, name), final)
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)


def fetch(url, dest, e, force=False):
    if not force and fetched(dest, e) == "yes":
        print(f"legato-fetch: {e['name']}: already in {dest}", flush=True)
        return
    os.makedirs(dest, exist_ok=True)
    part = os.path.join(dest, f".{e['file']}.part")
    start = time.time()
    try:
        download(url.rstrip("/") + "/" + e["file"], part, e)
        unpack(part, dest, e)
    finally:
        if os.path.exists(part):
            os.remove(part)
    print(f"legato-fetch: {e['name']}: {e['bytes'] / 1e6:.0f} MB in {time.time() - start:.0f} s, "
          f"in {os.path.join(dest, e['name'])}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="legato-fetch", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[],
                    help="a model's Hugging Face id (or its last part); repeatable")
    ap.add_argument("--all", action="store_true", help="every model of the release")
    ap.add_argument("--list", action="store_true", help="list the release's packs and stop")
    ap.add_argument("--url", default=None, help="where the packs are ($LEGATO_ARTIFACTS_URL)")
    ap.add_argument("--dest", default=None, help="the artifact store ($LEGATO_ARTIFACTS)")
    ap.add_argument("--force", action="store_true", help="download again what is there")
    args = ap.parse_args(argv)
    url = args.url or os.environ.get("LEGATO_ARTIFACTS_URL") or DEFAULT_URL
    dest = args.dest or default_store()
    index = read_index(url)
    if args.list or not (args.model or args.all):
        print(f"legato-fetch: release {index.get('release', '?')} at {url}; store {dest}")
        for e in index["models"]:
            state = {"yes": "fetched", "other": "fetched (another pack)", "": ""}[fetched(dest, e)]
            print(f"  {e['model']:40s} {e['bytes'] / 1e6:8.0f} MB  {state}")
        if not (args.list or args.model or args.all):
            print("legato-fetch: --model <id> or --all to download")
        return
    for e in index["models"] if args.all else [entry(index, m) for m in args.model]:
        fetch(url, dest, e, args.force)


if __name__ == "__main__":
    main()