#!/usr/bin/env python3
"""Download the openpi files a training job needs into an OPENPI_DATA_HOME-style cache.

Execute nodes can't download, so this runs once on the access point (fetch_assets.sh)
and the result is tarred into /staging.  Standard library only (the access point has
no openpi environment); it uses Google Cloud Storage's public HTTPS endpoints, the
same objects openpi's download.maybe_download() would fetch, at the same cache paths
(<cache>/<bucket>/<object path>):

    gs://openpi-assets/checkpoints/pi05_base/params   pi0.5 base weights (~12.4 GB)
    gs://big_vision/paligemma_tokenizer.model         prompt tokenizer

Usage: python3 fetch_openpi_assets.py <cache_dir> [gs://bucket/prefix ...]
Already-complete files (same size) are skipped, so it can be re-run after an interruption.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT = [
    "gs://openpi-assets/checkpoints/pi05_base/params",
    "gs://big_vision/paligemma_tokenizer.model",
]


def retry(fn, what: str, attempts: int = 5):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except urllib.error.HTTPError:
            raise  # a real answer (404, 401, ...), not a network hiccup
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == attempts:
                raise
            print(f"  {what}: {exc}; retrying ({attempt}/{attempts})", flush=True)
            time.sleep(5 * attempt)


def object_url(bucket: str, name: str) -> str:
    return f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(name, safe='/')}"


def single_object(bucket: str, name: str) -> int | None:
    """Size of the object `name`, or None if it isn't a single object (e.g. a folder).
    A HEAD on the object works even where listing the bucket is refused (big_vision)."""
    def head():
        req = urllib.request.Request(object_url(bucket, name), method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return int(resp.headers["Content-Length"])
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
    return retry(head, f"HEAD {name}")


def list_objects(bucket: str, prefix: str) -> list[tuple[str, int]]:
    """(name, size) of every object whose name is `prefix` or starts with `prefix/`."""
    found, token = [], None
    while True:
        query = {"prefix": prefix, "fields": "items(name,size),nextPageToken"}
        if token:
            query["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{urllib.parse.urlencode(query)}"

        def fetch():
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.load(resp)
        page = retry(fetch, f"list {prefix}")
        for item in page.get("items", []):
            name = item["name"]
            if name.endswith("/"):
                continue  # folder placeholder
            if name == prefix or name.startswith(prefix.rstrip("/") + "/"):
                found.append((name, int(item["size"])))
        token = page.get("nextPageToken")
        if not token:
            return found


def download(bucket: str, name: str, size: int, dest: pathlib.Path) -> None:
    if dest.exists() and dest.stat().st_size == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".partial")
    url = object_url(bucket, name)

    def get():
        with urllib.request.urlopen(url, timeout=120) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out, length=16 << 20)
    retry(get, name)
    if part.stat().st_size != size:
        raise SystemExit(f"{url}: got {part.stat().st_size} bytes, expected {size}")
    part.replace(dest)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cache = pathlib.Path(sys.argv[1]).resolve()
    for url in sys.argv[2:] or DEFAULT:
        parsed = urllib.parse.urlparse(url)
        bucket, prefix = parsed.netloc, parsed.path.strip("/")
        size = single_object(bucket, prefix)
        objects = [(prefix, size)] if size is not None else list_objects(bucket, prefix)
        if not objects:
            raise SystemExit(f"nothing found at {url}")
        total = sum(size for _, size in objects)
        print(f"{url}: {len(objects)} files, {total / 1e9:.2f} GB")
        done = 0
        for name, size in objects:
            download(bucket, name, size, cache / bucket / name)
            done += size
            print(f"  {done / 1e9:6.2f} / {total / 1e9:.2f} GB  {name}", flush=True)
    print(f"Done: {cache}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
