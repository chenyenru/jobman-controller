"""Read Hugging Face parquet files over HTTP range requests (only the columns/row groups asked for)."""
import json, functools, urllib.request
import threading
from concurrent.futures import ThreadPoolExecutor
import fsspec, pyarrow.parquet as pq

THREADS = 6
_tl = threading.local()

FS = fsspec.filesystem("https", block_size=8 * 2**20)

import random, time, requests


def _retry(fn, *a, tries=12):
    for k in range(tries):
        try:
            return fn(*a)
        except Exception as e:
            if k == tries - 1 or isinstance(e, (KeyError, TypeError, ValueError, AttributeError, IndexError)) and "429" not in str(e):
                raise
            print(f"hfpq retry {k + 1}/{tries}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(min(120, 5 * 2 ** k) * (0.5 + random.random()))


def _resolve(url):
    """Follow the /api/.../parquet redirect once so range reads hit the resolve URL directly."""
    r = requests.head(url, allow_redirects=False, timeout=60)
    loc = r.headers.get("location")
    if r.status_code == 429:
        raise RuntimeError("429 Too Many Requests (resolve)")
    return requests.compat.urljoin(url, loc) if loc else url


@functools.lru_cache(None)
def files(ds, config="default", split="train"):
    def listing():
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{ds}/parquet/{config}/{split}", timeout=60) as r:
            return json.load(r)
    return [_retry(_resolve, u) for u in _retry(listing)]

@functools.lru_cache(None)
def pf(url):
    return _retry(lambda: pq.ParquetFile(FS.open(url, "rb")))

def schema(ds, config="default", split="train"):
    f = pf(files(ds, config, split)[0])
    return f.schema_arrow, sum(pf(u).metadata.num_rows for u in files(ds, config, split))

def _local_pf(url):
    """One ParquetFile per thread and URL (pyarrow file handles are not shared across threads)."""
    d = getattr(_tl, "pfs", None)
    if d is None:
        d = _tl.pfs = {}
    if url not in d:
        d[url] = pq.ParquetFile(FS.open(url, "rb"), buffer_size=4 * 2**20, pre_buffer=False)  # stream pages, do not buffer whole column chunks
    return d[url]


def _read_tab(url, rg, cols):
    def go():
        try:
            return _local_pf(url).read_row_group(rg, columns=cols)
        except Exception:
            getattr(_tl, "pfs", {}).pop(url, None)  # reopen the handle after a failed read
            raise
    return _retry(go)


def _read(url, rg, cols):
    return _read_tab(url, rg, cols).to_pylist()


CACHE = None  # set to a directory to cache column scans as pickles


def column(ds, cols, config="default", split="train", url_list=None, reduce=None):
    """Yield (file_idx, row_group, row_in_group, {col: value}) for the given columns over all rows (row groups read in parallel)."""
    if CACHE and url_list is None:
        import gzip, hashlib, pickle, os
        key = hashlib.md5(json.dumps([ds, cols, config, split, getattr(reduce, "__name__", None)]).encode()).hexdigest()
        f = os.path.join(CACHE, key + ".pkl.gz")
        if os.path.exists(f):
            with gzip.open(f, "rb") as fh:
                yield from pickle.load(fh)
            return
        rows = list(_column(ds, cols, config, split, None, reduce))
        with gzip.open(f + ".tmp", "wb") as fh:
            pickle.dump(rows, fh)
        os.replace(f + ".tmp", f)
        yield from rows
        return
    yield from _column(ds, cols, config, split, url_list, reduce)


def _column(ds, cols, config, split, url_list, reduce=None):
    urls = url_list or files(ds, config, split)
    tasks = [(fi, u, rg) for fi, u in enumerate(urls) for rg in range(pf(u).num_row_groups)]
    with ThreadPoolExecutor(THREADS) as ex:
        for (fi, u, rg), t in zip(tasks, ex.map(lambda x: _read(x[1], x[2], cols), tasks)):
            for i, row in enumerate(t):
                yield fi, rg, i, (reduce(row) if reduce else row)

def rows(ds, locs, cols=None, config="default", split="train", threads=None, max_cell_bytes=None):
    """locs: list of (file_idx, row_group, row_in_group). Returns dict loc -> row (None when a string cell exceeds
    max_cell_bytes). Row groups are streamed in small batches so only the wanted rows are decoded into Python."""
    import pyarrow as pa, pyarrow.compute as pc
    by = {}
    for l in locs:
        by.setdefault((l[0], l[1]), set()).add(l[2])
    urls = files(ds, config, split)

    def one(key):
        fi, rg = key
        want, got = by[key], {}

        def go():
            f = _local_pf(urls[fi])
            off = 0
            for b in f.iter_batches(batch_size=16, row_groups=[rg], columns=cols, use_threads=False):
                for j in range(b.num_rows):
                    if off + j in want:
                        row = b.slice(j, 1)
                        if max_cell_bytes:
                            names = [n for n in row.schema.names if pa.types.is_string(row.schema.field(n).type) or pa.types.is_large_string(row.schema.field(n).type)]
                            if any((pc.binary_length(row.column(n))[0].as_py() or 0) > max_cell_bytes for n in names):
                                got[off + j] = None
                                continue
                        got[off + j] = row.to_pylist()[0]
                off += b.num_rows
                if len(got) == len(want):
                    break
            return got
        try:
            return key, _retry(go)
        except Exception:
            getattr(_tl, "pfs", {}).pop(urls[fi], None)
            raise

    out = {}
    with ThreadPoolExecutor(threads or THREADS) as ex:
        for (fi, rg), got in ex.map(one, list(by)):
            for i, r in got.items():
                out[(fi, rg, i)] = r
    return out
