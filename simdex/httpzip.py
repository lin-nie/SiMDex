"""Read remote zip files over HTTP range requests (only the bytes needed are downloaded)."""
from __future__ import annotations

import io

import requests


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests, with read-ahead."""

    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.block, self.pos = url, block, 0
        self.session = requests.Session()
        head = self.session.head(url, timeout=60, allow_redirects=True)
        head.raise_for_status()
        self.url = head.url                      # follow redirects once (e.g. Hugging Face -> CDN)
        self.size = int(head.headers["Content-Length"])
        self.last_modified = head.headers.get("Last-Modified")
        self.cache_start, self.cache = -1, b""
        self.n_requests = 0
        self.n_bytes = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:  # end exclusive
        r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
        r.raise_for_status()
        if r.status_code != 206:
            raise IOError(f"server ignored the range request ({r.status_code})")
        self.n_requests += 1
        self.n_bytes += len(r.content)
        return r.content

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        cs, ce = self.cache_start, self.cache_start + len(self.cache)
        if not (cs <= self.pos and self.pos + n <= ce):
            start = self.pos
            end = min(self.size, max(self.pos + n, self.pos + self.block))
            self.cache_start, self.cache = start, self._fetch(start, end)
            cs = start
        out = self.cache[self.pos - cs:self.pos - cs + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)
