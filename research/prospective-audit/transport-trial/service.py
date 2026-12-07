"""Closed loopback HTTP range endpoint and shared exact-range client."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
import sys
import threading
import time


def pause(seconds):
    """Python 3.10 on Windows normally rounds short sleeps to system clock ticks."""
    if seconds <= 0:
        return
    if sys.platform != "win32":
        time.sleep(seconds)
        return
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.windll.kernel32
    make = kernel.CreateWaitableTimerExW
    make.restype = wintypes.HANDLE
    handle = make(None, None, 2, 0x001F0003)
    if not handle:
        raise OSError("High-resolution waitable timer unavailable")
    handle = wintypes.HANDLE(handle)
    try:
        relative = ctypes.c_longlong(-max(1, round(seconds * 1e7)))
        if not kernel.SetWaitableTimer(handle, ctypes.byref(relative), 0, None, None, False):
            raise OSError("SetWaitableTimer failed")
        if kernel.WaitForSingleObject(handle, 0xFFFFFFFF) != 0:
            raise OSError("WaitForSingleObject failed")
    finally:
        kernel.CloseHandle(handle)


class Link:
    def __init__(self, rate, rtt_ms):
        self.rate = rate
        self.rtt = rtt_ms / 1000
        self.lock = threading.Lock()
        self.next_send = 0
        self.active = 0

    @contextmanager
    def stream(self):
        with self.lock:
            if self.active == 0:
                self.next_send = time.perf_counter()
            self.active += 1
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1

    def pace(self, count):
        with self.lock:
            self.next_send += count / self.rate
            deadline = self.next_send
        pause(deadline - time.perf_counter())


@contextmanager
def server(objects, rate, rtt_ms):
    link = Link(rate, rtt_ms)
    records = []
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            begin = time.perf_counter()
            data = objects.get(self.path[1:])
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            if data is None or match is None:
                self.send_error(404)
                return
            lo, last = map(int, match.groups())
            hi = last + 1
            if not 0 <= lo < hi <= len(data):
                self.send_error(416)
                return
            pause(link.rtt)
            self.send_response(206)
            self.send_header("Content-Length", str(hi - lo))
            self.send_header("Content-Range", f"bytes {lo}-{last}/{len(data)}")
            self.send_header("Connection", "close")
            self.end_headers()
            wire = memoryview(data)
            with link.stream():
                for pos in range(lo, hi, 131072):
                    chunk = wire[pos:min(hi, pos + 131072)]
                    link.pace(len(chunk))
                    self.wfile.write(chunk)
            with link.lock:
                records.append(dict(key=self.path[1:], lo=lo, hi=hi, start=begin, end=time.perf_counter()))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        yield srv.server_port, records
    finally:
        srv.shutdown()
        srv.server_close()
        t.join()


def fetch(port, key, lo, hi, total):
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("GET", "/" + key, headers={"Range": f"bytes={lo}-{hi-1}"})
        res = conn.getresponse()
        if (res.status != 206 or res.getheader("Content-Range") != f"bytes {lo}-{hi-1}/{total}"
                or res.getheader("Content-Length") != str(hi-lo)):
            raise ValueError("Range response metadata mismatch")
        raw = res.read()
        if len(raw) != hi - lo:
            raise EOFError("Truncated range response")
        return raw
    finally:
        conn.close()


class RangeCache:
    def __init__(self, executor, port, sizes):
        self.executor, self.port, self.sizes = executor, port, sizes
        self.lock = threading.Lock()
        self.entries = {}
        self.reused = 0
        self.inflight = 0

    def get(self, key, lo, hi):
        if not 0 <= lo < hi <= self.sizes[key]:
            raise IndexError("Requested range exceeds the object")
        with self.lock:
            item = (key, lo, hi)
            if item not in self.entries:
                self.entries[item] = self.executor.submit(fetch, self.port, key, lo, hi, self.sizes[key])
            else:
                self.reused += 1
                self.inflight += not self.entries[item].done()
            return self.entries[item]

    def preload(self, objects, ranges):
        for key, lo, hi in ranges:
            entry = Future()
            entry.set_result(objects[key][lo:hi])
            self.entries[(key, lo, hi)] = entry


def smoke():
    data = bytes(range(256)) * 16384
    with server({"calibration": data}, 10_000_000, 5) as (port, logs), ThreadPoolExecutor(2) as pool:
        cache = RangeCache(pool, port, {"calibration": len(data)})
        a = cache.get("calibration", 17, len(data))
        b = cache.get("calibration", 17, len(data))
        assert a is b and a.result() == data[17:]
    assert len(logs) == 1 and logs[0]["lo"] == 17
    print("Synthetic HTTP 206, exact range, in-flight coalescing and byte fidelity passed.")


if __name__ == "__main__":
    smoke()
