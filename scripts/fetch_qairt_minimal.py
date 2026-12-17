#!/usr/bin/env python3
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.53.0.261127/v2.53.0.261127.zip"
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("qairt")

WANT_PATTERNS = (
    "/bin/aarch64-android/qnn-platform-validator",
    "/bin/aarch64-android/qnn-net-run",
    "/lib/aarch64-android/libQnnHtp.so",
    "/lib/aarch64-android/libQnnHtpPrepare.so",
    "/lib/aarch64-android/libQnnHtpV75Stub.so",
    "/lib/aarch64-android/libQnnHtpV75CalculatorStub.so",
    "/lib/aarch64-android/libQnnHtpV73CalculatorStub.so",
    "/lib/aarch64-android/libQnnSystem.so",
    "/lib/aarch64-android/libQnnCpu.so",
    "/lib/aarch64-android/libc++_shared.so",
    "/lib/hexagon-v75/unsigned/",
    "/include/QNN/",
)


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str):

        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            self.size = int(cr.split("/")[-1])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Opening remote QAIRT zip: {URL}", flush=True)
    rf = HttpRangeFile(URL)
    print(f"Total remote size: {rf.size / (1024**3):.2f} GiB", flush=True)
    bf = io.BufferedReader(rf, buffer_size=512 * 1024)
    with zipfile.ZipFile(bf) as zf:
        matched = [
            info for info in zf.infolist()
            if not info.is_dir() and any(
                info.filename.endswith(p) or p in info.filename
                for p in WANT_PATTERNS
            )
        ]

        print(f"Matched {len(matched)} files:", flush=True)
        for info in matched:
            parts = info.filename.split("/", 2)

            rel = "/".join(parts[2:]) if len(parts) >= 3 and parts[0] == "qairt" else info.filename
            dst = OUT_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size == info.file_size:
                print(f"  [skip] {rel}", flush=True)
                continue
            print(f"  -> {rel} ({info.file_size / (1024*1024):.2f} MiB)", flush=True)
            with zf.open(info) as src, open(dst, "wb") as out:
                out.write(src.read())
            if "/bin/" in f"/{rel}":
                os.chmod(dst, 0o755)
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
