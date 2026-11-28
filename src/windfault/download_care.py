"""Fetch wind farms A and B of CARE to Compare v6 without downloading the 5.5 GB zip.

Reads the zip's central directory over HTTP range requests (remotezip) and
extracts only the members needed (~560 MB compressed). Farm C (17.8 GB) is skipped.

Usage : python -m windfault.download_care [A B]
"""
from __future__ import annotations

import sys

from remotezip import RemoteZip

from windfault.config import RAW

URL = "https://zenodo.org/api/records/15846963/files/CARE_To_Compare.zip/content"


def download(farms: tuple[str, ...] = ("A", "B")) -> None:
    dest = RAW / "care"
    with RemoteZip(URL) as z:
        for info in z.infolist():
            name = info.filename
            wanted = name.endswith("README.md") or any(f"Wind Farm {f}/" in name for f in farms)
            if wanted and not name.endswith("/") and not (dest / name).exists():
                z.extract(name, dest)


if __name__ == "__main__":
    download(tuple(sys.argv[1:]) or ("A", "B"))
    print("ok")
