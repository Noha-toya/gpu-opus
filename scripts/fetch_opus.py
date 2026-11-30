#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fetch_opus.py — Optional helper to fetch and verify the official Xiph
libopus 1.5.2 tarball if vendor/opus-1.5.2 is absent.
"""
import hashlib
import io
import os
import tarfile
import urllib.request

URL = "https://downloads.xiph.org/releases/opus/opus-1.5.2.tar.gz"
SHA256 = "65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VENDOR_ROOT = os.path.join(ROOT, "vendor")
TARGET = os.path.join(VENDOR_ROOT, "opus-1.5.2")


def main():
    if os.path.isfile(os.path.join(TARGET, "include", "opus.h")):
        print(f"vendor/opus-1.5.2 already present at {TARGET}")
        return
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=60) as resp:
        data = resp.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"SHA-256 mismatch: expected {SHA256}, got {digest}")
    os.makedirs(VENDOR_ROOT, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        tf.extractall(VENDOR_ROOT)
    print(f"Extracted verified opus-1.5.2 to {TARGET}")


if __name__ == "__main__":
    main()
