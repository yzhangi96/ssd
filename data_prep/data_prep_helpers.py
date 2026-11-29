"""Shared download helpers for the empirical datasets."""
import ssl
import urllib.request
from pathlib import Path


def ssl_context():
    return ssl._create_unverified_context()


def download_file(url, path, force=False, *, timeout=120, headers=None):
    """Download a file, reusing the cached copy unless force is requested."""
    path = Path(path)
    if path.exists() and not force:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout, context=ssl_context()) as response:
        path.write_bytes(response.read())
    return path
