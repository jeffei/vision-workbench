"""Pinned official weights for the optional Detect Anything models."""

import hashlib
import subprocess

from fastapi import HTTPException

ULTRALYTICS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
WEDETECT = "https://huggingface.co/fushh7/WeDetect/resolve/3b9d0670cbf300d0b48f900ae87a6c4785d88939/"
REF_URL = "https://huggingface.co/fushh7/WeDetect-Ref-2B/resolve/d79695fa03293cd815a6c52343d41a6fb29e65e1/"
REF_FILES = {
    "chat_template.jinja": (
        5292,
        "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4",
    ),
    "preprocessor_config.json": (
        782,
        "93585062a80db5e8ca038efc7726a3e6411d9db948472d81d63c6303993be8c5",
    ),
    "video_preprocessor_config.json": (
        817,
        "59c5c9eb52182eb14c06ffb10ca9effd29adce5f238a95de23ca14a38dbd2cb1",
    ),
    "tokenizer.json": (
        11423007,
        "bfed20540ff990646040d2840b39b88f477a6549c4816e9770bada762d615582",
    ),
    "tokenizer_config.json": (
        5725,
        "f0fdb5024e508434b59c0d131552fd4445a08e02e0a818a9d599c78a2c2f05b7",
    ),
    "config.json": (
        1630,
        "5675f8b4892bf4a2e6efd1955a42690f79fa98d9456165ca78c7edfce9a4e315",
    ),
    "model-00001-of-00002.safetensors": (
        4760594160,
        "2e8623df346b0cd02ff5a1638ece6a08a262924673d07f4d9db45017f2dfb09c",
    ),
    "model-00002-of-00002.safetensors": (
        622334250,
        "a1da7549dfc76053eab4a31e58d45cd204fa2a50fcd25fabb6004b4a8ab729ea",
    ),
}
# File sizes and SHA-256 digests from GitHub Releases and Hugging Face LFS.
FILES = {
    "mobileclip2_b.ts": (
        253794476,
        "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f",
    ),
    "yoloe-26l-seg-pf.pt": (
        94606901,
        "8b0ff5ecfd5baa0ebed509efb00aacff52faae2f6770e7ffa2a223231b9653c0",
    ),
    "yoloe-26l-seg.pt": (
        79417413,
        "a612d2d505f24e14d87ec82d688b823b6cb600646664f16125ce6c84ce360da9",
    ),
    "yoloe-26m-seg-pf.pt": (
        85631900,
        "f37e6c82d9d40763b254aff0f846cb5b3153c4726a2ac0003e9890f996e5ec03",
    ),
    "yoloe-26m-seg.pt": (
        70443185,
        "585f5ec9028fd358035da8d860c27c56be285a795cba2076fba536a4391c2c83",
    ),
    "yoloe-26n-seg-pf.pt": (
        16271345,
        "ae805a9ac11c85214588b32da8248d68a516e1d071465e1e86a03cbfadb66ba7",
    ),
    "yoloe-26n-seg.pt": (
        11710443,
        "1741c1f8da3cea47e2c01829c334a50dc0b9bbd05e685b90a3ce84fae32c8c1b",
    ),
    "yoloe-26s-seg-pf.pt": (
        40003064,
        "01605da3f2e0e5325df45d5f5eef8e40b5b5c7d085399be3c33ac638258b150a",
    ),
    "yoloe-26s-seg.pt": (
        31072171,
        "48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654",
    ),
    "yoloe-26x-seg-pf.pt": (
        193087541,
        "6591e328fc0012a00beba95710d159c26b0e2dd728ee04b0c8eca1fa0ff859f2",
    ),
    "yoloe-26x-seg.pt": (
        171640453,
        "d08d390a08f98195f7c87807839fe4ff93a5491645fef1bc3bf0700efafdd639",
    ),
    "wedetect_base.pth": (
        1588423888,
        "4de7078b90127e1ea4cbb53c3455154a7976e7cf396fc465f395c2bf66c2f5f8",
    ),
    "wedetect_base_uni.pth": (
        433889662,
        "e595578aeeb5f2a36cca383c23279cf7ea72e0bfb7c546dc39420359bf2d2c82",
    ),
    "wedetect_large.pth": (
        3199339242,
        "0da6be8b7834441f1a3f7544081dd68803e2a0a548e7717306dd03e925eb713c",
    ),
    "wedetect_large_uni.pth": (
        948174108,
        "931af5a86a4b6df5ceee1eb9ee7f228b8acb1dd429ce175ab32d208620873a36",
    ),
    "wedetect_tiny.pth": (
        1277582698,
        "e1c881120c3ea51b09242f16a7da66f62423f47adabe7ffd2814ad002d2ac62c",
    ),
}

# The inference lock serializes downloads. Health checks only read the path.
_active = None


def _manifest(path):
    return REF_FILES if path.parent.name == "ref-2b" else FILES


def progress():
    """Returns a snapshot of the active partial download, if any."""
    path = _active
    if path is None:
        return None
    try:
        received = path.stat().st_size
    except FileNotFoundError:
        return None
    return {
        "file": path.stem,
        "received": received,
        "total": _manifest(path)[path.stem][0],
    }


def missing_bytes(files):
    """Returns bytes needed for missing or incomplete weights.

    A missing runtime file has no download size and produces None. A complete
    set of files produces zero.
    """
    total = 0
    for path in files:
        manifest = _manifest(path)
        if path.name in manifest:
            size = manifest[path.name][0]
            if not path.is_file() or path.stat().st_size != size:
                total += size
        elif not path.is_file():
            return (
                None  # Missing runtime dependency, not a downloadable weight.
            )
    return total


def ensure(files):
    """Fetches missing weights after checking all runtime prerequisites."""
    global _active
    if missing_bytes(files) is None:
        raise HTTPException(
            503, "请先运行 setup-detection.command 安装检测依赖"
        )
    for path in files:
        manifest = _manifest(path)
        if path.name not in manifest or not missing_bytes([path]):
            continue
        size, digest = manifest[path.name]
        source = (
            REF_URL
            if manifest is REF_FILES
            else WEDETECT if path.suffix == ".pth" else ULTRALYTICS
        )
        _active = path.with_name(path.name + ".part")
        try:
            download_verified(path, source + path.name, size, digest)
        finally:
            _active = None


def download_verified(path, url, size, digest):
    """Resumes a partial download and publishes it only after verification.

    Args:
        path: Destination of the verified file.
        url: Source URL for the checkpoint.
        size: Expected file length in bytes.
        digest: Expected hexadecimal SHA-256 digest.
    """
    part = path.with_name(path.name + ".part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            if part.exists() and part.stat().st_size >= size:
                break
            try:
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--connect-timeout",
                        "20",
                        "--retry",
                        "2",
                        "--speed-limit",
                        "1024",
                        "--speed-time",
                        "90",
                        "-C",
                        "-",
                        "-o",
                        str(part),
                        url,
                    ],
                    check=True,
                )
                break
            except subprocess.CalledProcessError as exc:
                # curl --retry cannot resume partial responses (exit 18).
                if exc.returncode != 18 or attempt == 3:
                    raise
        if part.stat().st_size != size or sha256_file(part) != digest:
            part.unlink()
            raise HTTPException(502, f"{path.name} 校验失败，请重试下载")
        part.replace(path)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise HTTPException(
            503, f"{path.name} 下载失败，请检查网络和磁盘空间后重试"
        ) from exc


def sha256_file(path):
    """Computes the hexadecimal SHA-256 digest in fixed-size chunks."""
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()
