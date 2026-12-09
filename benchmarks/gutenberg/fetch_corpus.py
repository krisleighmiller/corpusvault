#!/usr/bin/env python3
"""Stage the reproducible 260-book Project Gutenberg benchmark corpus.

Supports instant staging from a local Project Gutenberg mirror directory
(`--local-mirror ~/storage/Religion/library` or `CORPUSVAULT_PG_MIRROR`) as well as
polite HTTPS downloads from Project Gutenberg mirrors for external users.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "manifest.json"
DEFAULT_OUT_DIR = Path("data/gutenberg_benchmark")
DEFAULT_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB per plain-text work
USER_AGENT = "corpusvault-benchmark-fetcher/0.1 (+https://github.com/krisleighmiller/corpusvault)"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(256 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _validate_ebook_id(raw_id: Any) -> str:
    eid = str(raw_id).strip() if raw_id is not None else ""
    if not eid or not eid.isdigit():
        raise ValueError(f"Invalid non-numeric ebook_id in manifest: {raw_id!r}")
    return eid


def _resolve_safe_dest(out_root: Path, raw_rel_path: Any) -> Path:
    rel_str = str(raw_rel_path).strip() if raw_rel_path is not None else ""
    rel_path = Path(rel_str)
    if not rel_str or rel_path.is_absolute():
        raise ValueError(f"Invalid manifest rel_path: {raw_rel_path!r}")
    candidate = out_root / rel_path
    resolved = candidate.resolve(strict=False)
    if resolved == out_root or not resolved.is_relative_to(out_root):
        raise ValueError(
            f"Refusing manifest rel_path escaping output directory: {raw_rel_path!r}"
        )
    if candidate.is_symlink():
        raise ValueError(f"Refusing symlink destination for rel_path: {raw_rel_path!r}")
    return resolved


def _resolve_mirror_file(mirror_root: Path, ebook_id: str) -> Path | None:
    eid = _validate_ebook_id(ebook_id)
    candidates = (
        mirror_root / eid / f"pg{eid}.txt",
        mirror_root / f"pg{eid}.txt",
        mirror_root / eid / f"{eid}-0.txt",
    )
    for cand in candidates:
        if cand.is_file() and not cand.is_symlink():
            return cand
    return None


def _download_pg_bytes(
    ebook_id: str,
    timeout: float = 30.0,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
) -> bytes:
    eid = _validate_ebook_id(ebook_id)
    urls = (
        f"https://www.gutenberg.org/cache/epub/{eid}/pg{eid}.txt",
        f"https://www.gutenberg.org/files/{eid}/{eid}-0.txt",
        f"https://www.gutenberg.org/files/{eid}/{eid}.txt",
    )
    last_err: Exception | None = None
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read(max_bytes + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            continue
        if len(data) > max_bytes:
            raise ValueError(
                f"Downloaded eBook #{eid} exceeds maximum download size ({max_bytes} bytes)"
            )
        return data
    raise RuntimeError(f"Failed to download eBook #{eid}: {last_err}")


def stage_corpus(
    *,
    manifest_path: Path,
    out_dir: Path,
    local_mirror: Path | None,
    workers: int = 16,
    delay_seconds: float = 0.25,
    strict_hashes: bool = True,
    max_download_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
) -> dict[str, int]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    works: list[dict[str, Any]] = manifest["works"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_root = out_dir.resolve()

    skipped_verified = 0
    staged_new = 0
    hash_mismatches = 0

    pending: list[tuple[str, Path, dict[str, Any]]] = []
    for work in works:
        eid = _validate_ebook_id(work.get("ebook_id"))
        dest = _resolve_safe_dest(out_root, work.get("rel_path"))
        if dest.is_file():
            actual = _sha256_file(dest)
            if actual == work["sha256"] or not strict_hashes:
                skipped_verified += 1
                continue
        pending.append((eid, dest, work))

    if not pending:
        return {
            "total_works": len(works),
            "staged_new": 0,
            "skipped_verified": skipped_verified,
            "hash_mismatches": 0,
        }

    if local_mirror is not None:
        mirror_root = local_mirror.expanduser().resolve()
        if not mirror_root.is_dir():
            raise FileNotFoundError(f"Local mirror directory not found: {mirror_root}")

        def _copy_one(item: tuple[str, Path, dict[str, Any]]) -> bool:
            eid, dest, work = item
            src = _resolve_mirror_file(mirror_root, eid)
            if src is None:
                raise FileNotFoundError(f"eBook #{eid} missing from mirror {mirror_root}")
            data = src.read_bytes()
            if len(data) > max_download_bytes:
                raise ValueError(
                    f"Mirror eBook #{eid} exceeds maximum size ({max_download_bytes} bytes)"
                )
            actual = _sha256_bytes(data)
            matched = actual == work["sha256"]
            if strict_hashes and not matched:
                raise ValueError(
                    f"SHA-256 mismatch for pg{eid}: expected {work['sha256']}, got {actual}"
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return matched

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for matched in pool.map(_copy_one, pending):
                staged_new += 1
                if not matched:
                    hash_mismatches += 1
    else:
        for idx, (eid, dest, work) in enumerate(pending, start=1):
            data = _download_pg_bytes(eid, max_bytes=max_download_bytes)
            actual = _sha256_bytes(data)
            if actual != work["sha256"]:
                hash_mismatches += 1
                if strict_hashes:
                    raise ValueError(
                        f"SHA-256 mismatch for downloaded pg{eid}: expected {work['sha256']}, "
                        f"got {actual} (pass --allow-updated-upstream if PG regenerated headers)."
                    )
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            staged_new += 1
            print(f"[{idx}/{len(pending)}] downloaded pg{eid}: {work['title']}", file=sys.stderr)
            if idx < len(pending) and delay_seconds > 0:
                time.sleep(delay_seconds)

    return {
        "total_works": len(works),
        "staged_new": staged_new,
        "skipped_verified": skipped_verified,
        "hash_mismatches": hash_mismatches,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage the 260-book Project Gutenberg benchmark corpus for corpusvault."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to benchmark manifest JSON (default: {DEFAULT_MANIFEST}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Target directory for staged .txt files (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--local-mirror",
        type=Path,
        default=os.environ.get("CORPUSVAULT_PG_MIRROR"),
        help="Optional local Project Gutenberg mirror root (e.g. ~/storage/Religion/library).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Parallel worker threads when staging from --local-mirror (default: 16).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.25,
        help="Polite delay in seconds between HTTPS downloads (default: 0.25).",
    )
    parser.add_argument(
        "--allow-updated-upstream",
        action="store_true",
        help="Allow upstream PG files whose header regeneration changed SHA-256.",
    )
    args = parser.parse_args(argv)

    summary = stage_corpus(
        manifest_path=args.manifest,
        out_dir=args.out,
        local_mirror=args.local_mirror,
        workers=args.workers,
        delay_seconds=args.delay,
        strict_hashes=not args.allow_updated_upstream,
    )
    print(json.dumps({"out": str(args.out.resolve()), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
