"""Pluggable text cleaners, encoding detection, and metadata extractors.

Supports generic plain-text archives, Markdown notes with YAML frontmatter,
and Project Gutenberg eBooks, while preserving an exact character-offset map
back into the decoded source file.
"""

from __future__ import annotations

import re
from array import array
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from corpusvault.chunker import trim_span


@dataclass(frozen=True)
class CleanedDocument:
    """Normalized document ready for chunking and indexing."""

    doc_id: str
    source_path: str
    title: str
    author: str
    language: str
    category: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_char_offsets: array[int] | None = field(default=None, repr=False, compare=False)

    def map_span(self, char_start: int, char_end: int) -> tuple[int, int]:
        """Map a [char_start, char_end) slice in self.text back to raw source offsets."""
        if (
            self.raw_char_offsets is None
            or char_start < 0
            or char_end <= char_start
            or char_end > len(self.raw_char_offsets)
        ):
            return char_start, char_end
        return int(self.raw_char_offsets[char_start]), int(self.raw_char_offsets[char_end - 1]) + 1

    def with_overrides(self, overrides: Mapping[str, Any] | None) -> CleanedDocument:
        """Return a copy with external metadata overrides applied without re-cleaning text."""
        if not overrides:
            return self
        extra = _extra_overrides(overrides)
        merged_meta = {**self.metadata, **extra} if extra else dict(self.metadata)
        return CleanedDocument(
            doc_id=str(overrides.get("doc_id") or self.doc_id),
            source_path=self.source_path,
            title=str(overrides.get("title") or self.title),
            author=str(overrides.get("author") or self.author),
            language=str(overrides.get("language") or self.language),
            category=str(overrides.get("category") or self.category),
            text=self.text,
            metadata=merged_meta,
            raw_char_offsets=self.raw_char_offsets,
        )


class TextCleaner(Protocol):
    """Protocol for corpus-specific text cleaners."""

    def clean(
        self,
        raw_text: str,
        *,
        source_path: Path,
        rel_path: str,
        overrides: dict[str, Any] | None = None,
    ) -> CleanedDocument: ...


_PG_START_RE = re.compile(
    r"^\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG (?:EBOOK|E-?TEXT)[^\n]*\*{3}\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_PG_END_RE = re.compile(
    r"^(?:\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG (?:EBOOK|E-?TEXT)[^\n]*\*{3}|End of (?:the )?Project Gutenberg(?:'s)? (?:EBook|E-?text)[^\n]*)$",
    re.IGNORECASE | re.MULTILINE,
)
_PG_HEADER_FIELD_RE = re.compile(
    r"^(Title|Author|Language|Release date):\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_PG_EBOOK_ID_RE = re.compile(r"\[(?:eBook|e-?Text)\s*#(\d+)\]", re.IGNORECASE)
_PG_FILENAME_ID_RE = re.compile(r"(?:^|/|_)pg(\d+)(?:\.txt)?$", re.IGNORECASE)
_PG_BANNER_RE = re.compile(
    r"^\s*(?:The\s+)?Project Gutenberg(?:'s)?\s+(?:eBook|e-?Text)\b",
    re.IGNORECASE | re.MULTILINE,
)
_LINE_SCAN_RE = re.compile(r"([^\r\n]*)(\r\n|\r|\n)?")
_YAML_CLOSE_RE = re.compile(r"^(?:---|\.\.\.)[ \t]*$", re.MULTILINE)
_YAML_KEY_RE = re.compile(r"^([A-Za-z0-9_.\-]+):(?:[ \t]*(.*))?$")
_INLINE_COMMENT_RE = re.compile(r"\s+#.*$")
_MD_LEADING_H1_RE = re.compile(r"^#\s+(\S.*?)(?:\s+#+)?$")
_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown", ".mdx"})
_FRONTMATTER_MAX_SCAN_CHARS = 8192


def decode_text_bytes(raw_bytes: bytes) -> tuple[str, str]:
    """Decode raw document bytes with BOM detection and UTF-8 -> CP1252 -> Latin-1 fallback."""
    if raw_bytes.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return raw_bytes.decode("utf-32"), "utf-32"
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw_bytes.decode("utf-16"), "utf-16"
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return raw_bytes.decode("utf-8-sig"), "utf-8-sig"
    try:
        return raw_bytes.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    try:
        return raw_bytes.decode("cp1252"), "cp1252"
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1"), "latin-1"


def normalize_newlines_with_offsets(text: str) -> tuple[str, array[int]]:
    """Normalize newlines/blank runs while tracking each output char's index in `text`."""
    n = len(text)
    idx = 0
    while idx < n and text[idx] == "\ufeff":
        idx += 1

    out_parts: list[str] = []
    offsets: array[int] = array("I")
    newline_run = 0

    for m in _LINE_SCAN_RE.finditer(text, idx):
        if m.start() == n and m.end() == n:
            break
        content = m.group(1)
        ending = m.group(2)
        trimmed = content.rstrip(" \t")
        if trimmed:
            out_parts.append(trimmed)
            offsets.extend(range(m.start(), m.start() + len(trimmed)))
            newline_run = 0
        if ending:
            newline_run += 1
            if newline_run <= 3:
                out_parts.append("\n")
                offsets.append(m.start() + len(trimmed))

    joined = "".join(out_parts)
    s, e = trim_span(joined, 0, len(joined))
    return joined[s:e], offsets[s:e]


_CORE_OVERRIDE_KEYS = frozenset({"doc_id", "title", "author", "language", "category"})


def _default_title(source_path: Path) -> str:
    return source_path.stem.replace("_", " ").strip()


def _extra_overrides(overrides: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in overrides.items() if k not in _CORE_OVERRIDE_KEYS}


def cleaner_metadata_aliases(
    cleaner_label: str, item: Mapping[str, Any]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (primary_aliases, unambiguous_fallbacks) for corpus-specific metadata fields."""
    if cleaner_label in {"auto", "gutenberg"}:
        raw_eid = item.get("ebook_id")
        if raw_eid is not None and str(raw_eid):
            eid = str(raw_eid)
            return (f"pg{eid}",), (eid,)
    return (), ()


class GenericTextCleaner:
    """Cleaner for arbitrary plain-text document archives."""

    name = "generic"

    def clean(
        self,
        raw_text: str,
        *,
        source_path: Path,
        rel_path: str,
        overrides: dict[str, Any] | None = None,
    ) -> CleanedDocument:
        cleaned, offsets = normalize_newlines_with_offsets(raw_text)
        return CleanedDocument(
            doc_id=rel_path,
            source_path=rel_path,
            title=_default_title(source_path),
            author="unknown",
            language="unknown",
            category="uncategorized",
            text=cleaned,
            raw_char_offsets=offsets,
        ).with_overrides(overrides)


class GutenbergCleaner:
    """Cleaner that extracts Project Gutenberg headers and strips license boilerplate."""

    name = "gutenberg"

    def clean(
        self,
        raw_text: str,
        *,
        source_path: Path,
        rel_path: str,
        overrides: dict[str, Any] | None = None,
    ) -> CleanedDocument:
        text, offsets = normalize_newlines_with_offsets(raw_text)

        start_match = _PG_START_RE.search(text)
        header_block = text[: start_match.start()] if start_match else text[:4000]
        body_s = start_match.end() if start_match else 0

        end_match = _PG_END_RE.search(text, body_s)
        body_e = end_match.start() if end_match else len(text)

        body_s, body_e = trim_span(text, body_s, body_e)
        body = text[body_s:body_e]
        body_offsets = offsets[body_s:body_e]

        parsed_fields: dict[str, str] = {}
        for m in _PG_HEADER_FIELD_RE.finditer(header_block):
            key = m.group(1).lower()
            if key not in parsed_fields:
                parsed_fields[key] = m.group(2).strip()

        id_match = _PG_EBOOK_ID_RE.search(header_block) or _PG_FILENAME_ID_RE.search(rel_path)
        ebook_id = id_match.group(1) if id_match else None

        extra: dict[str, Any] = {}
        if ebook_id:
            extra["ebook_id"] = ebook_id
        if "release date" in parsed_fields:
            clean_date = re.sub(
                r"\s*\[(?:eBook|e-?Text)\s*#\d+\]\s*$",
                "",
                parsed_fields["release date"],
                flags=re.IGNORECASE,
            ).strip()
            extra["release_date"] = clean_date

        return CleanedDocument(
            doc_id=f"pg{ebook_id}" if ebook_id else rel_path,
            source_path=rel_path,
            title=parsed_fields.get("title") or _default_title(source_path),
            author=parsed_fields.get("author") or "unknown",
            language=parsed_fields.get("language") or "unknown",
            category="uncategorized",
            text=body,
            metadata=extra,
            raw_char_offsets=body_offsets,
        ).with_overrides(overrides)


def _split_inline_yaml_list(inner: str) -> list[str]:
    items: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    i = 0
    while i < len(inner):
        ch = inner[i]
        if quote is not None:
            if ch == "\\" and quote == '"' and i + 1 < len(inner):
                cur.append(inner[i : i + 2])
                i += 2
                continue
            if ch == quote:
                quote = None
            cur.append(ch)
        else:
            if ch in ('"', "'"):
                quote = ch
                cur.append(ch)
            elif ch == ",":
                val = _parse_yaml_scalar("".join(cur))
                if val != "":
                    items.append(str(val))
                cur = []
            else:
                cur.append(ch)
        i += 1
    tail = _parse_yaml_scalar("".join(cur))
    if tail != "":
        items.append(str(tail))
    return items


def _parse_yaml_scalar(raw_val: str) -> str | list[str]:
    val = raw_val.strip()
    if not val or val in ("|", ">", "|-", ">-", "|+", ">+"):
        return ""
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        return val[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1].replace("''", "'")
    if len(val) >= 2 and val[0] == "[" and val[-1] == "]":
        return _split_inline_yaml_list(val[1:-1])
    return _INLINE_COMMENT_RE.sub("", val).strip()


def _extract_yaml_frontmatter(text: str) -> tuple[dict[str, Any], int] | None:
    """Extract leading YAML frontmatter and return (parsed_dict, body_start_idx), or None."""
    if not text.startswith("---\n"):
        return None

    close_match = _YAML_CLOSE_RE.search(text, 4, _FRONTMATTER_MAX_SCAN_CHARS)
    if close_match is None:
        return None

    fm_block = text[4 : close_match.start()]
    parsed: dict[str, Any] = {}
    current_key: str | None = None

    for line in fm_block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line[0] in (" ", "\t"):
            if current_key is None:
                return None
            if stripped == "-" or stripped.startswith("- "):
                item_val = _parse_yaml_scalar(stripped[1:])
                cur_val = parsed.get(current_key)
                if not isinstance(cur_val, list):
                    cur_val = [] if cur_val in ("", None) else [str(cur_val)]
                    parsed[current_key] = cur_val
                if item_val != "":
                    if isinstance(item_val, list):
                        cur_val.extend(item_val)
                    else:
                        cur_val.append(str(item_val))
            else:
                cur_val = parsed.get(current_key, "")
                if isinstance(cur_val, list):
                    if cur_val:
                        cur_val[-1] = f"{cur_val[-1]} {stripped}".strip()
                else:
                    parsed[current_key] = f"{cur_val} {stripped}".strip() if cur_val else stripped
            continue

        key_match = _YAML_KEY_RE.match(line)
        if key_match is None:
            return None
        current_key = key_match.group(1).strip()
        raw_val = key_match.group(2) or ""
        parsed[current_key] = _parse_yaml_scalar(raw_val)

    if not parsed and "\n\n" in fm_block:
        return None

    return parsed, close_match.end()


def _fm_str(fm: dict[str, Any], *keys: str) -> str:
    lower_map = {k.lower(): v for k, v in fm.items()}
    for key in keys:
        val = lower_map.get(key.lower())
        if isinstance(val, list):
            joined = ", ".join(str(x).strip() for x in val if str(x).strip())
            if joined:
                return joined
        elif val is not None:
            s = str(val).strip()
            if s:
                return s
    return ""


def _leading_h1_title(body: str) -> str:
    first_line = body.split("\n", 1)[0].strip() if body else ""
    m = _MD_LEADING_H1_RE.match(first_line)
    return m.group(1).strip() if m else ""


_FM_CORE_KEYS = frozenset(
    {"doc_id", "id", "title", "author", "authors", "language", "lang", "category"}
)


class MarkdownCleaner:
    """Cleaner for Markdown documents and plain-text notes with YAML frontmatter."""

    name = "markdown"

    def clean(
        self,
        raw_text: str,
        *,
        source_path: Path,
        rel_path: str,
        overrides: dict[str, Any] | None = None,
    ) -> CleanedDocument:
        text, offsets = normalize_newlines_with_offsets(raw_text)

        fm_res = _extract_yaml_frontmatter(text)
        if fm_res is not None:
            fm, body_s = fm_res
            body_s, body_e = trim_span(text, body_s, len(text))
            body = text[body_s:body_e]
            body_offsets = offsets[body_s:body_e]
        else:
            fm = {}
            body = text
            body_offsets = offsets

        extra = {
            k: v
            for k, v in fm.items()
            if k.lower() not in _FM_CORE_KEYS and v not in ("", [], None)
        }
        return CleanedDocument(
            doc_id=_fm_str(fm, "doc_id", "id") or rel_path,
            source_path=rel_path,
            title=_fm_str(fm, "title") or _leading_h1_title(body) or _default_title(source_path),
            author=_fm_str(fm, "author", "authors") or "unknown",
            language=_fm_str(fm, "language", "lang") or "unknown",
            category=_fm_str(fm, "category") or "uncategorized",
            text=body,
            metadata=extra,
            raw_char_offsets=body_offsets,
        ).with_overrides(overrides)


class AutoCleaner:
    """Automatically detects Project Gutenberg, Markdown/frontmatter, or generic text."""

    name = "auto"

    def __init__(self) -> None:
        self._gutenberg = GutenbergCleaner()
        self._markdown = MarkdownCleaner()
        self._generic = GenericTextCleaner()

    def clean(
        self,
        raw_text: str,
        *,
        source_path: Path,
        rel_path: str,
        overrides: dict[str, Any] | None = None,
    ) -> CleanedDocument:
        sample = raw_text[:4000]
        if (
            _PG_START_RE.search(sample)
            or _PG_EBOOK_ID_RE.search(sample)
            or _PG_BANNER_RE.search(sample)
        ):
            return self._gutenberg.clean(
                raw_text, source_path=source_path, rel_path=rel_path, overrides=overrides
            )
        if source_path.suffix.lower() in _MARKDOWN_SUFFIXES:
            return self._markdown.clean(
                raw_text, source_path=source_path, rel_path=rel_path, overrides=overrides
            )
        if raw_text.lstrip("\ufeff").startswith("---"):
            norm_sample, _ = normalize_newlines_with_offsets(
                raw_text[:_FRONTMATTER_MAX_SCAN_CHARS]
            )
            if _extract_yaml_frontmatter(norm_sample) is not None:
                return self._markdown.clean(
                    raw_text, source_path=source_path, rel_path=rel_path, overrides=overrides
                )
        return self._generic.clean(
            raw_text, source_path=source_path, rel_path=rel_path, overrides=overrides
        )


def get_cleaner(mode: str) -> TextCleaner:
    """Return a cleaner instance for 'auto', 'gutenberg', 'markdown', or 'generic'."""
    normalized = mode.strip().lower()
    if normalized == "auto":
        return AutoCleaner()
    if normalized == "gutenberg":
        return GutenbergCleaner()
    if normalized == "markdown":
        return MarkdownCleaner()
    if normalized == "generic":
        return GenericTextCleaner()
    raise ValueError(
        f"Unknown cleaner mode: {mode!r}. Expected 'auto', 'gutenberg', 'markdown', or 'generic'."
    )
