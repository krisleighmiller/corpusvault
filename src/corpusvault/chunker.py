"""Deterministic text chunkers and passage-quality filters.

Provides both a naive fixed-window chunker (for ablation baselines) and a
structure-aware paragraph/section chunker with boilerplate/TOC filtering.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_TARGET_CHARS = 1400
DEFAULT_MAX_CHARS = 1800
DEFAULT_MIN_CHARS = 160
DEFAULT_MIN_WORDS = 25


@dataclass(frozen=True)
class Chunk:
    """A single indexed text passage with provenance offsets."""

    chunk_index: int
    section: str
    text: str
    char_start: int
    char_end: int
    word_count: int


class Chunker(Protocol):
    """Protocol for text chunking strategies."""

    name: str

    def config_dict(self) -> dict[str, Any]: ...

    def chunk(self, text: str) -> list[Chunk]: ...


_MD_HEADING_RE = re.compile(r"^#{1,6}\s+\S.*$")
_MD_HEADING_PARSE_RE = re.compile(r"^(#{1,6})\s+(\S.*?)(?:\s+#+)?$")
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})([^\n]*)$")
_PIPE_TABLE_DELIM_RE = re.compile(
    r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$"
)
_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*+]|\d{1,3}[.)])\s+(?:\[[ xX]\]\s+)?\S")
_TOC_PROSE_SENTENCE_END_RE = re.compile(r"[A-Za-z]{2,}[.!?;]$")
_PROSE_SENT_END_RE = re.compile(r"\b([A-Za-z]{2,})[.!?](?:\s+|$)")
_TITLE_ABBREVS = frozenset(
    {
        "MR", "MRS", "MS", "DR", "PROF", "REV", "ST", "VOL", "VOLS",
        "NO", "NOS", "FIG", "FIGS", "ED", "EDS", "TRANS", "PUB",
        "CO", "INC", "LTD", "CORP", "LLC", "PP", "CH", "PT", "SEC",
        "ART", "VS", "ETC",
    }
)
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:CHAPTER|BOOK|PART|SECTION|ACT|SCENE|CANTO|LETTER|SERMON|ESSAY|ARTICLE)\s+"
    r"(?:[IVXLCDM]+|\d+|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ELEVEN|TWELVE)"
    r"(?:\b[\s:.\-—]*.*)$",
    re.IGNORECASE,
)
_STANDALONE_HEADING_RE = re.compile(
    r"^(?:PREFACE|INTRODUCTION|PROLOGUE|EPILOGUE|APPENDIX|CONCLUSION|FOREWORD|CONTENTS|TABLE OF CONTENTS)"
    r"(?:\s+(?:[IVXLCDM]+|\d+|[A-Z]))?"
    r"(?:\s*[:\-—]\s*\S.*)?\.?$",
    re.IGNORECASE,
)
_DOTTED_LEADER_RE = re.compile(r"\.{4,}|(?:\.\s+){3,}\.")
_PAGE_NUMBER_LINE_RE = re.compile(r".*\s+(?:p\.\s*)?(?:\d+|[ivxlcdm]{1,6})\s*$", re.IGNORECASE)
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")
_NUMBERED_STUB_RE = re.compile(r"^\s*(?:\d+[\.\)]|[IVXLCDM]+[\.\)])\s+")
_GLOSSARY_ENTRY_RE = re.compile(
    r"(?i)^[A-Za-z][A-Za-z'\-]{0,40},\s*(?:n|v|adj|adv|prep|conj|interj)\.?\s+"
)
_WORD_RE = re.compile(r"\S+")
_LINE_RE = re.compile(r"[^\n]+")
_LINE_SCAN_RE = re.compile(r"([^\n]*)(\n|$)")


def is_heading(paragraph: str) -> bool:
    """Return True if a single-line paragraph looks like a chapter/section heading."""
    stripped = paragraph.strip()
    if not stripped or len(stripped) > 120 or "\n" in stripped:
        return False
    if _DOTTED_LEADER_RE.search(stripped):
        return False
    if _MD_HEADING_RE.match(stripped):
        return True
    words = stripped.split()
    if len(words) <= 12 and _NUMBERED_HEADING_RE.match(stripped):
        if not stripped.endswith(".") or len(words) <= 6:
            return True
    if len(words) <= 10 and _STANDALONE_HEADING_RE.match(stripped):
        return True
    alpha = [c for c in stripped if c.isalpha()]
    if len(alpha) >= 4 and len(words) <= 10:
        upper_ratio = sum(1 for c in alpha if c.isupper()) / len(alpha)
        if upper_ratio >= 0.85 and not stripped.endswith("."):
            return True
    return False


def _is_fence_open(line: str) -> tuple[str, int] | None:
    m = _FENCE_OPEN_RE.match(line)
    if m is None:
        return None
    fence_seq, info = m.group(1), m.group(2)
    ch = fence_seq[0]
    if ch == "`" and "`" in info:
        return None
    return ch, len(fence_seq)


def _is_fence_close(line: str, ch: str, min_len: int) -> bool:
    stripped = line.lstrip(" \t")
    if len(line) - len(stripped) > 3:
        return False
    rstripped = stripped.rstrip(" \t")
    return len(rstripped) >= min_len and all(c == ch for c in rstripped)


def _is_markdown_table_block(block_text: str) -> bool:
    lines = [ln.strip() for ln in block_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    if any(_PIPE_TABLE_DELIM_RE.match(ln) for ln in lines):
        return True
    return all(ln.startswith("|") and ln.endswith("|") and ln.count("|") >= 2 for ln in lines)


def _is_list_block(block_text: str) -> bool:
    lines = [ln for ln in block_text.splitlines() if ln.strip()]
    if not lines or not _LIST_ITEM_RE.match(lines[0]):
        return False
    if len(lines) == 1:
        return True
    return sum(1 for ln in lines if _LIST_ITEM_RE.match(ln)) >= 2 or all(
        ln[0].isspace() or _LIST_ITEM_RE.match(ln) for ln in lines[1:]
    )


def _has_code_fence(text: str) -> bool:
    return any(_is_fence_open(ln) is not None for ln in text.splitlines())


def _has_markdown_structure(text: str) -> bool:
    if _has_code_fence(text):
        return True
    if sum(1 for ln in text.splitlines() if _LIST_ITEM_RE.match(ln)) >= 2:
        return True
    return any(_is_markdown_table_block(blk) for blk in text.split("\n\n"))


def _iter_raw_blocks(text: str) -> Iterator[tuple[int, int, bool]]:
    """Yield (start, end, is_fenced) blocks, keeping fenced code blocks intact across blank lines."""
    n = len(text)
    para_start: int | None = None
    para_end = 0
    fence_char: str | None = None
    fence_len = 0
    fence_start = 0
    fence_end = 0

    for m in _LINE_SCAN_RE.finditer(text):
        if m.start() == n and m.end() == n:
            break
        line = m.group(1)
        l_start = m.start()
        l_end = l_start + len(line)

        if fence_char is not None:
            if line.strip():
                fence_end = l_end
            if _is_fence_close(line, fence_char, fence_len):
                yield fence_start, l_end, True
                fence_char = None
            continue

        opened = _is_fence_open(line)
        if opened is not None:
            if para_start is not None:
                yield para_start, para_end, False
                para_start = None
            fence_char, fence_len = opened
            fence_start = l_start
            fence_end = l_end
            continue

        if not line.strip():
            if para_start is not None:
                yield para_start, para_end, False
                para_start = None
            continue

        if para_start is None:
            para_start = l_start
        para_end = l_end

    if fence_char is not None:
        ts, te = trim_span(text, fence_start, fence_end)
        if ts < te:
            yield ts, te, True
    if para_start is not None:
        yield para_start, para_end, False


def _has_toc_line_ratios(
    lines: list[str], *, max_short_len: int, min_numbered_ratio: float
) -> bool:
    n = len(lines)
    short_lines = sum(1 for ln in lines if len(ln) < max_short_len)
    if short_lines / n <= 0.75:
        return False
    page_num_lines = sum(1 for ln in lines if _PAGE_NUMBER_LINE_RE.match(ln))
    numbered_lines = sum(
        1
        for ln in lines
        if _NUMBERED_STUB_RE.match(ln) and not _TOC_PROSE_SENTENCE_END_RE.search(ln)
    )
    return page_num_lines / n > 0.40 or numbered_lines / n > min_numbered_ratio


def _is_all_caps_prose(stripped: str, words: list[str]) -> bool:
    """Allow multi-sentence ALL-CAPS clauses (e.g. contracts) while rejecting short banners."""
    if len(words) < 20:
        return False
    sent_ends = [
        m.group(1)
        for m in _PROSE_SENT_END_RE.finditer(stripped)
        if m.group(1).upper() not in _TITLE_ABBREVS
    ]
    return len(sent_ends) >= 2


def _passes_common_prose_checks(
    stripped: str,
    words: list[str],
    *,
    min_alpha: int,
    has_fence: bool,
) -> bool:
    """Shared alphabetic floor, glossary headword, and ALL-CAPS banner checks."""
    alpha_chars = [c for c in stripped if c.isalpha()]
    if len(alpha_chars) < min_alpha:
        return False
    if _GLOSSARY_ENTRY_RE.match(stripped):
        return False
    # Reject mostly uppercase banners/plates while permitting multi-sentence ALL-CAPS clauses.
    if alpha_chars and not has_fence:
        upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
        if upper_ratio > 0.60 and not _is_all_caps_prose(stripped, words):
            return False
    return True


def is_substantive_passage(
    text: str,
    *,
    min_chars: int = DEFAULT_MIN_CHARS,
    min_words: int = DEFAULT_MIN_WORDS,
) -> bool:
    """Filter out TOCs, bare headings, glossary stubs, and non-prose noise."""
    stripped = text.strip()
    if len(stripped) < min_chars:
        return False

    words = stripped.split()
    if len(words) < min_words:
        return False

    has_fence = _has_code_fence(stripped)
    min_alpha = min(80, max(1, min_chars // 2)) if min_chars > 0 else 0
    if not _passes_common_prose_checks(
        stripped, words, min_alpha=min_alpha, has_fence=has_fence
    ):
        return False

    # Reject table-of-contents / index-like blocks with dotted leaders.
    if not has_fence and len(_DOTTED_LEADER_RE.findall(stripped)) >= 2:
        return False

    has_md_struct = has_fence or _has_markdown_structure(stripped)
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if (
        not has_md_struct
        and len(lines) >= 5
        and _has_toc_line_ratios(lines, max_short_len=48, min_numbered_ratio=0.50)
    ):
        return False

    # Require at least some sentence-like punctuation, Markdown structure, or prose length.
    return (
        has_md_struct
        or any(p in stripped for p in (".", "?", "!", ";"))
        or len(words) >= 50
    )


def is_short_document_prose(
    candidate: str,
    *,
    min_chars: int = DEFAULT_MIN_CHARS,
    min_words: int = DEFAULT_MIN_WORDS,
) -> bool:
    """Validate a short single-chunk document body below the multi-paragraph floor."""
    stripped = candidate.strip()
    if not stripped or len(stripped) < min(20, min_chars):
        return False
    words = stripped.split()
    if len(words) < min(4, min_words):
        return False

    has_fence = _has_code_fence(stripped)
    min_alpha = min(12, max(1, min_chars // 4)) if min_chars > 0 else 0
    if not _passes_common_prose_checks(
        stripped, words, min_alpha=min_alpha, has_fence=has_fence
    ):
        return False
    if is_heading(stripped) or _is_toc_block(stripped):
        return False
    if not has_fence and _DOTTED_LEADER_RE.search(stripped):
        return False
    return (
        has_fence
        or _has_markdown_structure(stripped)
        or any(p in stripped for p in (".", "?", "!", ";", ":"))
        or len(words) >= 6
    )


def is_substantive_section_passage(
    text: str,
    *,
    min_chars: int = DEFAULT_MIN_CHARS,
    min_words: int = DEFAULT_MIN_WORDS,
    is_markdown_section: bool = False,
    section: str = "",
) -> bool:
    """Validate a section passage, preserving short Markdown and numbered-section clauses."""
    if is_substantive_passage(text, min_chars=min_chars, min_words=min_words):
        return True
    if not is_short_document_prose(text, min_chars=min_chars, min_words=min_words):
        return False
    stripped = text.strip()
    if is_markdown_section or _has_code_fence(stripped) or _has_markdown_structure(stripped):
        return True
    if section and _NUMBERED_HEADING_RE.match(section):
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        has_sentence_end = any(p in stripped for p in (".", "?", "!"))
        ends_with_colon = stripped.rstrip("-— ").endswith(":")
        is_index_listing = any(_PAGE_NUMBER_LINE_RE.match(ln) for ln in lines)
        return has_sentence_end and not ends_with_colon and not is_index_listing
    return False


def _is_toc_block(block_text: str) -> bool:
    """Return True if a raw paragraph block is a table-of-contents or index listing."""
    stripped = block_text.strip()
    if not stripped or _is_markdown_table_block(stripped):
        return False
    if len(_DOTTED_LEADER_RE.findall(stripped)) >= 2:
        return True
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if (
        len(lines) == 1
        and len(lines[0]) < 120
        and _DOTTED_LEADER_RE.search(lines[0])
        and _PAGE_NUMBER_LINE_RE.match(lines[0])
    ):
        return True
    if len(lines) >= 3:
        if _has_toc_line_ratios(lines, max_short_len=60, min_numbered_ratio=0.60):
            return True
        if sum(1 for ln in lines if is_heading(ln)) / len(lines) >= 0.80:
            return True
    return False


def unwrap_paragraph(paragraph: str) -> str:
    """Join hard-wrapped lines within a single Gutenberg-style paragraph."""
    if _is_markdown_table_block(paragraph) or _is_list_block(paragraph):
        return paragraph.strip()
    lines = [ln.strip() for ln in paragraph.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Preserve line breaks if this looks like verse/lists (many very short lines)
    if len(lines) >= 4 and sum(1 for ln in lines if len(ln) < 50) / len(lines) > 0.8:
        return "\n".join(lines)
    joined = " ".join(lines)
    return re.sub(r"\s{2,}", " ", joined).strip()


def trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Advance start and retreat end past leading/trailing whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split text[start:end] into trimmed sentence (char_start, char_end) spans."""
    s, e = trim_span(text, start, end)
    if s >= e:
        return []
    sub = text[s:e]
    spans: list[tuple[int, int]] = []
    cur = 0
    for m in _SENTENCE_BREAK_RE.finditer(sub):
        ts, te = trim_span(text, s + cur, s + m.start())
        if ts < te:
            spans.append((ts, te))
        cur = m.end()
    ts, te = trim_span(text, s + cur, e)
    if ts < te:
        spans.append((ts, te))
    return spans


class NaiveFixedChunker:
    """Baseline fixed-character sliding-window chunker with no quality filtering."""

    name = "naive"

    def __init__(self, chunk_size: int = 1000, overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def config_dict(self) -> dict[str, int]:
        return {
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
        }

    def chunk(self, text: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        n = len(text)
        if n == 0:
            return chunks
        step = self.chunk_size - self.overlap
        idx = 0
        pos = 0
        while pos < n:
            end = min(pos + self.chunk_size, n)
            ts, te = trim_span(text, pos, end)
            if ts < te:
                piece = text[ts:te]
                chunks.append(
                    Chunk(
                        chunk_index=idx,
                        section="",
                        text=piece,
                        char_start=ts,
                        char_end=te,
                        word_count=len(piece.split()),
                    )
                )
                idx += 1
            if end >= n:
                break
            pos += step
        return chunks


class StructuredChunker:
    """Paragraph- and section-aware chunker with boilerplate/junk filtering."""

    name = "structured"

    def __init__(
        self,
        *,
        target_chars: int = DEFAULT_TARGET_CHARS,
        max_chars: int = DEFAULT_MAX_CHARS,
        overlap_sentences: int = 1,
        min_chars: int = DEFAULT_MIN_CHARS,
        min_words: int = DEFAULT_MIN_WORDS,
    ) -> None:
        if target_chars <= 0:
            raise ValueError("target_chars must be positive")
        if max_chars < target_chars:
            raise ValueError("max_chars must be >= target_chars")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be >= 0")
        if min_chars < 0 or min_words < 0:
            raise ValueError("min_chars and min_words must be >= 0")
        self.target_chars = target_chars
        self.max_chars = max_chars
        self.overlap_sentences = overlap_sentences
        self.min_chars = min_chars
        self.min_words = min_words

    def config_dict(self) -> dict[str, int]:
        return {
            "target_chars": self.target_chars,
            "max_chars": self.max_chars,
            "overlap_sentences": self.overlap_sentences,
            "min_chars": self.min_chars,
            "min_words": self.min_words,
        }

    def _split_oversized_sentence(
        self, text: str, s_start: int, s_end: int
    ) -> list[tuple[int, int, str]]:
        """Split a sentence exceeding max_chars cleanly on word boundaries with exact spans."""
        pieces: list[tuple[int, int, str]] = []
        sub = text[s_start:s_end]
        w_start: int | None = None
        w_end = s_start
        cur_words: list[str] = []
        cur_len = 0

        for m in _WORD_RE.finditer(sub):
            tok = m.group(0)
            tok_s = s_start + m.start()
            tok_e = s_start + m.end()
            if len(tok) > self.target_chars:
                if cur_words and w_start is not None:
                    pieces.append((w_start, w_end, " ".join(cur_words)))
                    cur_words, w_start, cur_len = [], None, 0
                for off in range(tok_s, tok_e, self.target_chars):
                    seg_e = min(off + self.target_chars, tok_e)
                    pieces.append((off, seg_e, text[off:seg_e]))
                continue

            needed = len(tok) + (1 if cur_words else 0)
            if cur_words and cur_len + needed > self.target_chars and w_start is not None:
                pieces.append((w_start, w_end, " ".join(cur_words)))
                cur_words = [tok]
                w_start = tok_s
                w_end = tok_e
                cur_len = len(tok)
            else:
                if w_start is None:
                    w_start = tok_s
                cur_words.append(tok)
                w_end = tok_e
                cur_len += needed

        if cur_words and w_start is not None:
            pieces.append((w_start, w_end, " ".join(cur_words)))
        return pieces

    def _split_line_preserved_block(
        self, text: str, ts: int, te: int
    ) -> list[tuple[int, int, str]]:
        """Keep line breaks intact for code fences, Markdown tables, and lists."""
        raw_sub = text[ts:te]
        if len(raw_sub) <= self.max_chars:
            return [(ts, te, raw_sub)]

        pieces: list[tuple[int, int, str]] = []
        buf_s: int | None = None
        buf_e = ts
        for lm in _LINE_RE.finditer(raw_sub):
            ls = ts + lm.start()
            le = ts + lm.end()
            if le - ls > self.max_chars:
                if buf_s is not None:
                    pieces.append((buf_s, buf_e, text[buf_s:buf_e]))
                    buf_s = None
                pieces.extend(self._split_oversized_sentence(text, ls, le))
                continue
            if buf_s is not None and le - buf_s > self.target_chars:
                pieces.append((buf_s, buf_e, text[buf_s:buf_e]))
                buf_s = ls
            elif buf_s is None:
                buf_s = ls
            buf_e = le

        if buf_s is not None:
            pieces.append((buf_s, buf_e, text[buf_s:buf_e]))
        return pieces

    def _split_block(
        self, text: str, b_start: int, b_end: int, *, preserve_lines: bool = False
    ) -> list[tuple[int, int, str]]:
        """Turn text[b_start:b_end] into (char_start, char_end, formatted_text) pieces."""
        ts, te = trim_span(text, b_start, b_end)
        if ts >= te:
            return []
        raw_sub = text[ts:te]
        if preserve_lines or _is_markdown_table_block(raw_sub) or _is_list_block(raw_sub):
            return self._split_line_preserved_block(text, ts, te)
        unwrapped = unwrap_paragraph(raw_sub)
        if not unwrapped:
            return []
        if len(unwrapped) <= self.max_chars:
            return [(ts, te, unwrapped)]

        sent_spans = _sentence_spans(text, ts, te)
        pieces: list[tuple[int, int, str]] = []
        buf_words: list[str] = []
        buf_s: int | None = None
        buf_e = ts
        buf_len = 0

        for ss, se in sent_spans:
            sent_clean = unwrap_paragraph(text[ss:se])
            if not sent_clean:
                continue
            if len(sent_clean) > self.max_chars:
                if buf_words and buf_s is not None:
                    pieces.append((buf_s, buf_e, " ".join(buf_words)))
                    buf_words, buf_s, buf_len = [], None, 0
                pieces.extend(self._split_oversized_sentence(text, ss, se))
                continue

            needed = len(sent_clean) + (1 if buf_words else 0)
            if buf_words and buf_len + needed > self.target_chars and buf_s is not None:
                pieces.append((buf_s, buf_e, " ".join(buf_words)))
                buf_words = [sent_clean]
                buf_s = ss
                buf_e = se
                buf_len = len(sent_clean)
            else:
                if buf_s is None:
                    buf_s = ss
                buf_words.append(sent_clean)
                buf_e = se
                buf_len += needed

        if buf_words and buf_s is not None:
            pieces.append((buf_s, buf_e, " ".join(buf_words)))
        return pieces

    def _tail_overlap(
        self, text: str, span_start: int, span_end: int
    ) -> tuple[int, int, str] | None:
        if self.overlap_sentences <= 0:
            return None
        window_text = text[span_start:span_end]
        if _has_code_fence(window_text):
            return None
        last_para = window_text.rsplit("\n\n", 1)[-1]
        if _is_markdown_table_block(last_para):
            return None
        sents = _sentence_spans(text, span_start, span_end)
        if len(sents) <= self.overlap_sentences:
            return None
        ov_start = sents[-self.overlap_sentences][0]
        ov_end = sents[-1][1]
        tail = unwrap_paragraph(text[ov_start:ov_end])
        if not tail or len(tail) > 300:
            return None
        return (ov_start, ov_end, tail)

    @staticmethod
    def _extract_leading_headings(
        text: str, start: int, end: int
    ) -> tuple[list[tuple[int, str]], list[str], int]:
        """Extract leading Markdown (#..######) or plain-text heading lines from a block."""
        sub = text[start:end]
        line_matches = list(_LINE_RE.finditer(sub))
        if not line_matches:
            return [], [], start

        first_line = line_matches[0].group(0).strip()
        if _MD_HEADING_PARSE_RE.match(first_line):
            md_headings: list[tuple[int, str]] = []
            consumed_until = start
            for idx, lm in enumerate(line_matches):
                if idx >= 6:
                    break
                m = _MD_HEADING_PARSE_RE.match(lm.group(0).strip())
                if m is not None and is_heading(lm.group(0)):
                    md_headings.append((len(m.group(1)), m.group(2).strip()))
                    consumed_until = start + lm.end()
                else:
                    break
            while consumed_until < end and text[consumed_until].isspace():
                consumed_until += 1
            return md_headings, [], consumed_until

        headings: list[str] = []
        consumed_until = start
        for idx, lm in enumerate(line_matches):
            if idx >= 2:
                break
            line_text = lm.group(0)
            if is_heading(line_text) and not line_text.lstrip().startswith("#"):
                headings.append(line_text.strip())
                consumed_until = start + lm.end()
            else:
                break
        if headings:
            while consumed_until < end and text[consumed_until].isspace():
                consumed_until += 1
        return [], headings, consumed_until

    def _format_span_preserving_blocks(self, span_text: str) -> str:
        parts: list[str] = []
        for b_s, b_e, b_fenced in _iter_raw_blocks(span_text):
            sub = span_text[b_s:b_e].strip()
            if not sub:
                continue
            if b_fenced or _is_markdown_table_block(sub) or _is_list_block(sub):
                parts.append(sub)
            else:
                lines = sub.splitlines()
                if len(lines) == 1 and is_heading(lines[0]):
                    parts.append(lines[0].strip())
                else:
                    parts.append(unwrap_paragraph(sub))
        return "\n\n".join(p for p in parts if p).strip()

    def chunk(self, text: str) -> list[Chunk]:
        if not text.strip():
            return []

        chunks: list[Chunk] = []
        fallback_segments: list[tuple[str, bool, str, int, int]] = []
        saw_toc_after_segment = False
        md_heading_stack: dict[int, str] = {}
        current_section = ""
        buf_parts: list[str] = []
        buf_start: int | None = None
        buf_end = 0
        buf_len = 0

        def reset_buf() -> None:
            nonlocal buf_parts, buf_start, buf_len
            buf_parts = []
            buf_start = None
            buf_len = 0

        def flush(carry_overlap: bool) -> None:
            nonlocal buf_parts, buf_start, buf_end, buf_len
            if not buf_parts or buf_start is None:
                reset_buf()
                return
            combined = "\n\n".join(buf_parts).strip()
            substantive = is_substantive_passage(
                combined, min_chars=self.min_chars, min_words=self.min_words
            )
            overlap_span = (
                self._tail_overlap(text, buf_start, buf_end)
                if (carry_overlap and substantive)
                else None
            )
            if substantive:
                chunks.append(
                    Chunk(
                        chunk_index=len(chunks),
                        section=current_section,
                        text=combined,
                        char_start=buf_start,
                        char_end=buf_end,
                        word_count=len(combined.split()),
                    )
                )
            elif combined:
                fallback_segments.append(
                    (current_section, bool(md_heading_stack), combined, buf_start, buf_end)
                )
            if overlap_span is not None:
                ov_s, ov_e, ov_text = overlap_span
                buf_parts = [ov_text]
                buf_start = ov_s
                buf_end = ov_e
                buf_len = len(ov_text)
            else:
                reset_buf()

        for start, end, is_fenced in _iter_raw_blocks(text):
            if not is_fenced:
                if _is_toc_block(text[start:end]):
                    flush(carry_overlap=False)
                    if fallback_segments:
                        saw_toc_after_segment = True
                    continue
                md_headings, plain_headings, rem_start = self._extract_leading_headings(
                    text, start, end
                )
                if md_headings:
                    flush(carry_overlap=False)
                    for level, title_str in md_headings:
                        for k in [k for k in md_heading_stack if k >= level]:
                            del md_heading_stack[k]
                        md_heading_stack[level] = title_str
                    current_section = " > ".join(
                        md_heading_stack[k] for k in sorted(md_heading_stack)
                    )[:160]
                    if rem_start >= end:
                        continue
                    start = rem_start
                elif plain_headings:
                    flush(carry_overlap=False)
                    md_heading_stack.clear()
                    current_section = " ".join(plain_headings)[:120]
                    if rem_start >= end:
                        continue
                    start = rem_start

            for piece_s, piece_e, piece in self._split_block(
                text, start, end, preserve_lines=is_fenced
            ):
                if buf_parts and buf_len + len(piece) + 2 > self.target_chars:
                    flush(carry_overlap=True)
                # If overlap + oversized piece would breach max_chars, drop the overlap seed.
                if buf_parts and buf_len + len(piece) + 2 > self.max_chars:
                    reset_buf()
                if buf_start is None:
                    buf_start = piece_s
                buf_parts.append(piece)
                buf_end = piece_e
                buf_len += len(piece) + (2 if len(buf_parts) > 1 else 0)

        flush(carry_overlap=False)

        if not chunks and fallback_segments:
            if len(fallback_segments) == 1:
                fb_sec, _fb_md, fb_text, fb_s, fb_e = fallback_segments[0]
            elif not saw_toc_after_segment and (
                fallback_segments[-1][4] - fallback_segments[0][3] <= self.max_chars
            ):
                fb_sec = fallback_segments[0][0]
                fb_s = fallback_segments[0][3]
                fb_e = fallback_segments[-1][4]
                fb_text = self._format_span_preserving_blocks(text[fb_s:fb_e])
            else:
                fb_sec, _fb_md, fb_text, fb_s, fb_e = max(
                    fallback_segments, key=lambda seg: len(seg[2])
                )
            if is_short_document_prose(
                fb_text, min_chars=self.min_chars, min_words=self.min_words
            ):
                chunks.append(
                    Chunk(
                        chunk_index=0,
                        section=fb_sec,
                        text=fb_text,
                        char_start=fb_s,
                        char_end=fb_e,
                        word_count=len(fb_text.split()),
                    )
                )
        elif chunks and fallback_segments:
            rescued = [
                Chunk(
                    chunk_index=0,
                    section=fb_sec,
                    text=fb_text,
                    char_start=fb_s,
                    char_end=fb_e,
                    word_count=len(fb_text.split()),
                )
                for fb_sec, fb_md, fb_text, fb_s, fb_e in fallback_segments
                if is_substantive_section_passage(
                    fb_text,
                    min_chars=self.min_chars,
                    min_words=self.min_words,
                    is_markdown_section=fb_md,
                    section=fb_sec,
                )
            ]
            if rescued:
                merged = sorted([*chunks, *rescued], key=lambda c: (c.char_start, c.char_end))
                chunks = [
                    Chunk(
                        chunk_index=idx,
                        section=c.section,
                        text=c.text,
                        char_start=c.char_start,
                        char_end=c.char_end,
                        word_count=c.word_count,
                    )
                    for idx, c in enumerate(merged)
                ]

        return chunks


def get_chunker(strategy: str) -> Chunker:
    """Return a chunker instance for 'structured' or 'naive'."""
    normalized = strategy.strip().lower()
    if normalized == "structured":
        return StructuredChunker()
    if normalized == "naive":
        return NaiveFixedChunker()
    raise ValueError(f"Unknown chunker strategy: {strategy!r}. Expected 'structured' or 'naive'.")
