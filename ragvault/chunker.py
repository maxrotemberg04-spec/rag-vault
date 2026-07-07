import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_EXCLUDES = (".obsidian", ".trash", ".ragvault", ".git")
MAX_SECTION_CHARS = 1600


class VaultReadError(Exception):
    pass

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]")
FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n?", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
CALLOUT_RE = re.compile(r"^>\s*\[!\w+\][+-]?\s*")
CHECKBOX_RE = re.compile(r"^(\s*[-*]) \[[ xX]\]\s+")


@dataclass
class VaultFile:
    rel_path: str
    content: str
    mtime: float


@dataclass
class Chunk:
    note_path: str
    title: str
    breadcrumb: str
    display_text: str
    embed_text: str
    links: list[str] = field(default_factory=list)


def walk_vault(vault: Path, excludes: tuple[str, ...] = DEFAULT_EXCLUDES) -> list[VaultFile]:
    files = []
    for path in sorted(vault.rglob("*.md")):
        rel = path.relative_to(vault)
        dirs = rel.parts[:-1]
        if any(d in excludes or d.startswith(".") for d in dirs) or rel.name.startswith("."):
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise VaultReadError(f"Can't read {rel}: {exc}") from exc
        files.append(VaultFile(str(rel), content, path.stat().st_mtime))
    return files


def chunk_note(rel_path: str, text: str) -> list[Chunk]:
    meta, body = _parse_frontmatter(text)
    title = meta.get("title") or Path(rel_path).stem

    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current: list[str] = []

    def crumb() -> str:
        trail = " > ".join(h for _, h in heading_stack)
        return f"{title} > {trail}" if trail else title

    def flush() -> None:
        block = "\n".join(current).strip()
        if block:
            sections.append((crumb(), block))
        current.clear()

    in_code = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, match.group(2).strip()))
        else:
            current.append(line)
    flush()

    chunks = []
    for breadcrumb, section in sections:
        for block in _split_long(section):
            chunks.append(
                Chunk(
                    note_path=rel_path,
                    title=title,
                    breadcrumb=breadcrumb,
                    display_text=block,
                    embed_text=f"{breadcrumb}\n{_clean_for_embedding(block)}",
                    links=[m.group(1).strip() for m in WIKILINK_RE.finditer(block)],
                )
            )
    return chunks


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = _unquote(value.strip())
    return meta, text[match.end():]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        return value[1:-1]
    return value


def _clean_for_embedding(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = CALLOUT_RE.sub("> ", line)
        line = CHECKBOX_RE.sub(r"\1 ", line)
        lines.append(line)
    return WIKILINK_RE.sub(lambda m: (m.group(2) or m.group(1)).strip(), "\n".join(lines))


def _split_long(text: str, limit: int = MAX_SECTION_CHARS) -> list[str]:
    """Split on paragraph boundaries with one-paragraph overlap.

    Soft cap: a paragraph longer than the limit is kept intact (never split
    mid-paragraph); overlap is dropped when it would push a block over the limit.
    """
    if len(text) <= limit:
        return [text]
    paragraphs = text.split("\n\n")
    blocks: list[str] = []
    buf = ""
    prev = ""
    for para in paragraphs:
        candidate = f"{buf}\n\n{para}" if buf else para
        if len(candidate) > limit and buf:
            blocks.append(buf)
            seeded = f"{prev}\n\n{para}" if prev else para
            buf = seeded if len(seeded) <= limit else para
        else:
            buf = candidate
        prev = para
    if buf:
        blocks.append(buf)
    return blocks
