import pytest

from ragvault.chunker import VaultReadError, chunk_note, walk_vault

NOTE = """---
title: Test Note
tags: [demo]
---
Intro paragraph before any heading.

# Big Topic
Some content about [[Trail Coach|Coach]] here.

## Safety
> [!warning] careful
- [ ] test the guardrails
The safety layer has 109 tests.

# Other Topic
Content under the second h1.
"""


def test_splits_on_headings_with_breadcrumbs():
    chunks = chunk_note("Projects/Test.md", NOTE)
    crumbs = [c.breadcrumb for c in chunks]
    assert crumbs == [
        "Test Note",
        "Test Note > Big Topic",
        "Test Note > Big Topic > Safety",
        "Test Note > Other Topic",
    ]
    assert all(c.note_path == "Projects/Test.md" for c in chunks)


def test_frontmatter_title_and_fallback():
    assert chunk_note("A.md", NOTE)[0].title == "Test Note"
    assert chunk_note("📄 Résumé.md", "just text")[0].title == "📄 Résumé"


def test_embed_text_cleaned_display_verbatim():
    chunks = chunk_note("T.md", NOTE)
    safety = next(c for c in chunks if "Safety" in c.breadcrumb)
    assert "[!warning]" in safety.display_text
    assert "[!warning]" not in safety.embed_text
    assert "- [ ]" in safety.display_text
    assert "- [ ]" not in safety.embed_text
    big = next(c for c in chunks if c.breadcrumb.endswith("Big Topic"))
    assert "[[Trail Coach|Coach]]" in big.display_text
    assert "Coach" in big.embed_text and "[[" not in big.embed_text
    assert big.embed_text.startswith("Test Note > Big Topic")


def test_wikilink_targets_extracted():
    big = chunk_note("T.md", NOTE)[1]
    assert big.links == ["Trail Coach"]


def test_headings_inside_code_fences_ignored():
    text = "# Real\n```\n# not a heading\n```\nafter\n"
    chunks = chunk_note("T.md", text)
    assert len(chunks) == 1
    assert "# not a heading" in chunks[0].display_text


def test_long_sections_split_with_overlap():
    paras = [f"Paragraph {i} " + "x" * 300 for i in range(8)]
    text = "# Long\n" + "\n\n".join(paras)
    chunks = chunk_note("T.md", text)
    assert len(chunks) > 1
    assert all(c.breadcrumb == "T > Long" for c in chunks)
    assert "Paragraph 0" in chunks[0].display_text
    # overlap: the first paragraph of chunk N repeats the last paragraph of chunk N-1
    last_para_first_chunk = chunks[0].display_text.split("\n\n")[-1][:20]
    assert last_para_first_chunk in chunks[1].display_text


def test_walk_vault_skips_hidden_and_excluded(tmp_path):
    (tmp_path / "Note.md").write_text("hello", encoding="utf-8")
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / ".obsidian" / "config.md").write_text("skip", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "🧠 Emoji Note.md").write_text("hi", encoding="utf-8")
    files = walk_vault(tmp_path)
    paths = [f.rel_path for f in files]
    assert paths == ["Note.md", "sub/🧠 Emoji Note.md"]
    assert files[0].content == "hello" and files[0].mtime > 0


def test_frontmatter_quoted_title_unquoted():
    text = '---\ntitle: "Sprint Log: Week 3"\n---\n# H\nbody\n'
    chunks = chunk_note("S.md", text)
    assert chunks[0].title == "Sprint Log: Week 3"
    assert chunks[0].breadcrumb == "Sprint Log: Week 3 > H"


def test_oversized_single_paragraph_kept_intact():
    body = "x" * 2000
    chunks = chunk_note("T.md", f"# Long\n{body}")
    assert len(chunks) == 1
    assert chunks[0].display_text == body


def test_overlap_dropped_when_it_would_oversize():
    paras = ["a" * 900, "b" * 900, "c" * 900]
    text = "# Long\n" + "\n\n".join(paras)
    chunks = chunk_note("T.md", text)
    assert all(len(c.display_text) <= 1600 for c in chunks)
    assert chunks[-1].display_text.endswith("c" * 900)


def test_unaliased_wikilink_cleaned():
    chunks = chunk_note("T.md", "see [[Other Note]] now")
    assert "[[" not in chunks[0].embed_text
    assert "Other Note" in chunks[0].embed_text


def test_custom_excludes(tmp_path):
    (tmp_path / "Keep.md").write_text("k", encoding="utf-8")
    (tmp_path / "Skip").mkdir()
    (tmp_path / "Skip" / "s.md").write_text("s", encoding="utf-8")
    files = walk_vault(tmp_path, excludes=("Skip",))
    assert [f.rel_path for f in files] == ["Keep.md"]


def test_unreadable_file_raises_named_error(tmp_path):
    bad = tmp_path / "Bad.md"
    bad.write_bytes(b"\xff\xfe invalid \xff")
    with pytest.raises(VaultReadError, match="Bad.md"):
        walk_vault(tmp_path)
