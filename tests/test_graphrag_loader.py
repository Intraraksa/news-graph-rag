"""GraphRAG step 1: loading articles from disk into Documents."""

import pytest

from my_agent.utils.graphrag.loader import load_documents

ARTICLE = (
    "Title: Salah seals win\n"
    "Source: The Guardian\n"
    "Author: Andy Hunter\n"
    "Published: 2023-10-26T21:00:42+00:00\n"
    "Category: sports\n"
    "URL: https://example.com/a\n"
    "\n"
    "Liverpool beat Toulouse.\n"
)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_header_fields_become_metadata(tmp_path):
    file = write(tmp_path / "salah.txt", ARTICLE)

    [doc] = load_documents(file)

    assert doc.metadata == {
        "title": "Salah seals win",
        "source_name": "The Guardian",
        "author": "Andy Hunter",
        "published": "2023-10-26T21:00:42+00:00",
        "category": "sports",
        "url": "https://example.com/a",
        "source": str(file),
        "doc_id": "salah",
    }


def test_content_is_title_then_body(tmp_path):
    [doc] = load_documents(write(tmp_path / "a.txt", ARTICLE))

    assert doc.page_content == "Salah seals win\n\nLiverpool beat Toulouse."


def test_html_entities_are_unescaped_in_title_and_body(tmp_path):
    text = "Title: Mossad&#039;s failure\n\nHamas&#039; attack &amp; more\n"

    [doc] = load_documents(write(tmp_path / "a.txt", text))

    assert doc.metadata["title"] == "Mossad's failure"
    assert doc.page_content == "Mossad's failure\n\nHamas' attack & more"


def test_empty_author_is_omitted(tmp_path):
    text = "Title: T\nAuthor: \n\nBody\n"

    [doc] = load_documents(write(tmp_path / "a.txt", text))

    assert "author" not in doc.metadata


def test_file_without_header_loads_whole_text(tmp_path):
    file = write(tmp_path / "notes.md", "# Notes\n\nJust text: with a colon.\n")

    [doc] = load_documents(file)

    assert doc.page_content == "# Notes\n\nJust text: with a colon."
    assert doc.metadata == {"source": str(file), "doc_id": "notes"}


def test_directory_load_is_recursive_sorted_and_skips_unsupported(tmp_path):
    write(tmp_path / "b.txt", "B body")
    write(tmp_path / "sub" / "a.md", "A body")
    write(tmp_path / "c.pdf", "not loaded")

    docs = load_documents(tmp_path)

    assert [d.metadata["doc_id"] for d in docs] == ["b", "a"]


def test_limit_caps_number_of_documents(tmp_path):
    for name in "abc":
        write(tmp_path / f"{name}.txt", f"{name} body")

    docs = load_documents(tmp_path, limit=2)

    assert [d.metadata["doc_id"] for d in docs] == ["a", "b"]


def test_empty_body_file_is_skipped_others_still_load(tmp_path):
    write(tmp_path / "a.txt", "Title: Only a header\n\n")
    write(tmp_path / "b.txt", "Real body")

    docs = load_documents(tmp_path)

    assert [d.metadata["doc_id"] for d in docs] == ["b"]


def test_empty_directory_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="No documents loaded"):
        load_documents(tmp_path)


def test_missing_path_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")


def test_unsupported_single_file_raises_value_error(tmp_path):
    file = write(tmp_path / "a.pdf", "x")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_documents(file)
