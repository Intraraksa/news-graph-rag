"""GraphRAG query side: retriever.py with the Neo4j boundary faked."""

import pytest

from my_agent.utils.graphrag import retriever
from my_agent.utils.graphrag.retriever import (
    DOCUMENT_SEARCH_QUERY,
    ENTITY_FACTS_QUERY,
    ENTITY_PASSAGES_QUERY,
    ENTITY_SEARCH_QUERY,
    NO_MATCH_MESSAGE,
    retrieve_context,
    to_fulltext_query,
)
from tests.fakes import FakeNeo4jGraph


# --- builders ------------------------------------------------------------------


def entity_row(name, *, type="Person", description=None, score=1.0):
    return {
        "id": name.casefold(),
        "name": name,
        "type": type,
        "description": description,
        "score": score,
    }


def fact_row(source, rel_type, target):
    return {"source": source, "type": rel_type, "target": target}


def passage_row(chunk_id, *, title="An article", text="Some text.", published=None):
    return {"id": chunk_id, "title": title, "published": published, "text": text}


def graph_with(entities=(), facts=(), entity_passages=(), keyword_passages=()):
    return FakeNeo4jGraph(
        {
            ENTITY_SEARCH_QUERY: list(entities),
            ENTITY_FACTS_QUERY: list(facts),
            ENTITY_PASSAGES_QUERY: list(entity_passages),
            DOCUMENT_SEARCH_QUERY: list(keyword_passages),
        }
    )


# --- to_fulltext_query ---------------------------------------------------------


def test_fulltext_query_removes_lucene_special_characters():
    assert to_fulltext_query('Who is "Sam Altman"? (OpenAI)') == "who is sam altman openai"


def test_fulltext_query_lowercases_boolean_operators_so_they_are_searched_as_words():
    assert to_fulltext_query("Hamas AND Israel NOT Gaza") == "hamas and israel not gaza"


def test_fulltext_query_of_only_symbols_is_empty():
    assert to_fulltext_query("?!*") == ""


# --- retrieve_context: guards ------------------------------------------------------


@pytest.mark.parametrize("question", ["", "   ", "?!*"])
def test_unsearchable_question_returns_no_match_message(question):
    assert retrieve_context(question, graph=graph_with()) == NO_MATCH_MESSAGE


def test_unsearchable_question_never_queries_the_database():
    graph = graph_with()

    retrieve_context("?!*", graph=graph)

    assert graph.calls == []


def test_question_with_no_matches_returns_no_match_message():
    assert retrieve_context("unknown topic", graph=graph_with()) == NO_MATCH_MESSAGE


def test_user_text_is_sent_as_a_parameter_never_inside_the_cypher():
    graph = graph_with(entities=[entity_row("Sam Altman")])

    retrieve_context("altman injected", graph=graph)

    assert not any("injected" in cypher for cypher in graph.queries())


def test_entity_search_receives_the_sanitized_query():
    graph = graph_with()

    retrieve_context("Sam Altman?", graph=graph)

    assert graph.calls[0][1]["query"] == "sam altman"


# --- retrieve_context: content ------------------------------------------------------


def test_matched_entity_is_listed_with_type_and_description():
    graph = graph_with(
        entities=[entity_row("Mossad", type="Organization", description="Israeli intelligence")]
    )

    context = retrieve_context("mossad", graph=graph)

    assert "- Mossad (Organization): Israeli intelligence" in context


def test_relationship_type_is_rendered_as_plain_words():
    graph = graph_with(
        entities=[entity_row("Sam Altman")],
        facts=[fact_row("Sam Altman", "WORKS_FOR", "OpenAI")],
    )

    context = retrieve_context("sam altman", graph=graph)

    assert "- Sam Altman works for OpenAI" in context


def test_passage_is_labelled_with_title_and_published_date():
    graph = graph_with(
        keyword_passages=[
            passage_row("a:0", title="Intel failure", published="2023-10-08", text="Body.")
        ]
    )

    context = retrieve_context("intel", graph=graph)

    assert "- [Intel failure, 2023-10-08] Body." in context


def test_entity_linked_passages_come_before_keyword_passages():
    graph = graph_with(
        entities=[entity_row("Hamas")],
        entity_passages=[passage_row("a:1", text="ENTITY-LINKED")],
        keyword_passages=[passage_row("b:0", text="KEYWORD-ONLY")],
    )

    context = retrieve_context("hamas", graph=graph)

    assert context.index("ENTITY-LINKED") < context.index("KEYWORD-ONLY")


def test_keyword_top_up_skips_a_chunk_already_found_via_entities():
    graph = graph_with(
        entities=[entity_row("Hamas")],
        entity_passages=[passage_row("a:1", text="SHARED-CHUNK")],
        keyword_passages=[passage_row("a:1", text="SHARED-CHUNK")],
    )

    context = retrieve_context("hamas", graph=graph)

    assert context.count("SHARED-CHUNK") == 1


def test_at_most_three_passages_are_returned():
    graph = graph_with(
        keyword_passages=[passage_row(f"c:{i}", text=f"PASSAGE-{i}") for i in range(5)]
    )

    context = retrieve_context("anything", graph=graph)

    assert "PASSAGE-3" not in context


def test_entity_results_survive_a_failing_keyword_index():
    graph = graph_with(entities=[entity_row("Israel", type="Location")])
    graph.responses[DOCUMENT_SEARCH_QUERY] = RuntimeError("no such index")

    context = retrieve_context("israel", graph=graph)

    assert "- Israel (Location)" in context


# --- caps ------------------------------------------------------------------------


def test_long_passage_is_cut_at_a_word_boundary_with_ellipsis():
    # 200 x "word " = 1000 chars; the 600-char cap minus "..." leaves 597 chars,
    # whose last whole word ends at char 594 (119 words x 5 - 1 trailing space).
    graph = graph_with(keyword_passages=[passage_row("d:0", title="T", text="word " * 200)])

    context = retrieve_context("word", graph=graph)

    assert context.endswith("- [T] " + ("word " * 119).rstrip() + "...")


def test_context_never_exceeds_the_total_character_cap():
    many_facts = [fact_row("A" * 300, "RELATED_TO", "B" * 300) for _ in range(10)]
    graph = graph_with(entities=[entity_row("A")], facts=many_facts)

    context = retrieve_context("a", graph=graph)

    assert len(context) == retriever.MAX_CONTEXT_CHARS
