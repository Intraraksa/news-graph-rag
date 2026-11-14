"""GraphRAG step 5: cleaning extracted graph documents into one consistent graph."""

from langchain_core.documents import Document
from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship

from my_agent.utils.graphrag.graph_builder import build_graph, normalize_id


def node(node_id, node_type="Person", **properties):
    return Node(id=node_id, type=node_type, properties=properties)


def rel(source, target, rel_type="PLAYS_FOR"):
    return Relationship(source=source, target=target, type=rel_type)


def chunk_graph(chunk_id, nodes, relationships=()):
    source = Document(page_content=f"text of {chunk_id}", metadata={"chunk_id": chunk_id})
    return GraphDocument(nodes=list(nodes), relationships=list(relationships), source=source)


def entity_ids(graph_doc):
    return [n.id for n in graph_doc.nodes]


def test_normalize_id_trims_collapses_whitespace_and_casefolds():
    assert normalize_id("  Lionel \n Messi ") == "lionel messi"


def test_differently_spelled_mentions_across_chunks_become_one_entity_id():
    docs = [
        chunk_graph("a:0", [node(" Lionel  Messi ")]),
        chunk_graph("a:1", [node("lionel messi")]),
    ]

    result = build_graph(docs)

    assert entity_ids(result[0]) == entity_ids(result[1]) == ["lionel messi"]


def test_most_common_original_spelling_becomes_the_display_name():
    # "Lionel Messi" appears twice, "lionel messi" once.
    docs = [
        chunk_graph("a:0", [node("Lionel Messi")]),
        chunk_graph("a:1", [node("lionel messi")]),
        chunk_graph("a:2", [node("Lionel Messi")]),
    ]

    result = build_graph(docs)

    assert result[0].nodes[0].properties["name"] == "Lionel Messi"


def test_each_chunk_keeps_its_own_graph_document_so_mentions_survive():
    docs = [
        chunk_graph("a:0", [node("Liverpool", "Team")]),
        chunk_graph("b:0", [node("Liverpool", "Team")]),
    ]

    result = build_graph(docs)

    assert [g.source.metadata["chunk_id"] for g in result] == ["a:0", "b:0"]


def test_conflicting_types_for_one_id_resolve_to_the_majority_type():
    # Team twice, Location once -> Team everywhere.
    docs = [
        chunk_graph("a:0", [node("Liverpool", "Location")]),
        chunk_graph("a:1", [node("Liverpool", "Team")]),
        chunk_graph("a:2", [node("Liverpool", "Team")]),
    ]

    result = build_graph(docs)

    assert [g.nodes[0].type for g in result] == ["Team", "Team", "Team"]


def test_type_tie_goes_to_the_type_seen_first():
    docs = [
        chunk_graph("a:0", [node("Apple", "Organization")]),
        chunk_graph("a:1", [node("Apple", "Product")]),
    ]

    result = build_graph(docs)

    assert result[1].nodes[0].type == "Organization"


def test_longest_description_wins_when_merging_properties():
    docs = [
        chunk_graph("a:0", [node("Salah", description="Footballer")]),
        chunk_graph("a:1", [node("Salah", description="Egyptian footballer at Liverpool")]),
    ]

    result = build_graph(docs)

    assert result[0].nodes[0].properties["description"] == "Egyptian footballer at Liverpool"


def test_other_properties_keep_the_first_non_empty_value():
    docs = [
        chunk_graph("a:0", [node("Salah", position="")]),
        chunk_graph("a:1", [node("Salah", position="Forward")]),
        chunk_graph("a:2", [node("Salah", position="Winger")]),
    ]

    result = build_graph(docs)

    assert result[0].nodes[0].properties["position"] == "Forward"


def test_nodes_with_blank_ids_are_dropped():
    docs = [chunk_graph("a:0", [node("   "), node("Salah")])]

    result = build_graph(docs)

    assert entity_ids(result[0]) == ["salah"]


def test_a_chunk_left_with_no_entities_is_dropped():
    docs = [chunk_graph("a:0", [node("")]), chunk_graph("a:1", [node("Salah")])]

    result = build_graph(docs)

    assert [g.source.metadata["chunk_id"] for g in result] == ["a:1"]


def test_relationship_repeated_across_chunks_is_kept_once_in_the_first_chunk():
    salah, liverpool = node("Salah"), node("Liverpool", "Team")
    docs = [
        chunk_graph("a:0", [salah, liverpool], [rel(salah, liverpool)]),
        chunk_graph("a:1", [salah, liverpool], [rel(salah, liverpool)]),
    ]

    result = build_graph(docs)

    assert [len(g.relationships) for g in result] == [1, 0]


def test_kept_relationship_records_the_chunk_it_came_from():
    salah, liverpool = node("Salah"), node("Liverpool", "Team")
    docs = [chunk_graph("a:3", [salah, liverpool], [rel(salah, liverpool)])]

    result = build_graph(docs)

    assert result[0].relationships[0].properties == {"chunk_id": "a:3"}


def test_relationship_endpoints_use_the_normalized_entity_ids():
    salah, liverpool = node("Mo Salah"), node("Liverpool FC", "Team")
    docs = [chunk_graph("a:0", [salah, liverpool], [rel(salah, liverpool)])]

    result = build_graph(docs)

    only = result[0].relationships[0]
    assert (only.source.id, only.type, only.target.id) == ("mo salah", "PLAYS_FOR", "liverpool fc")


def test_relationship_type_is_upper_snake_cased():
    salah, liverpool = node("Salah"), node("Liverpool", "Team")
    docs = [chunk_graph("a:0", [salah, liverpool], [rel(salah, liverpool, "plays for")])]

    result = build_graph(docs)

    assert result[0].relationships[0].type == "PLAYS_FOR"


def test_relationship_with_an_endpoint_missing_from_the_chunk_is_dropped():
    salah, liverpool = node("Salah"), node("Liverpool", "Team")
    docs = [chunk_graph("a:0", [salah], [rel(salah, liverpool)])]

    result = build_graph(docs)

    assert result[0].relationships == []


def test_relationship_whose_endpoints_normalize_to_the_same_entity_is_dropped():
    upper, lower = node("Man Utd", "Team"), node("man utd", "Team")
    docs = [chunk_graph("a:0", [upper, lower], [rel(upper, lower, "COMPETED_AGAINST")])]

    result = build_graph(docs)

    assert result[0].relationships == []


def test_duplicate_mentions_inside_one_chunk_appear_once():
    docs = [chunk_graph("a:0", [node("Salah"), node("SALAH")])]

    result = build_graph(docs)

    assert entity_ids(result[0]) == ["salah"]


def test_source_document_id_is_the_chunk_id():
    docs = [chunk_graph("a:7", [node("Salah")])]

    result = build_graph(docs)

    assert result[0].source.metadata["id"] == "a:7"


def test_input_graph_documents_are_not_mutated():
    salah = node(" Mo  Salah ")
    docs = [chunk_graph("a:0", [salah])]

    build_graph(docs)

    assert (salah.id, salah.properties, "id" in docs[0].source.metadata) == (" Mo  Salah ", {}, False)


def test_empty_input_gives_an_empty_graph():
    assert build_graph([]) == []
