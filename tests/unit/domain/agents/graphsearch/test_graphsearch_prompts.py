from src.agents.graphsearch.prompts import GRAPH_GENERATE_ANSWER_PROMPT


def test_graph_generate_answer_prompt_includes_structured_sections() -> None:
    rendered = GRAPH_GENERATE_ANSWER_PROMPT.format(
        context="--- Entities (KG) ---\n1,\"Attention\",\"METHOD\"",
        question="What is attention?",
    )
    assert "## Direct Answer" in rendered
    assert "## Key Entities & Roles" in rendered
    assert "## Relationships & Multi-Hop Connections" in rendered
    assert "## Cross-Paper Bridges & Themes" in rendered
    assert "I don't have sufficient information to answer this question." in rendered