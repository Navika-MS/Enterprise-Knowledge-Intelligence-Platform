import pytest

from services.answer import is_abstention, parse_citations, split_question
from services.calculator import needs_calculation, plan_and_compute, safe_eval
from services.conflicts import detect_conflicts
from schemas import Chunk, ScoredChunk
from fakes import ScriptedLLM


def sc(text, doc="d.pdf", page=1, ctype="text", cid=None):
    return ScoredChunk(Chunk(cid or f"{doc}:{page}:{hash(text) % 999}", doc, doc, page, ctype, text), 0.9)


def test_safe_eval():
    assert safe_eval("(a - b) / b * 100", {"a": 17.6, "b": 15.2}) == pytest.approx(15.789, rel=1e-3)
    assert safe_eval("120 × 0.45 + 8", {}) == pytest.approx(62)
    for bad in ("__import__('os')", "a.__class__", "open('x')", "2 ** 1000"):
        with pytest.raises((ValueError, SyntaxError)):
            safe_eval(bad, {"a": 1})


def test_calc_detection():
    assert needs_calculation("What was total revenue in FY2024?")
    assert needs_calculation("By what percentage did revenue grow?")
    assert not needs_calculation("Who approves travel?")


def test_plan_and_compute_verifies_operands():
    plan = {"needed": True, "expression": "q1 + q2", "result_unit": "USD million", "description": "sum",
            "operands": [{"name": "q1", "value": 14.1, "unit": "USD million", "source": "S1"},
                         {"name": "q2", "value": 99, "unit": "USD million", "source": "S1"}]}
    calc = plan_and_compute("total?", "", {"S1": "| Q1 | 14.1 |\n| Q2 | 15.3 |"}, ScriptedLLM(plan))
    assert calc.result == pytest.approx(113.1)
    assert calc.operands[0].verified and not calc.operands[1].verified
    assert not calc.all_verified


def test_conflict_detected_between_documents():
    a = sc("Employees travelling on approved business may claim a meal allowance of $50 per day.", "handbook.pdf", 4)
    b = sc("Meal allowance: employees on approved business travel may claim a meal allowance of $60 per day.", "policy.pdf", 2)
    found = detect_conflicts("What is the daily meal allowance for business travel?", [("S1", a), ("S2", b)])
    assert found and {found[0].a_value, found[0].b_value} == {"50", "60"}


def test_no_conflict_between_table_rows_with_different_qualifiers():
    t = sc("| City tier | Hotel cap (USD/night) |\n|---|---|\n| Tier 1 | 250 |\n| Tier 2 | 180 |", "p.pdf", 2, "table")
    assert detect_conflicts("What is the hotel cap?", [("S1", t)]) == []


def test_citation_and_abstention_parsing():
    assert parse_citations("A [S1]. B [S2, S3]. C [S1]") == ["S1", "S2", "S3"]
    assert is_abstention("I could not find sufficient evidence in the provided documents to answer this question.")
    assert not is_abstention("The allowance is $60 [S1].")
    assert len(split_question("What is the notice period for M1, and also what applies during probation?")) == 2


def test_prompt_trimming_keeps_relevant_part():
    from services.prompts import trim_for_prompt
    filler = " ".join(f"Unrelated sentence number {i} about office plants." for i in range(40))
    text = filler + " The notice period for a Senior Manager (M2) is 90 days. " + filler
    out = trim_for_prompt(text, "What is the notice period for a Senior Manager?", 120)
    assert "90 days" in out and len(out.split()) <= 160
    rows = "\n".join(f"| Item {i} | {i * 10} |" for i in range(60))
    table = "| Item | Cost (USD) |\n|---|---|\n" + rows + "\n| Hotel Tier 2 | 180 |"
    out = trim_for_prompt(table, "What is the Hotel Tier 2 cost?", 60)
    assert out.startswith("| Item | Cost (USD) |") and "| Hotel Tier 2 | 180 |" in out and len(out.splitlines()) < 30


def test_abbreviations_are_spelled_out_for_search():
    from services.query import expand, learn_acronyms
    learned = learn_acronyms(["The Classification and Regression Tree (CART) is a predictive algorithm.",
                              "The Expectation-Maximization (EM) algorithm iterates."])
    assert learned == {"cart": "classification and regression tree", "em": "expectation-maximization"}
    assert expand("List out the ML models", learned) == "List out the ML (machine learning) models"
    assert expand("What is CART?", learned) == "What is CART (classification and regression tree)?"
    assert expand("What is machine learning (ML)?", learned).count("machine learning") == 1


def test_abstain_threshold_follows_the_reranker():
    from config import Settings
    assert Settings(rerank_model="BAAI/bge-reranker-base", abstain_threshold=None).abstain_threshold == 0.15
    assert Settings(rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2", abstain_threshold=None).abstain_threshold == 0.02
    assert Settings(abstain_threshold=0.3).abstain_threshold == 0.3


def test_list_questions_get_more_of_each_source():
    from services.prompts import is_list_question, word_budget
    assert is_list_question("List out the ML models") and is_list_question("What are the types of learning?")
    assert not is_list_question("What is machine learning")
    assert word_budget("List out the ML models", 120) == 210 and word_budget("What is ML?", 120) == 120


def test_typos_are_fixed_with_the_documents_own_words():
    from services.query import build_vocab, correct_spelling, page_reference
    vocab = build_vocab(["A decision tree splits data. The definition of classification is given here. "
                         "Decision trees and classification are covered; supervised learning too. A definition again."])
    assert correct_spelling("decesion tree diagram", vocab) == "decision tree diagram"
    assert correct_spelling("defenition of classification", vocab) == "definition of classification"
    assert correct_spelling("content of pg 56", vocab) == "content of pg 56"       # real words are left alone
    assert page_reference("content of pg 56") == 56 and page_reference("what is on page 3?") == 3
    assert page_reference("What is CART?") is None


def test_page_questions_use_that_page(service):
    ctx, ranked = service.engine.select_context("content of pg 2", None, {})
    assert ctx and all(sc.chunk.page == 2 for sc in ctx)
