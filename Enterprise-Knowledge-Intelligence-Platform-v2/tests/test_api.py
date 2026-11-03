import json
import time

import pytest
from fastapi.testclient import TestClient

import main
from conftest import SAMPLES


@pytest.fixture(scope="module")
def client(service, settings):
    main.state["service"] = service
    main.state["startup"] = "ready"
    main.settings = settings
    return TestClient(main.app)


def stream(client, question):
    r = client.post("/api/ask/stream", json={"question": question, "use_cache": False})
    assert r.status_code == 200
    return [json.loads(l[6:]) for l in r.text.split("\n") if l.startswith("data: ")]


def test_health_and_documents(client):
    h = client.get("/api/health").json()
    assert h["documents"] == 4 and h["chunks"] > 20
    names = {d["name"] for d in client.get("/api/documents").json()}
    assert "employee_handbook.pdf" in names


def test_answer_stream_has_evidence_tokens_and_valid_citation(client):
    events = stream(client, "How many days of paid annual leave does a permanent employee get?")
    types = [e["type"] for e in events]
    assert types[0] == "status" and "evidence" in types and "token" in types and types[-1] == "final"
    final = events[-1]
    assert not final["abstained"]
    assert final["citations"] and final["citations"][0]["doc_name"] == "employee_handbook.pdf"
    assert final["citations"][0]["page"] == 2
    assert final["checks"]["invalid_citations"] == []


def test_abstains_without_calling_llm(client, service):
    before = len(service.llm.calls)
    final = stream(client, "Quantum chromodynamics lattice gauge symmetry?")[-1]
    assert final["abstained"] and final["citations"] == []
    assert len(service.llm.calls) == before


def test_conflict_event(client):
    events = stream(client, "What is the daily meal allowance for business travel?")
    conflicts = [e for e in events if e["type"] == "conflicts"]
    assert conflicts, "expected the $50 vs $60 meal allowance conflict to be detected"
    values = {conflicts[0]["items"][0]["a_value"], conflicts[0]["items"][0]["b_value"]}
    assert values == {"50", "60"}


def test_cache_hit(client):
    q = {"question": "What are the standard supplier payment terms?"}
    client.post("/api/ask", json=q)
    second = client.post("/api/ask", json=q).json()
    assert second["cached"] is True


def test_page_image_with_highlight(client, service):
    chunk = service.store.chunks[0]
    r = client.get(f"/api/documents/{chunk.doc_id}/pages/{chunk.page}/image", params={"chunk_id": chunk.id})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


def test_upload_and_delete(client, service):
    data = (SAMPLES / "financial_procedures.pdf").read_bytes()
    jobs = client.post("/api/documents", files=[("files", ("copy.pdf", data, "application/pdf"))]).json()["jobs"]
    for _ in range(100):
        j = client.get(f"/api/jobs/{jobs[0]}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert j["status"] == "done", j
    assert j["progress"] == 1.0 and j["message"] == "Ready to ask" and j["doc"]["chunks"] > 0
    # identical bytes -> same doc id, re-ingest replaces instead of duplicating
    assert len(service.store.docs) == 4
    assert client.post("/api/documents", files=[("files", ("x.txt", b"hi", "text/plain"))]).status_code == 400


def test_swagger_and_homepage(client):
    assert client.get("/docs").status_code == 200
    assert "DocIntel" in client.get("/").text


def test_no_evaluation_in_the_app(client):
    # evaluation is a terminal tool now: no tab in the page, no endpoints in the API
    page = client.get("/").text
    assert 'data-tab="evaluation"' not in page and "eval-full" not in page
    assert client.get("/api/eval/latest").status_code == 404
    assert client.post("/api/eval/run", json={}).status_code in (404, 405)
    assert not any(p.startswith("/api/eval") for p in client.get("/openapi.json").json()["paths"])


def test_eval_quick_and_full_modes(settings, service):
    from evaluation import runner
    quick = runner.evaluate(service, settings, mode="quick")
    m = quick["meta"]
    assert m["questions_answered"] == 9 and m["questions_retrieval"] == 16      # 9 categories
    assert "llm_judge" in m["checks_skipped"] and not any("LLM-as-judge" in c for c in m["checks_run"])
    assert quick["generation"]["summary"]["grounding_method"] == "lexical"
    assert set(quick["retrieval"]) == {"bm25", "dense", "hybrid", "hybrid_rerank"}
    full = runner.evaluate(service, settings, mode="full", limit=12)
    assert full["meta"]["questions_answered"] == 12
    assert any("LLM-as-judge" in c for c in full["meta"]["checks_run"])
    for k in ("mean", "p50", "p90", "p95"):
        assert k in full["generation"]["latency_ms"]["total"]
    report = runner.save(full, settings)
    assert "Failed cases" in report.read_text()


def test_evaluate_cli_uses_its_own_index(tmp_path, monkeypatch, capsys):
    import evaluate
    import services.pipeline as pipeline
    from config import Settings
    from fakes import HashEmbedder, OverlapReranker, ScriptedLLM
    from conftest import ROOT
    real = pipeline.Service
    built = []

    def fake_service(settings, load_llm=True):
        built.append(settings)
        return real(settings, embedder=HashEmbedder(), reranker=OverlapReranker(), llm=ScriptedLLM())
    monkeypatch.setattr(pipeline, "Service", fake_service)
    s = Settings(data_dir=tmp_path / "app", eval_workspace=tmp_path / "ws", eval_results_dir=tmp_path / "res",
                 eval_dataset=ROOT / "data" / "eval_dataset.json", eval_docs_dir=SAMPLES, abstain_threshold=0.3)
    monkeypatch.setattr(evaluate, "get_settings", lambda: s)
    assert evaluate.main(["--mode", "quick"]) == 0
    out = capsys.readouterr().out
    assert "SUMMARY (quick mode)" in out and "Failed cases" in out and "indexed in" in out
    assert built[0].index_dir == tmp_path / "ws" / "index"             # never the app's index
    assert not (tmp_path / "app" / "index").exists()
    assert (tmp_path / "res" / "report_quick.md").exists() and (tmp_path / "res" / "quick_latest.json").exists()
    assert evaluate.main(["--mode", "quick", "--retrieval-only"]) == 0  # second run reuses the index
    out = capsys.readouterr().out
    assert "(reused)" in out and "indexed in" not in out and "answers: disabled" in out


def test_reupload_unchanged_file_is_skipped_and_duplicates_share_a_job(service, tmp_path):
    from services.pipeline import file_doc_id
    src = SAMPLES / "employee_handbook.pdf"
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    a.write_bytes(src.read_bytes()); b.write_bytes(src.read_bytes())
    info = service.store.docs[file_doc_id(src)]
    assert info.stage_seconds["embedding_s"] >= 0 and "extract_total_s" in info.stage_seconds
    j1 = service.start_ingest_job(a, "employee_handbook.pdf")
    j2 = service.start_ingest_job(b, "employee_handbook.pdf")
    for _ in range(100):
        if service.jobs[j1]["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    job = service.jobs[j1]
    assert job["status"] == "done" and job["skipped"] is True            # same bytes + same settings: no re-embedding
    assert j2 == j1 or service.jobs[j2]["skipped"] is True


def test_deleted_samples_do_not_come_back(tmp_path):
    from config import Settings
    from services.pipeline import Service
    from fakes import HashEmbedder, OverlapReranker, ScriptedLLM
    from conftest import SAMPLES
    s = Settings(data_dir=tmp_path, samples_dir=SAMPLES)
    first = Service(s, embedder=HashEmbedder(), reranker=OverlapReranker(), llm=ScriptedLLM())
    first.preload_samples()
    assert len(first.store.docs) == 4
    for doc_id in list(first.store.docs):
        first.delete(doc_id)
    restarted = Service(s, embedder=HashEmbedder(), reranker=OverlapReranker(), llm=ScriptedLLM())
    restarted.preload_samples()
    assert restarted.store.docs == {}


def test_phrase_labels_resolve_to_pages(service):
    from evaluation.runner import gold_pages
    q = {"relevant": [{"doc": "employee_handbook.pdf", "contains": "24 days of paid  annual leave"},
                      {"doc": "employee_handbook.pdf", "contains": "text that is nowhere in the file"}]}
    pages = gold_pages(q, service.store.chunks)
    assert pages == {("employee_handbook.pdf", 2)}
    assert gold_pages({"relevant": [{"doc": "x.pdf", "page": 3}]}, []) == {("x.pdf", 3)}


def test_evaluate_any_pdf_with_generated_questions(tmp_path, monkeypatch, capsys):
    import json as _json
    import evaluate
    import services.pipeline as pipeline
    from config import Settings
    from fakes import HashEmbedder, OverlapReranker, ScriptedLLM
    real = pipeline.Service
    monkeypatch.setattr(pipeline, "Service", lambda s, load_llm=True: real(
        s, embedder=HashEmbedder(), reranker=OverlapReranker(), llm=ScriptedLLM()))
    s = Settings(data_dir=tmp_path / "app", eval_workspace=tmp_path / "ws", eval_results_dir=tmp_path / "res",
                 abstain_threshold=0.3)
    monkeypatch.setattr(evaluate, "get_settings", lambda: s)
    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes((SAMPLES / "employee_handbook.pdf").read_bytes())
    # the app already has this PDF: the evaluation copies its vectors instead of embedding again
    app = real(s, embedder=HashEmbedder(), reranker=OverlapReranker(), llm=ScriptedLLM())
    app.ingest(pdf)
    assert evaluate.main(["--mode", "full", "--pdf", str(pdf)]) == 0
    out = capsys.readouterr().out
    assert "reused the app's index" in out and "Generated" in out
    data = _json.loads((tmp_path / "res" / "generated" / "handbook_questions.json").read_text())
    qs = data["questions"]
    assert sum(q["answerable"] for q in qs) >= 8 and any(not q["answerable"] for q in qs)
    assert all(q["relevant"][0]["doc"] == "handbook.pdf" for q in qs if q["answerable"])
    result = _json.loads((tmp_path / "res" / "full_handbook_latest.json").read_text())
    assert result["meta"]["documents"] == ["handbook.pdf"]                       # only that PDF is scored
    assert not any(f["kind"] == "label_not_found" for f in result["failures"])   # every generated label resolves
    assert result["retrieval"]["hybrid_rerank"]["n"] >= 8
    assert (tmp_path / "res" / "report_full_handbook.md").exists()
