import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Settings  # noqa: E402
from services.pipeline import Service  # noqa: E402
from fakes import HashEmbedder, OverlapReranker, ScriptedLLM  # noqa: E402

SAMPLES = ROOT / "data" / "samples"


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    return Settings(data_dir=d, samples_dir=SAMPLES, abstain_threshold=0.3,
                    min_context_score=0.0, eval_dataset=ROOT / "data" / "eval_dataset.json",
                    eval_results_dir=d / "eval", judge_enabled=True)


@pytest.fixture(scope="session")
def service(settings):
    s = Service(settings, embedder=HashEmbedder(), reranker=OverlapReranker(), llm=ScriptedLLM())
    s.preload_samples()
    return s
