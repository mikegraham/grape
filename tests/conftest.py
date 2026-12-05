from pathlib import Path

import pytest

import grape.cli
import grape.model

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _no_user_cache(tmp_path_factory, monkeypatch):
    """Point the default cache at a temp dir, never the real user cache.
    (Not in tmp_path: tests scan that for images.)"""
    cache_dir = str(tmp_path_factory.mktemp("user-cache"))
    monkeypatch.setattr(grape.cli, "_user_cache_dir", lambda: cache_dir)


@pytest.fixture(autouse=True)
def _drop_import_stubs():
    """Remove the stubs an in-process main() leaves in sys.modules."""
    yield
    grape.model._drop_stubs(*grape.model._STUBBED)


@pytest.fixture
def fixtures_dir():
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def clip_model():
    """Load the CLIP model once for the entire test session."""
    from grape.model import CLIPModel
    return CLIPModel(model_name="ViT-B-32", pretrained="laion2b_s34b_b79k")
