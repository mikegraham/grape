"""grape.textfast: SigLIP 2's text tower in NumPy, without torch.

These need no downloads; test_model.py checks a real model.
"""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

import grape.cli as cli
from grape import textfast

# A small SigLIP 2-style text tower: the shape keys of a real SigLIP 2
# config, with small sizes.
TINY_TEXT_CFG = {
    "context_length": 8, "vocab_size": 40, "width": 32, "heads": 4,
    "layers": 2, "no_causal_mask": True, "proj_bias": True,
    "pool_type": "last", "norm_kwargs": {"eps": 1e-6},
    "act_kwargs": {"approximate": "tanh"},
}


def _save_tiny_checkpoint(path, dtype=None):
    """Build the tower with open_clip (random weights), save it as an
    open_clip checkpoint would hold it (in *dtype*, if given), and return it."""
    import torch
    from open_clip.model import _build_text_tower
    from safetensors.torch import save_file

    tower = _build_text_tower(16, TINY_TEXT_CFG).eval()
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in tower.parameters():  # biases start at zero otherwise
            param.copy_(torch.randn(param.shape, generator=generator) * 0.2)
    state = {f"text.{k}": v.contiguous() for k, v in tower.state_dict().items()}
    if dtype is not None:
        state = {k: v.to(dtype) for k, v in state.items()}
    save_file(state, str(path))
    return tower


def test_matches_torch_on_a_random_tower(tmp_path):
    import torch

    path = tmp_path / "open_clip_model.safetensors"
    tower = _save_tiny_checkpoint(path)
    ids = np.random.default_rng(0).integers(0, 40, size=(3, 8))
    with torch.no_grad():
        want = tower(torch.from_numpy(ids)).numpy()
    want /= np.linalg.norm(want, axis=-1, keepdims=True)
    tensors = textfast._open_safetensors(str(path))
    encoder = textfast.TextEncoder(tensors, tokenizer=None, text_cfg=TINY_TEXT_CFG)
    got = encoder.encode_ids(ids)
    assert got.dtype == np.float32
    assert (got * want).sum(-1).min() > 0.9999


def test_supports_every_siglip2_model_and_nothing_else():
    """Every SigLIP 2 config open_clip ships has the text tower textfast
    runs; CLIP's and the first SigLIP's don't."""
    import open_clip

    from grape.openclip_files import builtin_model_config

    models = open_clip.list_models()
    siglip2 = [m for m in models if "SigLIP2" in m and "naflex" not in m]
    assert siglip2
    for name in siglip2:
        assert textfast.supports(builtin_model_config(name)["text_cfg"]), name
    for name in ("ViT-B-32", "ViT-B-16-SigLIP"):
        assert not textfast.supports(builtin_model_config(name)["text_cfg"]), name


def test_cli_encodes_keywords_without_importing_torch(tmp_path):
    """With a text encoder available, a keyword search never imports torch."""
    _save_tiny_checkpoint(tmp_path / "open_clip_model.safetensors")
    script = textwrap.dedent(f"""
        import sys

        class NoTorch:
            def find_spec(self, name, path=None, target=None):
                if name == "torch" or name.startswith("torch."):
                    raise ImportError("torch imported")

        sys.meta_path.insert(0, NoTorch())
        import numpy as np

        import grape.cli as cli
        from grape import textfast

        def tokenize(texts):
            return np.zeros((len(texts), 8), dtype=np.int64)

        def text_encoder(model_name, model_id):
            path = {str(tmp_path / "open_clip_model.safetensors")!r}
            tensors = textfast._open_safetensors(path)
            return textfast.TextEncoder(tensors, tokenize, {TINY_TEXT_CFG!r})

        textfast.text_encoder = text_encoder

        model = cli._LazyModel("tiny", "test", quiet=True)
        emb = cli._encode_keywords(
            model, ["a photo of a dog", "sunset"], ["{{}}"],
            ("org/tiny@abc", None), cache=None, images_to_encode=False,
        )
        print(emb.shape, "torch" in sys.modules)
    """)
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True,
    )
    assert out.stdout.split() == ["(2,", "16)", "False"]


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_no_encoder_for_weights_numpy_cannot_read(tmp_path, monkeypatch, dtype):
    """F16 weights are read; BF16 ones (NumPy has no bfloat16) mean torch."""
    import torch

    path = tmp_path / "open_clip_model.safetensors"
    _save_tiny_checkpoint(path, getattr(torch, dtype))
    monkeypatch.setattr(
        textfast, "builtin_model_config", lambda name: {"text_cfg": TINY_TEXT_CFG},
    )
    monkeypatch.setattr(
        textfast.hf_cache, "cached_weight_file", lambda repo, commit: path,
    )
    monkeypatch.setattr(textfast, "sentencepiece_tokenizer", lambda text_cfg: object())
    encoder = textfast.text_encoder("tiny", "org/tiny@abc")
    assert (encoder is not None) == (dtype == "float16")


@pytest.mark.parametrize("model_id", ["org/tiny", "org/missing@abc"])
def test_no_encoder_without_a_cached_checkpoint(model_id):
    """No commit in the id, or no such snapshot: torch it is."""
    assert textfast.text_encoder("ViT-B-32-SigLIP2-256", model_id) is None


@pytest.mark.parametrize("n_prompts, images_to_encode", [
    (1, True),  # torch loads for the images anyway
    (cli.FAST_TEXT_MAX_PROMPTS + 1, False),  # loading torch is faster
])
def test_text_goes_to_torch(monkeypatch, n_prompts, images_to_encode):
    def no_text_encoder(model_name, model_id):
        raise AssertionError("NumPy path used")

    class Model:
        model_name = "tiny"

        def encode_texts(self, texts):
            return np.ones((len(texts), 4), dtype=np.float32)

        def model_id(self):
            return "org/tiny@abc"

    monkeypatch.setattr(textfast, "text_encoder", no_text_encoder)
    keywords = [f"dog {i}" for i in range(n_prompts)]
    emb = cli._encode_keywords(
        Model(), keywords, ["{}"], ("org/tiny@abc", None),
        cache=None, images_to_encode=images_to_encode,
    )
    assert emb.shape == (n_prompts, 4)


def test_default_context_length_is_open_clips():
    import open_clip

    from grape.openclip_files import DEFAULT_CONTEXT_LENGTH

    assert DEFAULT_CONTEXT_LENGTH == open_clip.tokenizer.DEFAULT_CONTEXT_LENGTH


def test_cached_sha256_reads_the_blob_name(tmp_path):
    """A snapshot link to a blob named by a SHA-256 gives that name; any
    other file is hashed."""
    import hashlib

    from grape.openclip_files import cached_sha256

    data = b"tokenizer"
    digest = hashlib.sha256(data).hexdigest()
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / ("0" * 64)).write_bytes(data)  # name is trusted
    (tmp_path / "blobs" / "store-name").write_bytes(data)
    (tmp_path / "by-sha").symlink_to(tmp_path / "blobs" / ("0" * 64))
    (tmp_path / "other").symlink_to(tmp_path / "blobs" / "store-name")
    (tmp_path / "copy").write_bytes(data)
    assert cached_sha256(tmp_path / "by-sha") == "0" * 64
    assert cached_sha256(tmp_path / "other") == digest
    assert cached_sha256(tmp_path / "copy") == digest
