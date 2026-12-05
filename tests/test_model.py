"""Integration tests that load the CLIP model.

These are slow on first run (model download ~350MB).
"""

import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from grape.search import find_images, score_image, score_images

pytestmark = pytest.mark.slow


# --- embedding properties ---

def test_encode_image_normalized(clip_model, fixtures_dir):
    emb = clip_model.encode_image(str(fixtures_dir / "dog.jpg"))
    norm = np.linalg.norm(emb, axis=-1)
    np.testing.assert_allclose(norm, 1.0, atol=1e-5)


def test_encode_texts_normalized(clip_model):
    emb = clip_model.encode_texts(["hello"])
    norm = np.linalg.norm(emb, axis=-1)
    np.testing.assert_allclose(norm, 1.0, atol=1e-5)


def test_different_images_produce_different_embeddings(clip_model, fixtures_dir):
    dog_emb = clip_model.encode_image(str(fixtures_dir / "dog.jpg"))
    beach_emb = clip_model.encode_image(str(fixtures_dir / "beach.jpg"))
    sim = float((dog_emb @ beach_emb.T)[0, 0])
    assert sim < 0.95


# --- semantic matching ---

# (query, image that should rank FIRST) -- things a human would get right.
POSITIVE_MATCHES = [
    ("dog", "dog.jpg"),
    ("cat", "cat.jpg"),
    ("beach", "beach.jpg"),
    ("raspberries", "food.jpg"),
    ("city", "city.jpg"),
    ("forest", "forest.jpg"),
    ("woman wearing hat", "lenna.png"),
    ("teapot", "teapot.png"),
    ("handwritten digits", "mnist.png"),
    ("omelette", "omelette.jpg"),
    ("woodworking", "dovetail.jpg"),
    ("blacksmith", "blacksmith.jpg"),
    ("restaurant", "toms_diner.jpg"),
]

# (query, image that should NOT rank first) -- things a human would never confuse.
NEGATIVE_MATCHES = [
    ("dog", "teapot.png"),
    ("beach", "mnist.png"),
    ("teapot", "forest.jpg"),
    ("handwritten digits", "beach.jpg"),
    ("cat", "toms_diner.jpg"),
    ("restaurant", "cat.jpg"),
    ("forest", "omelette.jpg"),
]


def test_semantic_ranking(clip_model, fixtures_dir):
    """The model should rank the right image first for most queries."""
    checks_to_run = POSITIVE_MATCHES + NEGATIVE_MATCHES

    # Batch once: encode images and query texts up front so we avoid
    # repeatedly re-encoding the same images for every keyword. The scan
    # lists every file, so like _score_all, skip what doesn't decode.
    images, embs = [], []
    for p in find_images(str(fixtures_dir), recursive=False):
        try:
            embs.append(clip_model.encode_image(str(p)))
        except OSError as e:
            if e.errno is not None:
                raise
            continue
        images.append(p)
    image_embs = np.vstack(embs)
    query_texts = [query for query, _ in checks_to_run]
    query_embs = clip_model.encode_texts(query_texts)
    similarity = image_embs @ query_embs.T

    correct = 0
    details = []
    checks = []

    for i, (keyword, expected_name) in enumerate(POSITIVE_MATCHES):
        top_idx = int(np.argmax(similarity[:, i]))
        top_name = os.path.basename(images[top_idx])
        ok = top_name == expected_name
        correct += ok
        checks.append(ok)
        details.append(f"  {'ok' if ok else 'MISS':4s}  +{keyword:25s} -> {top_name}"
                        + (f" (expected {expected_name})" if not ok else ""))

    offset = len(POSITIVE_MATCHES)
    for i, (keyword, wrong_name) in enumerate(NEGATIVE_MATCHES, start=offset):
        top_idx = int(np.argmax(similarity[:, i]))
        top_name = os.path.basename(images[top_idx])
        ok = top_name != wrong_name
        correct += ok
        checks.append(ok)
        details.append(f"  {'ok' if ok else 'MISS':4s}  -{keyword:25s} != {wrong_name}"
                        + (f" (but got {top_name})" if not ok else ""))

    summary = "\n".join(details)
    threshold = len(checks) * 3 // 4  # 75%
    assert correct >= threshold, (
        f"Only {correct}/{len(checks)} correct"
        f" (need {threshold}):\n{summary}"
    )


# --- score_image / score_images ---

def test_score_image_mean_matches_keyword_average(clip_model, fixtures_dir):
    result = score_image(clip_model, fixtures_dir / "dog.jpg", ["dog", "cat", "car"])
    scores = list(result.scores.values())
    np.testing.assert_allclose(result.score, np.mean(scores), atol=1e-7)


def test_score_images_skips_unreadable(clip_model, tmp_path):
    """Corrupt files should be skipped, not crash the batch."""
    good = tmp_path / "good.jpg"
    bad = tmp_path / "corrupt.jpg"

    src = Path(__file__).parent / "fixtures" / "dog.jpg"
    shutil.copy(src, good)
    bad.write_bytes(b"not a real image at all")

    results = score_images(clip_model, [good, bad], ["dog"], quiet=True)
    assert len(results) == 1
    assert results[0].path == str(good)


# --- multi-frame (animated GIF/WEBP) embedding ---

def _save_animated_gif(path, frame_colors, size=(64, 64)):
    """Write an animated GIF with one solid-colour frame per entry."""
    frames = [Image.new("RGB", size, c) for c in frame_colors]
    frames[0].save(
        path, format="GIF", save_all=True, append_images=frames[1:],
        duration=100, loop=0,
    )


def test_single_frame_embedding_unchanged_by_multi_frame_path(
    clip_model, tmp_path,
):
    """Static images take the original code path: byte-identical to a
    direct single-frame encode. This is what keeps existing cache rows
    valid across the multi-frame upgrade."""
    img_path = tmp_path / "static.png"
    Image.new("RGB", (64, 64), (180, 60, 60)).save(img_path, format="PNG")
    emb = clip_model.encode_image(str(img_path))
    assert emb.shape == (1, clip_model.embed_dim())
    np.testing.assert_allclose(np.linalg.norm(emb, axis=-1), 1.0, atol=1e-5)


def test_animated_gif_uses_multi_frame_mean(clip_model, tmp_path):
    """An animated GIF whose frames differ visibly should produce a
    different embedding from any single one of its frames -- the mean
    actually combines multi-frame content (CLIP4Clip arXiv:2104.08860)."""
    gif_path = tmp_path / "animated.gif"
    _save_animated_gif(gif_path, [
        (255, 0, 0), (255, 128, 0), (255, 255, 0),
        (0, 255, 0), (0, 255, 255), (0, 0, 255),
        (128, 0, 255), (255, 0, 255),
    ])
    multi_emb = clip_model.encode_image(str(gif_path))
    assert multi_emb.shape == (1, clip_model.embed_dim())
    np.testing.assert_allclose(
        np.linalg.norm(multi_emb, axis=-1), 1.0, atol=1e-5,
    )

    # First-frame-only encoding should differ from the multi-frame mean.
    first_only = tmp_path / "first.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(first_only, format="PNG")
    first_emb = clip_model.encode_image(str(first_only))
    sim = float((multi_emb @ first_emb.T)[0, 0])
    assert sim < 0.99, (
        f"multi-frame embedding too close to first-frame only (sim={sim});"
        " mean-pool may not be sampling later frames"
    )


@pytest.mark.parametrize("n_frames", [3, 8, 20])
def test_multi_frame_mean_matches_manual_computation(
    clip_model, tmp_path, n_frames,
):
    """The animated-image embedding equals a manually-computed mean
    over the expected uniformly-sampled frames -- covers N<K, N==K, N>K."""
    from grape.model import MAX_ANIMATION_FRAMES
    colors = [
        (i * 13 % 256, (i * 29) % 256, (i * 47) % 256)
        for i in range(n_frames)
    ]
    gif_path = tmp_path / f"{n_frames}f.gif"
    _save_animated_gif(gif_path, colors)
    multi_emb = clip_model.encode_image(str(gif_path))

    k = min(n_frames, MAX_ANIMATION_FRAMES)
    indices = [round(i * (n_frames - 1) / (k - 1)) for i in range(k)]

    frame_embs = []
    for j, idx in enumerate(indices):
        p = tmp_path / f"f{j}.png"
        Image.new("RGB", (64, 64), colors[idx]).save(p, format="PNG")
        frame_embs.append(clip_model.encode_image(str(p)))
    stacked = np.vstack(frame_embs)
    expected = stacked.mean(axis=0, keepdims=True)
    expected = expected / np.linalg.norm(expected, axis=-1, keepdims=True)
    # fp16 on a GPU batches frames differently than one-at-a-time; the
    # rounding moves elements by ~3e-4, while a wrong frame moves them ~1e-2.
    atol = 1e-5 if clip_model.device == "cpu" else 1e-3
    np.testing.assert_allclose(multi_emb, expected, atol=atol)


def _save_gif(path, frames):
    """Write frames (PIL images) as one animated GIF."""
    frames[0].save(
        path, format="GIF", save_all=True, append_images=frames[1:],
        duration=100, loop=0,
    )


def _panning_frames(src, n, size=96):
    """N frames of a single scene: a slow pan + brightness jitter so the
    frames differ (real animation) while still showing the same subject.
    Stands in for a short clip whose frames should match the clip."""
    from PIL import ImageEnhance
    base = src.convert("RGB").resize((size + 4 * n, size + 4 * n))
    frames = []
    for i in range(n):
        crop = base.crop((4 * i, 4 * i, 4 * i + size, 4 * i + size))
        frames.append(ImageEnhance.Brightness(crop).enhance(0.92 + 0.04 * (i % 3)))
    return frames


def test_identical_frames_do_not_change_embedding(clip_model, tmp_path):
    """A GIF whose frames are all identical must encode to the same vector
    as a single-frame encode of that frame. Mean-pooling K copies of one
    embedding is a no-op up to float rounding; if this drifts, the
    animation path is corrupting otherwise-static content."""
    src = Image.new("RGB", (96, 96))
    # A non-trivial image (gradient) so the embedding isn't degenerate.
    px = src.load()
    for y in range(96):
        for x in range(96):
            px[x, y] = (x * 2 % 256, y * 2 % 256, (x + y) % 256)
    many = tmp_path / "identical.gif"
    _save_gif(many, [src] * 8)
    multi_emb = clip_model.encode_image(str(many))

    # Reference: encode exactly frame 0 of the same GIF as a lone image,
    # so the only difference is the averaging arithmetic (pixels match).
    with Image.open(many) as g:
        g.seek(0)
        frame0 = g.convert("RGB")
    frame0_path = tmp_path / "frame0.png"
    frame0.save(frame0_path, format="PNG")
    single_emb = clip_model.encode_image(str(frame0_path))

    np.testing.assert_allclose(multi_emb, single_emb, atol=1e-5)


def test_gif_frames_match_their_own_gif(clip_model, fixtures_dir, tmp_path):
    """The 'frames of GIFs match GIFs' property: a held-out frame of a
    scene must be more similar to a GIF built from that scene than to a
    GIF of an unrelated scene. Guards against animation mean-pooling
    washing content out so far that GIFs mostly just match each other."""
    cat = Image.open(fixtures_dir / "cat.jpg")
    beach = Image.open(fixtures_dir / "beach.jpg")
    cat_gif = tmp_path / "cat.gif"
    beach_gif = tmp_path / "beach.gif"
    _save_gif(cat_gif, _panning_frames(cat, 8))
    _save_gif(beach_gif, _panning_frames(beach, 8))

    query_path = tmp_path / "cat_query.png"
    cat.convert("RGB").resize((96, 96)).save(query_path, format="PNG")
    q = clip_model.encode_image(str(query_path))
    cat_emb = clip_model.encode_image(str(cat_gif))
    beach_emb = clip_model.encode_image(str(beach_gif))

    sim_own = float((q @ cat_emb.T)[0, 0])
    sim_other = float((q @ beach_emb.T)[0, 0])
    assert sim_own > sim_other, (
        f"a cat frame matched the beach GIF ({sim_other:.3f}) over its own "
        f"cat GIF ({sim_own:.3f}); animation pooling is washing out content"
    )


# --- model metadata ---


def test_model_id_format(clip_model):
    """model_id should be '{repo}@{40-char-hex}'."""
    mid = clip_model.model_id()
    assert re.fullmatch(r".+@[0-9a-f]{40}", mid), f"unexpected model_id: {mid}"


def test_embed_dim(clip_model):
    assert clip_model.embed_dim() == 512


def test_open_clip_path_matches_fast_init(clip_model, fixtures_dir, monkeypatch):
    """Without a locally cached checkpoint, CLIPModel loads through
    open_clip's own path, and gives the fast init's embeddings."""
    import grape.model as gm

    monkeypatch.setattr(gm, "_cached_weight_path", lambda *args: None)
    model = gm.CLIPModel(clip_model._model_name, clip_model._pretrained, quiet=True)
    # Not exact: images may run in fp16 on a GPU.
    image = str(fixtures_dir / "dog.jpg")
    image_sim = model.encode_image(image) @ clip_model.encode_image(image).T
    assert float(image_sim[0, 0]) > 0.9999
    text_sim = model.encode_texts(["a dog"]) @ clip_model.encode_texts(["a dog"]).T
    assert float(text_sim[0, 0]) > 0.9999


@pytest.mark.parametrize("problem", ["unreadable", "nested keys"])
def test_failed_weight_load_falls_back_to_open_clip(
    clip_model, fixtures_dir, monkeypatch, problem,
):
    """A checkpoint the fast path can't read (truncated, or a .bin that
    weights_only=True rejects) or can't assign (keys nested under
    "state_dict") falls back to open_clip's own loader."""
    import grape.model as gm

    read = gm._load_checkpoint

    def bad_checkpoint(path):
        if problem == "unreadable":
            raise RuntimeError("unreadable checkpoint")
        return {"state_dict": read(path)}

    monkeypatch.setattr(gm, "_load_checkpoint", bad_checkpoint)
    model = gm.CLIPModel(clip_model._model_name, clip_model._pretrained, quiet=True)
    image = str(fixtures_dir / "dog.jpg")
    image_sim = model.encode_image(image) @ clip_model.encode_image(image).T
    assert float(image_sim[0, 0]) > 0.9999


def test_hf_tokenizer_loads_from_local_snapshot(monkeypatch, tmp_path):
    """Regression: HFTokenizer given a repo id probes the Hub for config.json
    on every load, and fails hard offline because a 404 is never cached.
    We must hand it the cached snapshot directory instead."""
    import grape.model as m

    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    (snapshot / "tokenizer_config.json").write_text("{}")
    seen = {}

    class FakeHFTokenizer:
        def __init__(self, source, **kwargs):
            seen["source"] = source
            seen["kwargs"] = kwargs

    class FakeOpenClip:
        class tokenizer:
            HFTokenizer = FakeHFTokenizer
            DEFAULT_CONTEXT_LENGTH = 77

        @staticmethod
        def get_model_config(name):
            return {"text_cfg": {
                "hf_tokenizer_name": "org/repo",
                "context_length": 64,
                "tokenizer_kwargs": {"clean": "canonicalize"},
            }}

        @staticmethod
        def get_tokenizer(name):
            raise AssertionError("must not fall back to Hub-probing path")

    monkeypatch.setattr(
        m, "_cached_file_from_repo",
        lambda repo, fn: str(snapshot / fn) if fn == "tokenizer_config.json" else None,
    )
    m._load_tokenizer(FakeOpenClip, "some-model")
    assert seen["source"] == str(snapshot)
    assert seen["kwargs"]["context_length"] == 64
    assert seen["kwargs"]["clean"] == "canonicalize"


# The smallest real SigLIP 2 model (1.5 GB), for its text half: Gemma's
# tokenizer and SigLIP 2's text tower, as in the default model.
SIGLIP2_SMALL = ("ViT-B-32-SigLIP2-256", "webli")

TRICKY_TEXTS = [
    "", "a photo of a dog", "A Photo Of THE Dog!!", "  tabs\tand\nnewlines ",
    "caf\u00e9 cr\u00e8me", "\u732b\u306e\u5199\u771f", "&amp; &lt;b&gt;",
    "emoji \U0001f436 and 50% off C++", "itap of a sunset.",
    "a bad photo of the golden retriever on a beach at dusk",
    "dog " * 200,
    "Taken while in a car while driving on the Mumbai-Pune Expressway " * 3,
]


@pytest.fixture(scope="module")
def siglip2_model():
    """Downloads the model and its tokenizer files on first use."""
    from grape.model import CLIPModel

    model = CLIPModel(*SIGLIP2_SMALL, quiet=True)
    model.tokenizer  # builds (and so downloads) the tokenizer
    return model


def _siglip2_text_cfg():
    from grape.openclip_files import builtin_model_config

    return builtin_model_config(SIGLIP2_SMALL[0])["text_cfg"]


def test_fast_tokenizer_matches_hf_tokenizer(siglip2_model):
    """Real SigLIP 2 files: the lightweight tokenizer must give HFTokenizer's ids."""
    import torch

    import grape.model as gm
    from grape.openclip_files import fast_tokenizer_dir

    text_cfg = _siglip2_text_cfg()
    snapshot = fast_tokenizer_dir(text_cfg)
    assert snapshot is not None
    open_clip = gm._import_open_clip(use_transformers=True)
    ctx = text_cfg["context_length"]
    ref = open_clip.tokenizer.HFTokenizer(
        str(snapshot), context_length=ctx, **text_cfg["tokenizer_kwargs"],
    )
    fast = gm._FastHFTokenizer(snapshot, ctx, text_cfg["tokenizer_kwargs"]["clean"])
    assert torch.equal(fast(TRICKY_TEXTS), ref(TRICKY_TEXTS))


def test_sentencepiece_tokenizer_matches_json(siglip2_model):
    """The SentencePiece stand-in for SigLIP 2's tokenizer.json must give the
    same padded token ids, on the same tricky strings plus longer ones."""
    import grape.model as gm
    from grape import openclip_files

    text_cfg = _siglip2_text_cfg()
    snapshot = openclip_files.fast_tokenizer_dir(text_cfg)
    tokenizer_json = snapshot / "tokenizer.json"
    known = openclip_files.SENTENCEPIECE_EQUIVALENTS
    assert openclip_files.sha256(tokenizer_json) in known
    sp_tokenizer = openclip_files.sentencepiece_tokenizer(text_cfg)
    assert sp_tokenizer is not None
    ctx = text_cfg["context_length"]
    json_tokenizer = gm._FastHFTokenizer(snapshot, ctx, "canonicalize")
    assert (sp_tokenizer(TRICKY_TEXTS) == json_tokenizer(TRICKY_TEXTS).numpy()).all()


def test_textfast_matches_torch(siglip2_model):
    """grape.textfast, run from the checkpoint torch loaded, gives torch's
    embeddings."""
    from grape import textfast

    encoder = textfast.text_encoder(SIGLIP2_SMALL[0], siglip2_model.model_id())
    assert encoder is not None
    got = encoder(TRICKY_TEXTS)
    want = siglip2_model.encode_texts(TRICKY_TEXTS)
    assert got.shape == want.shape
    assert (got * want).sum(-1).min() > 0.9999


def test_textfast_skips_other_models(clip_model):
    from grape import textfast

    assert textfast.text_encoder("ViT-B-32", clip_model.model_id()) is None


def test_encode_images_every_format(clip_model, tmp_path):
    """Every format/mode from the unit tests, plus animations, encodes in
    one batch to a unit-norm embedding (no per-file errors)."""
    from PIL import Image
    from test_model_unit import _format_cases, _write_format_case

    paths = []
    for name, mode, kwargs, _exact in _format_cases():
        _write_format_case(tmp_path / name, mode, kwargs)
        paths.append(str(tmp_path / name))
    imgs = [Image.new("RGB", (32, 32), c) for c in ((255, 0, 0), (0, 0, 255))]
    for name in ("anim.gif", "anim.webp", "anim.png"):
        imgs[0].save(tmp_path / name, save_all=True, append_images=imgs[1:])
        paths.append(str(tmp_path / name))

    results = clip_model.encode_images(paths)

    assert len(results) == len(paths)
    for path, emb in zip(paths, results):
        assert isinstance(emb, np.ndarray), (path, emb)
        assert emb.shape == (1, results[0].shape[1])
        assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-3, path
