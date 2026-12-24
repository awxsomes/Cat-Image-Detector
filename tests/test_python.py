import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import build_web
from classifier import load_checkpoint, load_model
from common import hand_features
from evaluate import MIN_FRAMES, load_webcam, recordings
from make_fixtures import fixtures
from train import MLP, session_split


@pytest.fixture(autouse=True)
def in_repo(monkeypatch):
    monkeypatch.chdir(ROOT)


def test_fixtures_match_current_python():
    saved = json.loads((ROOT / "tests/fixtures.json").read_text(encoding="utf-8"))
    now = json.loads(json.dumps(fixtures()))
    assert now["decider"]["shown"] == saved["decider"]["shown"]
    for a, b in zip(now["hands"], saved["hands"], strict=True):
        assert np.allclose(a["features"], b["features"], atol=2e-6)
    for a, b in zip(now["predictions"], saved["predictions"], strict=True):
        assert np.allclose(a["probs"], b["probs"], atol=1e-6)


def test_hand_features_ignore_position_size_and_side():
    p = np.random.default_rng(1).uniform(0, 1, (21, 3))
    base = hand_features(p, False, 1.5)
    assert np.allclose(hand_features(p * 0.5 + [0.2, 0.1, 0], False, 1.5), base, atol=1e-4)
    flipped = hand_features(p * [-1, 1, 1] + [1, 0, 0], True, 1.5)
    assert np.allclose(flipped[2:], base[2:], atol=1e-4) and flipped[1] == 1


def test_original_checkpoint_survives_conversion(tmp_path):
    ckpt = torch.load("expression_model.pt", map_location="cpu", weights_only=False)
    net = MLP(ckpt["n_in"], len(ckpt["classes"]))
    net.load_state_dict(ckpt["state_dict"])
    X = load_webcam()[0]
    z = (torch.from_numpy(X) - torch.from_numpy(ckpt["mean"])) / torch.from_numpy(ckpt["std"])
    want = torch.softmax(net.eval()(z), 1).detach().numpy()
    load_checkpoint().save(tmp_path / "m.json")
    assert np.allclose(load_model(tmp_path / "m.json").predict_proba(X), want, atol=1e-4)


def test_splits_never_share_a_recording():
    _, _, labels, groups = load_webcam()
    for seed in range(20):
        tr, te = session_split(labels, groups, 0.25, seed)
        assert not set(groups[tr]) & set(groups[te])
        assert set(labels[tr]) == set(labels[te]) == set(labels)


def test_fragments_join_a_recording_of_the_same_label():
    labels = np.array(["a"] * 3 + ["a"] * MIN_FRAMES + ["b"] * MIN_FRAMES)
    sessions = np.array([0] * 3 + [1] * MIN_FRAMES + [2] * MIN_FRAMES)
    assert set(recordings(labels, sessions)[:3]) == {1}


def test_install_detects_edits_and_refuses_foreign_folders(tmp_path, monkeypatch):
    dist, target = tmp_path / "dist", tmp_path / "site"
    dist.mkdir()
    (dist / "a.js").write_text("one")
    manifest = {"files": {"a.js": build_web.sha(dist / "a.js")}}
    (dist / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(build_web, "DIST", dist)
    build_web.install(target, manifest)
    assert build_web.problems(target, manifest) == []
    (target / "a.js").write_text("edited")
    assert build_web.problems(target, manifest) == ["changed a.js"]
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "mine.txt").write_text("keep")
    with pytest.raises(SystemExit):
        build_web.install(foreign, manifest)
