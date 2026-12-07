from datetime import datetime, timedelta, timezone

import pytest

from signlang import registry


def test_publish_resolve_latest_and_pinned(tmp_path):
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    d1 = registry.publish(tmp_path, "m", b"one", ["A", "B"], {"c": 1}, {"accuracy": 0.9}, now=t0)
    d2 = registry.publish(tmp_path, "m", b"two", ["A", "B"], {"c": 2}, {"accuracy": 0.95},
                          now=t0 + timedelta(seconds=1))
    assert registry.resolve(tmp_path, "m").tflite.read_bytes() == b"two"
    assert registry.resolve(tmp_path, "m", d1.name).tflite.read_bytes() == b"one"
    assert d1 != d2 and (d2 / "labels.csv").read_text().split() == ["A", "B"]


def test_resolve_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        registry.resolve(tmp_path, "nothing")


def test_fallback_to_bundled(tmp_path):
    p, l, src = registry.resolve_or_bundled(tmp_path, "nothing", "a.tflite", "a.csv")
    assert src == "bundled" and p.name == "a.tflite"
    p, l, src = registry.resolve_or_bundled(None, "nothing", "a.tflite", "a.csv")
    assert src == "bundled"
