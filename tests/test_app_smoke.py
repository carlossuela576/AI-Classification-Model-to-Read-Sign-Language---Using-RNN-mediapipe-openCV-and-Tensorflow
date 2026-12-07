"""Smoke-test the camera loop with a fake camera and fake MediaPipe results."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

cv = pytest.importorskip("cv2")
pytest.importorskip("tensorflow")
mp = pytest.importorskip("mediapipe")
if not hasattr(mp, "solutions"):
    pytest.skip("installed MediaPipe lacks the legacy solutions API", allow_module_level=True)


class FakeCap:
    def __init__(self, *_):
        self.n = 0

    def set(self, *_):
        pass

    def read(self):
        self.n += 1
        return (self.n <= 5), np.zeros((540, 960, 3), np.uint8)

    def release(self):
        pass


class FakeHands:
    def __init__(self, **_):
        pts = [SimpleNamespace(x=0.5 + 0.01 * i, y=0.5 + 0.015 * i) for i in range(21)]
        hand = SimpleNamespace(landmark=pts)
        handed = SimpleNamespace(classification=[SimpleNamespace(label="Right")])
        self.result = SimpleNamespace(multi_hand_landmarks=[hand], multi_handedness=[handed])

    def process(self, _):
        return self.result

    def close(self):
        pass


def test_main_runs_and_logs(tmp_path, monkeypatch):
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1]))
    import app
    keys = iter([ord("k"), ord("3"), ord("h"), ord("4"), -1, 27])
    monkeypatch.setattr(app.cv, "VideoCapture", FakeCap)
    monkeypatch.setattr(app.cv, "waitKey", lambda _=0: next(keys, 27))
    monkeypatch.setattr(app.cv, "imshow", lambda *a: None)
    monkeypatch.setattr(app.cv, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(app.mp.solutions.hands, "Hands", FakeHands)
    monkeypatch.setattr(sys, "argv", ["app.py", "--drive-root", str(tmp_path),
                                      "--signer-id", "tester", "--bundled-only"])
    app.main()
    kp = list((tmp_path / "raw" / "keypoint").glob("signer_tester_*.csv"))
    ph = list((tmp_path / "raw" / "point_history").glob("signer_tester_*.csv"))
    assert kp and ph
    assert len(kp[0].read_text().splitlines()[0].split(",")) == 43
    assert len(ph[0].read_text().splitlines()[0].split(",")) == 33
