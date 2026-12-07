import importlib.util
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from signlang import preprocessing as pp

cv = pytest.importorskip("cv2")
_ref_path = pathlib.Path(__file__).parent / "_reference" / "original_app.py"


@pytest.fixture(scope="module")
def ref():
    pytest.importorskip("mediapipe")
    spec = importlib.util.spec_from_file_location("original_app", _ref_path)
    mod = importlib.util.module_from_spec(spec)
    import sys, types
    # original app imports the removed utils/model packages; stub them out
    sys.modules.setdefault("utils", types.SimpleNamespace(CvFpsCalc=None))
    sys.modules.setdefault("model", types.SimpleNamespace(KeyPointClassifier=None,
                                                          PointHistoryClassifier=None))
    spec.loader.exec_module(mod)
    return mod


class _LM:
    def __init__(self, pts):
        self.landmark = [SimpleNamespace(x=x, y=y) for x, y in pts]


def test_landmark_pipeline_matches_original(ref, rng):
    img = np.zeros((540, 960, 3), np.uint8)
    for _ in range(20):
        lms = _LM(rng.uniform(0, 1, (21, 2)))
        old_list = ref.calc_landmark_list(img, lms)
        new_list = pp.calc_landmark_list(lms.landmark, 960, 540)
        assert old_list == new_list
        assert ref.calc_bounding_rect(img, lms) == pp.calc_bounding_rect(new_list)
        np.testing.assert_allclose(ref.pre_process_landmark(old_list),
                                   pp.pre_process_landmark(new_list), atol=1e-12)


def test_point_history_matches_original(ref, rng):
    img = np.zeros((540, 960, 3), np.uint8)
    hist = [[int(a), int(b)] for a, b in rng.integers(0, 500, (16, 2))]
    np.testing.assert_allclose(ref.pre_process_point_history(img, hist),
                               pp.pre_process_point_history(hist, 960, 540), atol=1e-12)


def test_landmark_features_shape_and_range(rng):
    out = pp.pre_process_landmark(rng.integers(0, 900, (21, 2)).tolist())
    assert len(out) == 42 and max(map(abs, out)) == pytest.approx(1.0)
    assert out[:2] == [0.0, 0.0]


def test_degenerate_landmarks_do_not_divide_by_zero():
    assert pp.pre_process_landmark([[5, 5]] * 21) == [0.0] * 42


def test_empty_point_history():
    assert pp.pre_process_point_history([], 960, 540) == []
