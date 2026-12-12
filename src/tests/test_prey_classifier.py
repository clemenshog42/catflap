import unittest
import numpy as np
from models import CatFlapPipeline
from processor import CatFlapProcessor


class _Tensor:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Probs:
    def __init__(self, p):
        self.data = _Tensor(p)


class _ClsResult:
    """Minimal stand-in for an Ultralytics classification result."""
    def __init__(self, probs, names):
        self.probs = _Probs(probs)
        self.names = names
        self.boxes = None


class _FakeClassifier:
    def __init__(self, probs, names):
        self.probs, self.names = probs, names
        self.calls = []

    def __call__(self, img, verbose=False):
        self.calls.append(img)
        return [_ClsResult(self.probs, self.names)]


def make_pipeline(classifier, color="grayscale", pad=None):
    p = CatFlapPipeline.__new__(CatFlapPipeline)  # no model loading
    p.classifier = classifier
    p.classifier_path = "models/prey_cls.tflite"
    p.apply_clahe_classifier = False
    p.color_mode_classifier = color
    if pad is not None:
        p.crop_pad = pad
    return p


class TestPreyClassifier(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        self.box = (250, 150, 350, 250)

    def test_prey_probability_is_returned(self):
        clf = _FakeClassifier([0.2, 0.8], {0: "clean", 1: "prey"})
        conf, vis = make_pipeline(clf).run_prey_detector(self.frame, self.box)
        self.assertAlmostEqual(conf, 0.8, places=5)
        self.assertEqual(vis.ndim, 3)

    def test_class_order_does_not_matter(self):
        clf = _FakeClassifier([0.9, 0.1], {0: "prey", 1: "clean"})
        conf, _ = make_pipeline(clf).run_prey_detector(self.frame, self.box)
        self.assertAlmostEqual(conf, 0.9, places=5)

    def test_crop_uses_configured_padding(self):
        clf = _FakeClassifier([1.0, 0.0], {0: "clean", 1: "prey"})
        make_pipeline(clf, pad=(0.0, 0.0, 1.0)).run_prey_detector(self.frame, self.box)
        # face 100x100, bottom +100 -> 100x200 crop, squared with black borders to 200x200
        self.assertEqual(clf.calls[0].shape[:2], (200, 200))

    def test_processor_defaults_stay_on_segmentation_model(self):
        import inspect
        defaults = inspect.signature(CatFlapProcessor.__init__).parameters
        self.assertEqual(defaults["classifier_path"].default, "models/prey_gray.tflite")
        self.assertIsNone(defaults["crop_pad"].default)


if __name__ == "__main__":
    unittest.main()
