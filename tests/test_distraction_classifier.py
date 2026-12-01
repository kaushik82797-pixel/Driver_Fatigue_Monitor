import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision.distraction_classifier import DistractionClassifier


def test_missing_classifier_model_is_reported(tmp_path):
    classifier = DistractionClassifier(tmp_path / "missing.keras")
    result = classifier.predict(np.zeros((100, 100, 3), dtype=np.uint8))
    assert result["available"] is False
    assert result["status"] == "MODEL_UNAVAILABLE"
    assert "not found" in result["error"]


def test_preprocessing_is_mobilenetv2_rgb_float_batch():
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    frame[:, :, 2] = 255  # BGR red -> RGB red
    prepared = DistractionClassifier.preprocess(frame)
    assert prepared.shape == (1, 224, 224, 3)
    assert prepared.dtype == np.float32
    np.testing.assert_allclose(prepared[0, 0, 0], [1.0, -1.0, -1.0])


def test_predict_classifies_output_and_respects_cadence(tmp_path):
    model_file = tmp_path / "model.keras"
    model_file.touch()
    classifier = DistractionClassifier(model_file, cadence=2)
    classifier.model = Mock()
    classifier.model.predict.return_value = np.array([[0.01, 0.02, 0.88, 0.01, 0.01, 0.01, 0.01, 0.02, 0.01, 0.02]])
    classifier.available = True
    classifier._load_attempted = True
    frame = np.zeros((224, 224, 3), dtype=np.uint8)
    first = classifier.predict(frame)
    second = classifier.predict(frame)
    assert first["class_id"] == "c2"
    assert first["predicted_class"] == "Talking on phone right"
    assert first["status"] == "DISTRACTION_DETECTED"
    assert second == first
    assert classifier.model.predict.call_count == 1


def test_reduced_smoke_model_is_not_loaded_for_live_monitor(monkeypatch, tmp_path):
    import vision.distraction_classifier as module
    model_file = tmp_path / "smoke.keras"
    model_file.touch()
    marker = tmp_path / ".training_smoke_only"
    marker.touch()
    monkeypatch.setattr(module, "SMOKE_MARKER", marker)
    monkeypatch.setattr("tensorflow.keras.models.load_model", lambda _path: Mock(output_shape=(None, 10)))
    classifier = DistractionClassifier(model_file)
    result = classifier.predict(np.zeros((32, 32, 3), dtype=np.uint8))
    assert result["available"] is False
    assert "reduced-data smoke model" in result["error"]
