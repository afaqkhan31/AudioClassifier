import importlib

import pytest

MODULES = ["io", "framing", "filters", "timefeat", "augment", "noise", "pitch", "mfcc",
           "spectral", "features", "models", "train", "evaluate", "predict", "scaling"]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(f"sns_audio.{name}")


def test_constants():
    import sns_audio
    assert sns_audio.SR == 16000
    assert sns_audio.CLASSES == ("speech", "music", "noise")
