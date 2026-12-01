import operonx
import pytest

from _shared.config import ROOT


@pytest.fixture(scope="session", autouse=True)
def resources():
    """The project's resources.yaml: the ocr: models, by key."""
    return operonx.bootstrap(resources=ROOT / "resources.yaml", env=False)
