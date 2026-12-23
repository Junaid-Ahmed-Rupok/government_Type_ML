import pandas as pd
import pytest

from govtype import config
from govtype.predictor import Predictor
from govtype.web import create_app


@pytest.fixture(scope="session")
def table() -> pd.DataFrame:
    return pd.read_csv(config.DATA_PATH)


@pytest.fixture(scope="session")
def predictor() -> Predictor:
    return Predictor.load()


@pytest.fixture
def profile(predictor):
    return predictor.typical_profile("Democracy")


@pytest.fixture(scope="session")
def client(predictor):
    return create_app(predictor).test_client()
