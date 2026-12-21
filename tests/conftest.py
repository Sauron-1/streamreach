"""Exercise each backend available in the build under test."""

import pytest
import streamreach


@pytest.fixture(params=["cpu", "cuda"] if streamreach.cuda_devices() else ["cpu"])
def backend(request):
    return request.param
