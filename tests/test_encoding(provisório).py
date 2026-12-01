def test_basic():
    """Basic test to verify that pytest is working."""
    assert 1 + 1 == 2


def test_project_imports():
    """Verify that the main project libraries can be imported."""
    import pandas
    import numpy
    import sklearn

    assert pandas is not None
    assert numpy is not None
    assert sklearn is not None
