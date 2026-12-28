from importlib.metadata import version

import eval_platform


def test_package_is_installed() -> None:
    """The package is importable because it is installed, not because of the cwd."""
    assert eval_platform.__doc__
    assert version("eval-platform") == "0.1.0"
