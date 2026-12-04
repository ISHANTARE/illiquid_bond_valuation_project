import pytest

import bondval
from bondval.cli import main


def test_cli_help():
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_version():
    assert bondval.__version__ == "0.1.0"
