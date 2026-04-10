from anima_weimaraner.cli import main


def test_cli_backend_command():
    code = main(["--backend", "auto", "backend"])
    assert code == 0


def test_cli_smoke_command():
    code = main(["--backend", "auto", "smoke", "--batch-size", "1", "--image-size", "64"])
    assert code == 0
