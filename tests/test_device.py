import pytest

from anima_weimaraner.device import get_backend, parity_tolerance, resolve_backend


def test_auto_backend_resolves_to_known_value():
    assert get_backend("auto") in {"mlx", "cuda", "cpu"}


def test_parity_tolerance_contract():
    assert parity_tolerance("fp32") == pytest.approx(1e-4)
    assert parity_tolerance("fp16") == pytest.approx(1e-2)


def test_invalid_backend_raises():
    with pytest.raises(ValueError):
        resolve_backend("bogus")  # type: ignore[arg-type]
