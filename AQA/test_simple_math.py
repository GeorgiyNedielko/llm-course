import pytest
from simple_math import SimpleMath  # Импортируем класс из твоего модуля


@pytest.fixture
def math():
    """Фикстура для создания экземпляра SimpleMath перед тестами"""
    return SimpleMath()


def test_square_positive(math):
    assert math.square(2) == 4
    assert math.square(5) == 25


def test_square_negative(math):
    assert math.square(-3) == 9
    assert math.square(-1) == 1


def test_square_zero(math):
    assert math.square(0) == 0


def test_cube_positive(math):
    assert math.cube(2) == 8
    assert math.cube(3) == 27


def test_cube_negative(math):
    assert math.cube(-2) == -8
    assert math.cube(-3) == -27


def test_cube_zero(math):
    assert math.cube(0) == 0
