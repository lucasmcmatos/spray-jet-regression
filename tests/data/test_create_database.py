import pytest
from src.data.create_database import extract_diameter_from_filename

@pytest.mark.parametrize("file_name, expected", [
    ("d2_8.csv", 0.0028),   # D com casa decimal: 2,8 mm
    ("d9_8.csv", 0.0098),   # maior diâmetro: 9,8 mm
    ("d4.csv", 0.004),      # D inteiro, sem underscore: 4 mm
])
def test_extract_diameter_from_filename(file_name, expected):
    assert extract_diameter_from_filename(file_name) == pytest.approx(expected)
