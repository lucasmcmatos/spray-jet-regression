import pytest
from src.data.create_database import extract_diameter_from_filename, convert_rows, read_pressure_unit

@pytest.mark.parametrize("file_name, expected", [
    ("d2_8.csv", 0.0028),   # D com casa decimal: 2,8 mm
    ("d9_8.csv", 0.0098),   # maior diâmetro: 9,8 mm
    ("d4.csv", 0.004),      # D inteiro, sem underscore: 4 mm
])
def test_extract_diameter_from_filename(file_name, expected):
    assert extract_diameter_from_filename(file_name) == pytest.approx(expected)

def test_convert_rows_converts_to_float():
    rows = [["5,00E-04", "6,12E-03", "3,79E-04", "-1,20E-04", "4,54E+00"]]
    assert convert_rows(rows) == [pytest.approx([0.0005, 0.00612, 0.000379, -0.00012, 4.54])]

@pytest.mark.parametrize("label, expected", [
    ("Pressure [ atm ]", "atm"),
    ("Pressure [ Pa ]", "Pa"),
])
def test_read_pressure_unit(tmp_path, label, expected):
    file = tmp_path / "d4.csv"
    file.write_text(f"[Data];;;\nX [ m ];Y [ m ];Z [ m ];{label};Velocity [ m s^-1 ]\n", encoding="iso-8859-1")
    assert read_pressure_unit(str(file)) == expected

def test_convert_rows_drops_null_rows():
    rows = [
        ["5,00E-04", "0,00E+00", "0,00E+00", "3,40E-03", "3,20E+02"],
        ["5,00E-04", "2,94E-01", "1,82E-02", "null", "null"],
    ]
    assert len(convert_rows(rows)) == 1
