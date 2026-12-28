"""NMEA parsing for the live GPS speed source."""

import pynmea2

from src.inference.gps.gps_reader import apply_nmea, empty_fix
from src.utils.speed_source import make_speed_source


def test_gga_without_fix_clears_position():
    data = empty_fix()
    apply_nmea(pynmea2.parse("$GPGGA,054842.000,,,,,0,0,,,M,,M,,0000*47"), data)
    assert data["fix"] is False
    assert data["latitude"] is None
    assert data["longitude"] is None
    assert data["satellites"] == 0


def test_gga_and_rmc_with_fix():
    data = empty_fix()
    apply_nmea(
        pynmea2.parse("$GPGGA,051256.000,2710.0975,N,08311.6444,E,2,4,2.50,202.0,M,-39.5,M,,0000*7D"),
        data,
    )
    apply_nmea(
        pynmea2.parse("$GPRMC,051256.000,A,2710.0975,N,08311.6444,E,0.86,276.45,281226,,,D*69"),
        data,
    )
    assert data["fix"] is True
    assert abs(data["latitude"] - 27.1682917) < 1e-5
    assert abs(data["longitude"] - 83.1940733) < 1e-5
    assert data["satellites"] == 4
    assert data["altitude"] == 202.0
    assert abs(data["speed_kmh"] - 1.59) < 0.02
    assert data["heading"] == 276.45
    apply_nmea(
        pynmea2.parse("$GPGSV,3,1,12,07,59,351,20,09,56,200,,08,53,053,16,30,34,320,*74"),
        data,
    )
    assert data["satellites_in_view"] == 12


def test_unknown_speed_source_still_rejected():
    try:
        make_speed_source("not-a-source")
    except ValueError as exc:
        assert "gps" in str(exc)
    else:
        raise AssertionError("expected ValueError")
