"""Live NMEA GPS reader.

Reads GGA/RMC from a serial GPS (default ``/dev/ttyUSB0`` at 4800 baud) on a
background thread. ``snapshot()`` is safe to call from the ADAS worker.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Optional

import pynmea2
import serial

PORT = "/dev/ttyUSB0"
BAUDRATE = 4800
STALE_S = 2.0
KNOTS_TO_KMH = 1.852


def empty_fix():
    return {
        "latitude": None,
        "longitude": None,
        "altitude": None,
        "speed_kmh": None,
        "heading": None,
        "satellites": 0,
        "satellites_in_view": 0,
        "fix": False,
    }


def _as_float(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def apply_nmea(msg, data: dict) -> dict:
    """Update ``data`` from one parsed NMEA sentence. Returns ``data``."""
    sentence = getattr(msg, "sentence_type", "") or ""
    if sentence == "GGA":
        qual = int(getattr(msg, "gps_qual", 0) or 0)
        sats = int(getattr(msg, "num_sats", 0) or 0)
        data["satellites"] = sats
        raw_lat = getattr(msg, "lat", None)
        raw_lon = getattr(msg, "lon", None)
        if qual > 0 and raw_lat and raw_lon:
            data["latitude"] = float(msg.latitude)
            data["longitude"] = float(msg.longitude)
            data["altitude"] = _as_float(getattr(msg, "altitude", None))
            data["fix"] = True
        else:
            data["latitude"] = None
            data["longitude"] = None
            data["altitude"] = None
            data["fix"] = False
    elif sentence == "RMC":
        status = str(getattr(msg, "status", "") or "")
        spd = _as_float(getattr(msg, "spd_over_grnd", None))
        course = _as_float(getattr(msg, "true_course", None))
        if status == "A":
            data["speed_kmh"] = None if spd is None else round(spd * KNOTS_TO_KMH, 2)
            data["heading"] = course
            raw_lat = getattr(msg, "lat", None)
            raw_lon = getattr(msg, "lon", None)
            if raw_lat and raw_lon:
                data["latitude"] = float(msg.latitude)
                data["longitude"] = float(msg.longitude)
            data["fix"] = True
        else:
            data["speed_kmh"] = None
            data["heading"] = None
            data["fix"] = False
    elif sentence == "GSV":
        data["satellites_in_view"] = int(getattr(msg, "num_sv_in_view", 0) or 0)
    return data


class GpsReader:
    """Background serial reader. One process should own the GPS port."""

    def __init__(self, port: str = PORT, baudrate: int = BAUDRATE, timeout: float = 1.0):
        self.port = port or PORT
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self._data = empty_fix()
        self._t = 0.0
        self._run = False
        self._thread = None
        self._ser = None
        self._error = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        try:
            self._ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
        except Exception as exc:
            raise RuntimeError(f"GPS not connected ({self.port}): {exc}") from exc
        self._run = True
        self._error = None
        self._thread = threading.Thread(target=self._poll, name="gps-reader", daemon=True)
        self._thread.start()
        print(f"[GPS] Reading {self.port} at {self.baudrate} baud", flush=True)

    def _poll(self):
        while self._run and self._ser is not None:
            try:
                raw = self._ser.readline()
                if not raw:
                    continue
                line = raw.decode("ascii", errors="ignore").strip()
                if not line.startswith("$"):
                    continue
                try:
                    msg = pynmea2.parse(line)
                except pynmea2.ParseError:
                    continue
                if getattr(msg, "sentence_type", "") not in ("GGA", "RMC", "GSV"):
                    continue
                with self._lock:
                    apply_nmea(msg, self._data)
                    self._t = time.monotonic()
            except Exception as exc:
                self._error = str(exc)
                time.sleep(0.2)

    def snapshot(self) -> dict:
        with self._lock:
            data = dict(self._data)
            age = None if self._t <= 0.0 else (time.monotonic() - self._t)
        stale = age is None or age > STALE_S
        data["age_s"] = age
        data["stale"] = stale
        if stale:
            data["fix"] = False
        data["port"] = self.port
        if self._error:
            data["error"] = self._error
        return data

    def close(self):
        self._run = False
        ser = self._ser
        self._ser = None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)
        self._thread = None


def read_gps(port: str = PORT, baudrate: int = BAUDRATE):
    reader = GpsReader(port=port, baudrate=baudrate)
    reader.start()
    print("GPS reader started...")
    try:
        while True:
            print(json.dumps(reader.snapshot(), indent=2))
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("GPS reader stopped.")
    finally:
        reader.close()


if __name__ == "__main__":
    read_gps()
