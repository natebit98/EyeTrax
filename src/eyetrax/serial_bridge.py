from __future__ import annotations

import os
import time
from typing import Optional

try:
    import serial
except ImportError:  # pragma: no cover - dependency is optional at runtime
    serial = None


class GazeSerialOutput:
    """Simple interface used to send the current gaze point to a downstream device."""

    def update(self, x: Optional[float], y: Optional[float]) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class USBSerialGazeOutput(GazeSerialOutput):
    """Write gaze coordinates as CSV to a serial port.

    Format: "x,y\n"
    Example: "412.31,287.93\n"
    Invalid tracking frames are sent as "-1,-1\n".
    """

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        timeout: float = 0.1,
    ) -> None:
        if serial is None:
            raise RuntimeError(
                "pyserial is required for serial gaze output. "
                "Install it with: pip install pyserial"
            )

        self.port = port or self._resolve_port()
        self.baudrate = baudrate
        self.timeout = timeout
        self._serial = None
        self._connect()

    @staticmethod
    def _resolve_port() -> str:
        env_port = os.environ.get("EYETRAX_SERIAL_PORT")
        if env_port:
            return env_port

        # Try the usual USB serial ports first. This keeps the demo usable on both
        # Windows and Linux/macOS without needing extra configuration.
        candidates = [
            "/dev/ttyUSB0",
            "/dev/ttyACM0",
            "/dev/tty.usbserial",
            "/dev/tty.usbmodem",
            "COM3",
            "COM4",
            "COM5",
            "COM6",
        ]

        for candidate in candidates:
            try:
                port = serial.Serial(candidate, timeout=0.1)
                port.close()
                return candidate
            except (serial.SerialException, OSError):
                continue

        raise RuntimeError(
            "Could not auto-detect an ESP32 serial port. Set --serial-port or "
            "EYETRAX_SERIAL_PORT to the correct device."
        )

    def _connect(self) -> None:
        if self._serial is not None and self._serial.is_open:
            return

        self._serial = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            timeout=self.timeout,
        )
        time.sleep(0.2)

    def update(self, x: Optional[float], y: Optional[float]) -> None:
        if self._serial is None or not self._serial.is_open:
            self._connect()

        if x is None or y is None:
            payload = "-1,-1\n"
        else:
            payload = f"{float(x):.2f},{float(y):.2f}\n"

        self._serial.write(payload.encode("utf-8"))
        self._serial.flush()

    def close(self) -> None:
        if self._serial is not None and self._serial.is_open:
            self._serial.close()
            self._serial = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
