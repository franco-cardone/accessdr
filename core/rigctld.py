"""core/rigctld.py — Hamlib ``rigctld``-compatible TCP CAT control server.

Lets external amateur-radio and satellite applications (WSJT-X, FLDIGI,
JS8Call, Dire Wolf, Gpredict, ``rigctl``, etc.) read and control AccessDR's
frequency, modulation, passband, VFO A/B, Split, TX frequency, signal
strength, and PTT status over TCP (default ``127.0.0.1:4532``).

Pure Python stdlib (no wx).  All state-mutating callbacks are supplied by the
caller (e.g. marshalled to the wx UI thread by ``MainWindow``).
"""

from __future__ import annotations

import logging
import socket
import threading
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

logger = logging.getLogger(__name__)

# AccessDR mode <-> Hamlib rigctld mode token
_ACCESSDR_TO_HAMLIB = {
    "WFM": "WFM",
    "NFM": "FM",
    "AM":  "AM",
    "USB": "USB",
    "LSB": "LSB",
    "CW":  "CW",
    "DSB": "AM",
}

_HAMLIB_TO_ACCESSDR = {
    "WFM":    "WFM",
    "FM":     "NFM",
    "FMN":    "NFM",
    "PKTFM":  "NFM",
    "AM":     "AM",
    "SAM":    "AM",
    "AMS":    "AM",
    "USB":    "USB",
    "PKTUSB": "USB",
    "LSB":    "LSB",
    "PKTLSB": "LSB",
    "CW":     "CW",
    "CWR":    "CW",
    "DSB":    "DSB",
}


@dataclass
class RigctldCallbacks:
    """Adapter connecting the rigctld protocol to AccessDR's live radio state."""
    get_freq: Callable[[], int]
    set_freq: Callable[[int], None]
    get_mode: Callable[[], Tuple[str, int]]            # (accessdr_mode, bw_hz)
    set_mode: Callable[[str, int], None]
    get_vfo: Callable[[], str] = lambda: "VFOA"
    set_vfo: Optional[Callable[[str], None]] = None
    get_split: Callable[[], Tuple[bool, str]] = lambda: (False, "VFOB")
    set_split: Optional[Callable[[bool, str], None]] = None
    get_split_freq: Optional[Callable[[], int]] = None
    set_split_freq: Optional[Callable[[int], None]] = None
    get_ptt: Callable[[], int] = lambda: 0
    set_ptt: Optional[Callable[[int], bool]] = None    # returns True if accepted
    get_strength_db: Callable[[], float] = lambda: -100.0


class RigctldServer:
    """Lightweight multithreaded Hamlib ``rigctld`` protocol TCP server."""

    def __init__(
        self,
        callbacks: RigctldCallbacks,
        host: str = "127.0.0.1",
        port: int = 4532,
    ) -> None:
        self._cb = callbacks
        self._host = host
        self._requested_port = int(port)
        self._bound_port: int = 0
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._bound_port or self._requested_port

    def start(self, host: Optional[str] = None, port: Optional[int] = None) -> bool:
        with self._lock:
            if self._running:
                return True
            if host is not None:
                self._host = host
            if port is not None:
                self._requested_port = int(port)
            try:
                srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind((self._host, self._requested_port))
                srv.listen(8)
                srv.settimeout(0.3)
                self._bound_port = int(srv.getsockname()[1])
                self._sock = srv
                self._running = True
            except OSError as exc:
                logger.error("Could not start rigctld on %s:%d: %s", self._host, self._requested_port, exc)
                try:
                    srv.close()
                except Exception:  # noqa: BLE001
                    pass
                return False

            self._thread = threading.Thread(
                target=self._accept_loop, daemon=True, name="RigctldServer"
            )
            self._thread.start()
            logger.info("rigctld CAT server listening on %s:%d", self._host, self._bound_port)
            return True

    def stop(self) -> None:
        with self._lock:
            self._running = False
            srv = self._sock
            self._sock = None
            thread = self._thread
            self._thread = None
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        if thread is not None:
            thread.join(timeout=2.0)

    def _accept_loop(self) -> None:
        while self._running:
            srv = self._sock
            if srv is None:
                break
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(
                target=self._handle_client,
                args=(conn, addr),
                daemon=True,
                name="RigctldClient",
            )
            t.start()

    def _handle_client(self, conn: socket.socket, _addr) -> None:
        conn.settimeout(1.0)
        buf = b""
        try:
            while self._running:
                try:
                    data = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    reply, should_close = self.handle_command(line)
                    if reply:
                        conn.sendall(reply.encode("utf-8"))
                    if should_close:
                        return
        finally:
            try:
                conn.close()
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Protocol command handler (directly testable without sockets)
    # ------------------------------------------------------------------

    def handle_command(self, line: str) -> Tuple[str, bool]:
        """Process one rigctld command line; return ``(response_text, close_conn)``."""
        extended = False
        if line.startswith("+"):
            extended = True
            line = line[1:].strip()
        if not line:
            return ("", False)

        parts = line.split()
        cmd = parts[0]
        args = parts[1:]

        def _ok(values: Optional[list[str]] = None) -> Tuple[str, bool]:
            vals = values or []
            if extended:
                body = "\n".join(vals) + ("\n" if vals else "")
                return (f"{cmd}:\n{body}RPRT 0\n", False)
            if vals:
                return ("\n".join(vals) + "\n", False)
            return ("RPRT 0\n", False)

        def _err(code: int = -1) -> Tuple[str, bool]:
            if extended:
                return (f"{cmd}:\nRPRT {code}\n", False)
            return (f"RPRT {code}\n", False)

        # Quit
        if cmd in ("q", "Q", "\\quit"):
            return ("", True)

        # Frequency
        if cmd in ("f", "\\get_freq"):
            return _ok([str(int(self._cb.get_freq()))])

        if cmd in ("F", "\\set_freq"):
            if not args:
                return _err(-1)
            try:
                hz = int(round(float(args[0])))
                if hz <= 0:
                    return _err(-1)
                self._cb.set_freq(hz)
                return _ok()
            except (ValueError, TypeError):
                return _err(-1)

        # Mode & passband
        if cmd in ("m", "\\get_mode"):
            mode, bw = self._cb.get_mode()
            hl_mode = _ACCESSDR_TO_HAMLIB.get(mode, "FM")
            return _ok([hl_mode, str(int(bw))])

        if cmd in ("M", "\\set_mode"):
            if not args:
                return _err(-1)
            hl_mode = args[0].upper()
            mapped = _HAMLIB_TO_ACCESSDR.get(hl_mode)
            if mapped is None:
                return _err(-1)
            bw = 0
            if len(args) >= 2:
                try:
                    bw = max(0, int(round(float(args[1]))))
                except ValueError:
                    return _err(-1)
            self._cb.set_mode(mapped, bw)
            return _ok()

        # VFO A / B
        if cmd in ("v", "\\get_vfo"):
            return _ok([self._cb.get_vfo()])

        if cmd in ("V", "\\set_vfo"):
            if not args or self._cb.set_vfo is None:
                return _err(-1)
            target = args[0].upper()
            if target not in ("VFOA", "VFOB", "A", "B"):
                return _err(-1)
            self._cb.set_vfo("VFOB" if target.endswith("B") else "VFOA")
            return _ok()

        # Split VFO
        if cmd in ("s", "\\get_split_vfo"):
            is_split, tx_vfo = self._cb.get_split()
            return _ok(["1" if is_split else "0", tx_vfo])

        if cmd in ("S", "\\set_split_vfo"):
            if len(args) < 1 or self._cb.set_split is None:
                return _err(-1)
            enabled = args[0] not in ("0", "false", "False")
            tx_vfo = args[1].upper() if len(args) >= 2 else "VFOB"
            self._cb.set_split(enabled, tx_vfo)
            return _ok()

        # Split / TX frequency
        if cmd in ("i", "\\get_split_freq"):
            if self._cb.get_split_freq is not None:
                return _ok([str(int(self._cb.get_split_freq()))])
            return _ok([str(int(self._cb.get_freq()))])

        if cmd in ("I", "\\set_split_freq"):
            if not args or self._cb.set_split_freq is None:
                return _err(-1)
            try:
                hz = int(round(float(args[0])))
                if hz <= 0:
                    return _err(-1)
                self._cb.set_split_freq(hz)
                return _ok()
            except ValueError:
                return _err(-1)

        # PTT (RX-only in Phase 2 unless TX callback accepts)
        if cmd in ("t", "\\get_ptt"):
            return _ok([str(int(self._cb.get_ptt()))])

        if cmd in ("T", "\\set_ptt"):
            if not args:
                return _err(-1)
            try:
                val = int(args[0])
            except ValueError:
                return _err(-1)
            if self._cb.set_ptt is not None and self._cb.set_ptt(val):
                return _ok()
            if val == 0:
                return _ok()
            return _err(-11)  # RIG_ENAVAIL: TX not enabled

        # Signal level
        if cmd in ("l", "\\get_level"):
            if args and args[0].upper() == "STRENGTH":
                # Hamlib reports S-meter relative to S9 (~ -73 dBm / ~ -30 dBFS nominal)
                db = float(self._cb.get_strength_db())
                rel = int(round(db + 30.0))
                return _ok([str(rel)])
            return _err(-1)

        # Hamlib handshake helpers expected by WSJT-X / Gpredict
        if cmd == "\\chk_vfo":
            return _ok(["0"])

        if cmd == "\\dump_state":
            # Minimal valid Hamlib dump_state response (protocol v0)
            lines = [
                "0",                        # protocol version
                "2",                        # rig model (NET rigctl)
                "2",                        # ITU region
                "100000.000000 6000000000.000000 0x1ff -1 -1 0x3 0x0",  # RX range
                "0 0 0 0 0 0 0",            # end RX ranges
                "0 0 0 0 0 0 0",            # end TX ranges
                "0x1ff 1",                  # tuning steps
                "0 0",                      # end tuning steps
                "0x1ff 2400",               # filters
                "0 0",                      # end filters
                "0",                        # max rit
                "0",                        # max xit
                "0",                        # max ifshift
                "0",                        # announces
                "0",                        # preamp
                "0",                        # attenuator
                "0x0",                      # has get func
                "0x0",                      # has set func
                "0x40000000",               # has get level (STRENGTH)
                "0x0",                      # has set level
                "0x0",                      # has get parm
                "0x0",                      # has set parm
            ]
            return _ok(lines)

        return _err(-4)  # RIG_ENIMPL
