"""The microphone the config names is the one the ring capture is on.

RingCapture reads [audio] once, in its constructor, and reload() rebuilt
everything except it: a device picked in the console was written, logged as
reloaded and shown by `config show`, and the stream stayed on the old source
until the daemon was restarted -- every take dropped as empty meanwhile. The
same bug _rebind_hotkey was written for, one setting over.

As in test_speech_switch, no Daemon is built here: one is made without
__init__ and given only what switching the capture touches.
"""
from __future__ import annotations

import inspect
import threading

from omavoi import audio as audio_mod
from omavoi import config
from omavoi import daemon as daemon_mod

ONBOARD = "alsa_input.pci-0000_73_00.6.analog-stereo"
HEADSET = "alsa_input.usb-Generic_AB13X_USB_Audio-00.mono-fallback"


class FakeCapture(audio_mod.RingCapture):
    """The real constructor and settings; no pw-record."""

    def __init__(self, cfg, log, *, fails=False):
        super().__init__(cfg)
        self.log, self.fails = log, fails

    def start(self):
        self.log.append(("start", self.target))
        if self.fails:
            raise audio_mod.AudioUnavailable("no audio arrived within 5s")

    def stop(self):
        self.log.append(("stop", self.target))


def _daemon(home, monkeypatch, target=ONBOARD):
    monkeypatch.setattr(daemon_mod.notify, "send", lambda *a, **k: None)
    cfg = config.defaults()
    cfg["audio"]["target"] = target
    log: list = []
    d = object.__new__(daemon_mod.Daemon)
    d.cfg = cfg
    d.audio = FakeCapture(cfg, log)
    d.state_file = home / "state-file"
    d._state = daemon_mod.IDLE
    d._mode_hint = "default"
    d._ticker = None
    d._subs, d._subs_lock = [], threading.Lock()
    d._lock = threading.Lock()
    d._audio_failed = None
    d._audio_pending = False
    d._audio_lock = threading.Lock()
    return d, log


def _build_with(monkeypatch, log, **kw):
    built = []

    class Built(FakeCapture):
        def __init__(self, cfg):
            super().__init__(cfg, log, **kw)
            built.append(self)

    monkeypatch.setattr(daemon_mod, "RingCapture", Built)
    return built


def test_a_new_microphone_is_started_before_the_old_one_is_stopped(home, monkeypatch):
    d, log = _daemon(home, monkeypatch)
    built = _build_with(monkeypatch, log)
    d.cfg["audio"]["target"] = HEADSET
    assert d._apply_audio() == ""
    assert log == [("start", HEADSET), ("stop", ONBOARD)]
    assert d.audio is built[0] and d.audio.target == HEADSET
    assert d._state == daemon_mod.IDLE


def test_nothing_changed_means_no_new_capture(home, monkeypatch):
    d, log = _daemon(home, monkeypatch)
    built = _build_with(monkeypatch, log)
    assert d._apply_audio() == ""
    assert built == [] and log == []


def test_a_setting_the_pipeline_reads_does_not_restart_the_capture(home, monkeypatch):
    d, log = _daemon(home, monkeypatch)
    built = _build_with(monkeypatch, log)
    d.cfg["audio"]["warn_rms_dbfs"] = -30.0
    d.cfg["audio"]["min_seconds"] = 0.5
    assert d._apply_audio() == ""
    assert built == [] and log == []


def test_a_setting_that_sizes_the_ring_does(home, monkeypatch):
    """The other four constructor-only keys have the same bug as the device."""
    d, log = _daemon(home, monkeypatch)
    built = _build_with(monkeypatch, log)
    d.cfg["audio"]["preroll_seconds"] = 1.0
    assert d._apply_audio() == ""
    assert d.audio is built[0] and d.audio.preroll == 1.0
    assert log == [("start", ONBOARD), ("stop", ONBOARD)]


def test_a_device_with_no_audio_leaves_the_old_one_working(home, monkeypatch):
    d, log = _daemon(home, monkeypatch)
    old = d.audio
    built = _build_with(monkeypatch, log, fails=True)
    d.cfg["audio"]["target"] = HEADSET
    error = d._apply_audio()
    assert HEADSET in error and "no audio" in error
    assert d.audio is old
    # The one that failed is cleaned up; the one in use is not touched.
    assert log == [("start", HEADSET), ("stop", HEADSET)]
    assert d._state == daemon_mod.IDLE
    # Tried once per change, not on every reload after it.
    assert d._apply_audio() == ""
    assert len(built) == 1


def test_the_default_source_is_named_as_such_in_the_error(home, monkeypatch):
    d, log = _daemon(home, monkeypatch)
    _build_with(monkeypatch, log, fails=True)
    d.cfg["audio"]["target"] = ""
    assert d._apply_audio().startswith("the default source:")


def test_a_switch_during_a_take_waits_for_it(home, monkeypatch):
    d, log = _daemon(home, monkeypatch)
    built = _build_with(monkeypatch, log)
    d._state = daemon_mod.RECORDING
    d.cfg["audio"]["target"] = HEADSET
    assert d._apply_audio() == ""
    assert built == [] and d._audio_pending is True
    d._state = daemon_mod.IDLE
    assert d._apply_audio() == ""
    assert d.audio is built[0] and d._audio_pending is False


def test_a_take_that_begins_while_the_new_stream_starts_wins(home, monkeypatch):
    """The mark is a position in the old ring, so the old ring stays."""
    d, log = _daemon(home, monkeypatch)
    old = d.audio

    class Racing(FakeCapture):
        def __init__(self, cfg):
            super().__init__(cfg, log)

        def start(self):
            super().start()
            d._state = daemon_mod.RECORDING  # the key went down meanwhile

    monkeypatch.setattr(daemon_mod, "RingCapture", Racing)
    d.cfg["audio"]["target"] = HEADSET
    assert d._apply_audio() == ""
    assert d.audio is old and d._audio_pending is True
    assert log == [("start", HEADSET), ("stop", HEADSET)]


def test_reload_and_the_end_of_a_take_both_apply_it():
    """reload() has to call it, and _process has to run the one it deferred,
    or the setting takes effect at the next restart -- which is the bug."""
    reload_src = inspect.getsource(daemon_mod.Daemon.reload)
    assert "self._apply_audio()" in reload_src
    assert '"audio_error": audio_error' in reload_src, (
        "a microphone that would not start has to reach `omavoi reload`")
    process_src = inspect.getsource(daemon_mod.Daemon._process)
    assert "self._audio_pending" in process_src and "self._apply_audio()" in process_src


def test_status_reports_the_device_the_stream_is_on():
    """`omavoi status` read the file for everything else that said the new
    device was in use; the live target is what tells them apart."""
    status_src = inspect.getsource(daemon_mod.Daemon.status)
    assert '"target": self.audio.target' in status_src
    assert '"configured_target"' in status_src
