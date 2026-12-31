"""In a terminal the paste keystroke is CTRL+SHIFT+V, not CTRL+V.

A terminal does not treat CTRL+V as paste: it hands the program a bare ^V,
and the program has to read the clipboard itself. Claude Code does; OpenCode's
TUI came up empty, so a take "landed" and nothing appeared. The terminal's own
paste shortcut arrives as a bracketed paste, which every TUI accepts. The key
follows the window, like the chat window's newline key, so the default mode
does not have to know it is in a terminal -- and a mode's paste_key still wins.
"""
from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace

import pytest

from omavoi import config
from omavoi import inject as inject_mod
from omavoi.inject import Injector


@pytest.fixture
def sent(monkeypatch):
    keys: list[str] = []
    monkeypatch.setattr(subprocess, "run",
                        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, b"", b""))
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(inject_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(Injector, "_send_paste",
                        staticmethod(lambda combo, method="shortcut": keys.append(combo)))
    return keys


def _win(cls: str):
    return SimpleNamespace(cls=cls, xwayland=False, title="", app_id=cls)


def _injector() -> Injector:
    cfg = config.defaults()
    cfg["inject"]["restore_clipboard_after"] = 0
    return Injector(cfg)


@pytest.mark.parametrize("cls", ["com.mitchellh.ghostty", "Alacritty", "kitty",
                                 "foot", "org.wezfurlong.wezterm"])
def test_terminal_gets_ctrl_shift_v(sent, cls):
    _injector().inject("你好", _win(cls), {"inject": "clipboard"})
    assert sent == ["CTRL+SHIFT+V"]


def test_other_windows_keep_ctrl_v(sent):
    _injector().inject("你好", _win("google-chrome"), {"inject": "clipboard"})
    assert sent == ["CTRL+V"]


def test_mode_paste_key_beats_the_terminal_default(sent):
    _injector().inject("hi", _win("com.mitchellh.ghostty"),
                       {"inject": "clipboard", "paste_key": "SHIFT+INSERT"})
    assert sent == ["SHIFT+INSERT"]
