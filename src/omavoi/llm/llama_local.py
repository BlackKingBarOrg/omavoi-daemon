"""A llama.cpp server that omavoi starts and owns.

The same arrangement as the speech engine: pick a model from the catalogue,
it downloads, and the daemon runs the server. Nothing to install beyond
`llama-cpp`, which reuses the ggml backends whisper.cpp already brought in.

The server is started lazily, on the first take that actually needs it. A
mode with no LLM step should cost no VRAM, and on a 16 GB card the speech
model and an 8B are already most of the budget.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import socket
import subprocess
import time
from typing import Any

from .. import config, gpu, i18n, models, secrets
from ..childlog import ChildLog
from .base import LlmResult

log = logging.getLogger(__name__)

_BINARIES = ("llama-server", "llama.cpp-server", "llamacpp-server")
_FENCE = re.compile(r"</?transcript>")


def find_server() -> str | None:
    for name in _BINARIES:
        found = shutil.which(name)
        if found:
            return found
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LlamaLocalBackend:
    name = "llama-local"

    def __init__(self, name: str, cfg: dict[str, Any]) -> None:
        self.name = name
        self.backend = "llama-local"
        self.model_key = str(cfg.get("model", "") or "llm:qwen3-8b")
        self.binary = str(cfg.get("binary", "") or "")
        self.port = int(cfg.get("port", 0) or 0)
        self.gpu_layers = int(cfg.get("n_gpu_layers", 99))
        # [gpu] device, which the registry hands every local entry: one card
        # for all the engines, not a setting of each.
        self.device = str(cfg.get("device", "") or "")
        self.ctx_size = int(cfg.get("ctx_size", 4096))
        self.threads = int(cfg.get("threads", 0) or 0)
        self.startup_timeout = float(cfg.get("startup_timeout", 180.0))
        self.timeout = float(cfg.get("timeout", 60.0))
        self.max_tokens = int(cfg.get("max_tokens", 1024))
        self.temperature = float(cfg.get("temperature", 0.2))
        # Reasoning models think before answering, and a rewrite prompt gives
        # them nothing worth thinking about. Left on, Qwen3 spends the whole
        # token budget on a chain of thought and returns an empty string —
        # which reads downstream as a failed step and silently keeps the
        # untouched text. Off unless someone deliberately wants it.
        self.thinking = bool(cfg.get("thinking", False))

        self._proc: subprocess.Popen[bytes] | None = None
        self._log: ChildLog | None = None
        self._client: Any = None
        self._url = ""
        self._fail = ""
        # What _fail happened with, so installing the binary or downloading the
        # weights re-arms the attempt instead of being remembered as broken.
        self._fail_key: tuple[str, str] = ("", "")

    # -- lifecycle ---------------------------------------------------------

    def state(self) -> dict[str, Any]:
        live = self._proc is not None and self._proc.poll() is None
        return {
            "name": self.name,
            "backend": self.backend,
            "engine": "llama.cpp",
            "model": self.model_key,
            "remote": False,
            # This server is started on the first take that names it, so cold
            # is the normal state and not a fault. `_fail` is the fault.
            "live": live,
            "url": self._url if live else "",
            "pid": self._proc.pid if live else 0,
            # Asked, not remembered: the preconditions are no longer cached, so
            # reading _fail here would have reported a model as fine while
            # every take fell through on a missing binary.
            "problem": self.why_not(),
        }

    def describe(self) -> str:
        st = self.state()
        state = "running" if st["live"] else "not started"
        return f"{self.name}: llama.cpp {st['model']} ({state})"

    def why_not(self) -> str:
        """Why a take would fall through right now, without starting anything."""
        if self._proc is not None and self._proc.poll() is None:
            return ""
        if not (self.binary or find_server()):
            return ("llama-server is not installed. "
                    "On Arch/Omarchy: sudo pacman -S --needed llama-cpp")
        if models.local_path(self.model_key) is None:
            return (f"{self.model_key} is not downloaded. "
                    f"Run: omavoi model pull {self.model_key}")
        return self._fail

    def _ensure(self) -> str:
        """Start the server if it is not up. Returns an error string, or ""."""
        if self._proc is not None and self._proc.poll() is None:
            return ""
        # The two things the user fixes from outside are checked fresh every
        # time, never cached: installing llama-cpp and downloading the weights
        # both leave the config untouched, so nothing drops this object and a
        # remembered "not downloaded" outlived the download — every later take
        # fell through without looking at the disk again.
        binary = self.binary or find_server()
        if not binary:
            return ("llama-server is not installed. "
                    "On Arch/Omarchy: sudo pacman -S --needed llama-cpp")

        path = models.local_path(self.model_key)
        if path is None:
            return (f"{self.model_key} is not downloaded. "
                    f"Run: omavoi model pull {self.model_key}")

        # A server that failed to start is worth remembering — respawning a
        # broken one on every take is its own problem — but only for the
        # binary and weights it failed with. Either changing re-arms it.
        if self._fail and self._fail_key == (binary, str(path)):
            return self._fail
        self._fail = ""

        # Check before spawning rather than letting llama.cpp discover it.
        # Its own failure is a multi-screen assertion, and by the time it
        # arrives the take has already fallen through with nothing to show
        # for it. Refusing here is a sentence the user can act on.
        #
        # Not cached in _fail: VRAM is shared with the desktop, so closing a
        # game should be enough to make the next take work.
        spec = models.spec(self.model_key)
        weights_mb = spec.size_mb if spec else int(path.stat().st_size / (1024 * 1024))
        check = gpu.fits(weights_mb, self.ctx_size, self.gpu_layers, device=self.device)
        if not check["fits"]:
            return gpu.explain_shortfall(check, self.model_key)

        import httpx

        port = self.port or _free_port()
        argv = [
            binary, "--model", str(path),
            "--host", "127.0.0.1", "--port", str(port),
            "--ctx-size", str(self.ctx_size),
            "--n-gpu-layers", str(self.gpu_layers),
            "--alias", self.model_key,
        ]
        if self.threads:
            argv += ["--threads", str(self.threads)]
        card = gpu.placement(self.device) if self.gpu_layers > 0 else None
        if card is not None:
            argv += ["--device", card.ggml]

        log.info("starting llama-server: %s", " ".join(argv))
        self._proc = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ)
        )
        # Same trap as whisper.cpp: an unread pipe fills and the server
        # blocks in write() while still listening. See omavoi.childlog.
        self._log = ChildLog(self._proc)
        self._url = f"http://127.0.0.1:{port}"
        self._client = httpx.Client(timeout=self.timeout)

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                out = self._log.text() if self._log is not None else b""
                self._fail = "llama-server exited on startup:\n" + _explain(out)
                self._fail_key = (binary, str(path))
                return self._fail
            try:
                r = self._client.get(f"{self._url}/health", timeout=1.0)
                if r.status_code == 200:
                    log.info("llama-server ready at %s", self._url)
                    return ""
            except Exception:
                time.sleep(0.4)
        self._fail = f"llama-server was not ready within {self.startup_timeout:.0f}s"
        self._fail_key = (binary, str(path))
        return self._fail

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)

    # -- inference ---------------------------------------------------------

    def complete(self, system: str, text: str, *, timeout: float = 0.0) -> LlmResult:
        started = time.monotonic()
        problem = self._ensure()
        if problem:
            return LlmResult("", self.model_key, self.backend,
                             time.monotonic() - started, error=problem)

        messages, fenced = _messages(system, text)

        try:
            response = self._client.post(
                f"{self._url}/v1/chat/completions",
                json={"model": self.model_key, "messages": messages,
                      "max_tokens": self.max_tokens, "temperature": self.temperature,
                      "stream": False,
                      # Ignored by models that have no thinking mode.
                      "chat_template_kwargs": {"enable_thinking": self.thinking}},
                timeout=timeout or self.timeout,
            )
            if response.status_code >= 400:
                return LlmResult("", self.model_key, self.backend,
                                 time.monotonic() - started,
                                 # No key on a local server, but the body
                                 # is stored either way and the shapes cost
                                 # nothing to check for.
                                 error=f"HTTP {response.status_code}: "
                                       + secrets.scrub(response.text[:160]))
            payload = response.json()
            # `content` is null on more endpoints than it looks: a reasoning
            # model that puts its answer in reasoning_content, a response cut
            # off by max_tokens, a refusal, a tool call. `str(None)` is the
            # four-character string "None", which is non-empty, so LlmResult
            # called it ok and the pipeline typed the word None into whatever
            # window was in front. A non-string content is no content.
            raw = (payload.get("choices") or [{}])[0].get("message", {}).get("content")
            content = raw.strip() if isinstance(raw, str) else ""
            if fenced:
                content = _unfence(content)
            if not content:
                finish = (payload.get("choices") or [{}])[0].get("finish_reason", "")
                why = ("the model used its whole token budget without answering"
                       if finish == "length" else f"empty response ({finish or 'no reason'})")
                return LlmResult("", self.model_key, self.backend,
                                 time.monotonic() - started, error=why)
            return LlmResult(content, self.model_key, self.backend,
                             time.monotonic() - started)
        except Exception as exc:
            return LlmResult("", self.model_key, self.backend, time.monotonic() - started,
                             error=f"{type(exc).__name__}: {exc}")


def _messages(system: str, text: str) -> tuple[list[dict[str, str]], bool]:
    """The chat one step sends, and whether the transcript went in fenced.

    Only the shipped prompt is fenced: its wording is known, the note that
    goes with it is translated beside it (i18n.TRANSCRIPT_NOTE), and it is
    what a fresh install runs. A prompt somebody wrote — a translation step,
    say — goes out exactly as written, because the note's "edit them like any
    other sentence" would contradict it.
    """
    lang = config.default_step_prompt_language(system)
    if lang is not None:
        note = i18n.t(i18n.TRANSCRIPT_NOTE, lang)
        return [{"role": "system", "content": system.rstrip() + "\n" + note},
                {"role": "user", "content": f"<transcript>{text}</transcript>"}], True
    messages = []
    if system.strip():
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": text})
    return messages, False


def _unfence(content: str) -> str:
    """The reply without the fence, which a model may hand back around it.

    qwen3-8b did, on three of 24 dictations, and whatever comes back is typed.
    """
    return _FENCE.sub("", content).strip()


def _explain(output: bytes) -> str:
    """The line that matters out of llama.cpp's startup noise."""
    lines = [line for line in output.decode("utf-8", "replace").splitlines()
             if line.strip()]
    for line in lines:
        low = line.lower()
        if "failed to fit" in low or ("out of" in low and "memory" in low):
            return (line + "\n  Not enough free VRAM. Either something else is holding "
                    "it — a second llama-server, or the speech model — or the weights "
                    "are too big. Lower llm.<name>.n_gpu_layers, or pick a smaller model.")
        if "error" in low or "failed" in low:
            return line
    return "\n".join(lines[-6:])
