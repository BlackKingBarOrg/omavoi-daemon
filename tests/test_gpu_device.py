"""`[gpu] device`: one card for every local engine, on a machine with two.

Without it nothing chose. whisper.cpp took ggml's first card, llama.cpp split
each model across all of them, and the Models tab read nvidia-smi's GPU 0 --
three answers to "which card", none of them asked for. The parts worth
testing are the ones that would let the setting look applied while it is
not: a name that resolves to the wrong place, an engine started without it,
a reload that leaves a running server where it was, and a memory bar read
off the other card.

No test here needs a GPU: the listing is text, and the engines are stopped
at the moment they would have been spawned.
"""
from __future__ import annotations

import pytest

from omavoi import config, gpu

LISTING = """\
Available devices:
  Vulkan0: AMD Radeon RX 9070 XT (RADV GFX1201) (16304 MiB, 15912 MiB free)
  Vulkan1: NVIDIA GeForce RTX 5070 Ti (16303 MiB, 6599 MiB free)
"""

AMD = "AMD Radeon RX 9070 XT (RADV GFX1201)"
NVIDIA = "NVIDIA GeForce RTX 5070 Ti"


@pytest.fixture
def two_cards(monkeypatch):
    cards = gpu.parse_devices(LISTING)
    monkeypatch.setattr(gpu, "devices", lambda **kw: cards)
    return cards


# -- the listing --------------------------------------------------------------


def test_a_listing_parses_into_the_two_spellings_the_engines_take():
    amd, nvidia = gpu.parse_devices(LISTING)
    assert (amd.ggml, amd.index, amd.name) == ("Vulkan0", 0, AMD)
    assert (nvidia.ggml, nvidia.index, nvidia.name) == ("Vulkan1", 1, NVIDIA)
    assert (nvidia.total_mb, nvidia.free_mb) == (16303, 6599)


def test_parentheses_in_a_name_stay_in_the_name():
    """RADV puts its own in; only the last pair is the memory."""
    assert gpu.parse_devices(LISTING)[0].name.endswith("(RADV GFX1201)")


def test_two_identical_cards_get_two_names():
    """The config stores a name, so two cards with one name would be one card."""
    cards = gpu.parse_devices(
        "  Vulkan0: NVIDIA GeForce RTX 4090 (24564 MiB, 24000 MiB free)\n"
        "  Vulkan1: NVIDIA GeForce RTX 4090 (24564 MiB, 20000 MiB free)\n")
    assert [c.name for c in cards] == ["NVIDIA GeForce RTX 4090",
                                       "NVIDIA GeForce RTX 4090 #2"]
    assert [c.ggml for c in cards] == ["Vulkan0", "Vulkan1"]


def test_an_accelerator_is_not_a_card_and_does_not_shift_the_index():
    """whisper-server counts only cards. BLAS left in would make index 1 mean
    the first card for whisper.cpp and the second for us."""
    cards = gpu.parse_devices(
        "  BLAS: OpenBLAS (0 MiB, 0 MiB free)\n"
        "  Vulkan0: AMD Radeon RX 9070 XT (RADV GFX1201) (16304 MiB, 15912 MiB free)\n")
    assert [(c.ggml, c.index) for c in cards] == [("Vulkan0", 0)]


def test_anything_else_in_the_output_is_ignored():
    assert gpu.parse_devices("") == []
    assert gpu.parse_devices("Available devices:\nggml_vulkan: Found 1 Vulkan devices:\n") == []


def test_no_llama_server_is_no_cards_rather_than_an_error(monkeypatch):
    from omavoi.llm import llama_local

    monkeypatch.setattr(llama_local, "find_server", lambda: None)
    assert gpu.devices(fresh=True) == []


def test_find_is_by_name_and_a_missing_name_is_none(two_cards):
    assert gpu.find(NVIDIA).ggml == "Vulkan1"
    assert gpu.find("Intel Arc A770") is None
    assert gpu.find("") is None


def test_the_setting_is_read_from_its_own_section():
    assert gpu.wanted(config.defaults()) == ""
    assert gpu.wanted({"gpu": {"device": f"  {AMD} "}}) == AMD
    assert gpu.wanted({}) == ""


# -- memory -------------------------------------------------------------------


def test_the_bar_reads_the_named_card_and_not_gpu_zero(two_cards, monkeypatch):
    monkeypatch.setattr(gpu, "_nvidia_vram", lambda: pytest.fail("read nvidia-smi's GPU 0"))
    info = gpu.vram(device=AMD)
    assert info["name"] == AMD
    assert (info["total_mb"], info["free_mb"], info["used_mb"]) == (16304, 15912, 392)
    assert info["per_process"] == "drm", "nvidia-smi cannot say who holds an AMD card"


def test_an_nvidia_card_is_attributed_by_nvidia_smi(two_cards, monkeypatch):
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/" + name)
    assert gpu.vram(device=NVIDIA)["per_process"] == "nvidia-smi"


def test_a_name_that_is_not_here_reads_what_the_engines_are_on(two_cards, monkeypatch):
    """They fall back to their own choice, so the bar does too."""
    fallback = {"name": "GPU 0", "used_mb": 1, "total_mb": 2, "free_mb": 1}
    monkeypatch.setattr(gpu, "_nvidia_vram", lambda: fallback)
    monkeypatch.setattr(gpu, "_vram_cache", None)
    assert gpu.vram(device="a card that was taken out") == fallback


def test_a_refusal_on_an_amd_card_does_not_name_nvidia_processes(two_cards, monkeypatch):
    monkeypatch.setattr(gpu, "holders", lambda limit=3: pytest.fail("asked nvidia-smi"))
    out = gpu.fits(20000, device=AMD)
    assert out["fits"] is False and out["known"] is True
    assert out["holders"] == []
    assert gpu.fits_chain([{"key": "llm:x", "weights_mb": 20000}], set(),
                          device=AMD)["holders"] == []


def test_the_fit_gate_asks_about_the_named_card(two_cards):
    """8 GB fits the AMD card's 15.9 free and not the NVIDIA card's 6.6."""
    assert gpu.fits(8000, device=AMD)["fits"] is True
    assert gpu.fits(8000, device=NVIDIA)["fits"] is False


def _fdinfo(tmp_path, monkeypatch, pid, *blocks):
    d = tmp_path / str(pid) / "fdinfo"
    d.mkdir(parents=True)
    for n, block in enumerate(blocks):
        (d / str(n)).write_text(block)
    monkeypatch.setattr(gpu, "_PROC", str(tmp_path))


def test_on_a_card_with_its_own_memory_only_vram_counts(tmp_path, monkeypatch):
    """GTT is system RAM the driver mapped; on the card's bar it is not the card's."""
    _fdinfo(tmp_path, monkeypatch, 42,
            "drm-driver:\tamdgpu\ndrm-client-id:\t7\n"
            "drm-total-vram:\t2097152 KiB\ndrm-total-gtt:\t1048576 KiB\n"
            "drm-total-cpu:\t0\n")
    assert gpu._drm_regions(42) == {"vram": 2097152, "gtt": 1048576}
    assert gpu.pid_mb({42}, "drm") == {42: 2048}


def test_a_numbered_vram_region_counts_too(tmp_path, monkeypatch):
    """xe calls it vram0."""
    _fdinfo(tmp_path, monkeypatch, 42,
            "drm-driver:\txe\ndrm-client-id:\t3\n"
            "drm-total-vram0:\t1 GiB\ndrm-total-system:\t512 MiB\n")
    assert gpu.pid_mb({42}, "drm") == {42: 1024}


def test_a_process_with_no_vram_region_is_counted_as_shared_memory(tmp_path, monkeypatch):
    _fdinfo(tmp_path, monkeypatch, 42,
            "drm-driver:\txe\ndrm-client-id:\t3\ndrm-total-system:\t512 MiB\n")
    monkeypatch.setattr(gpu, "_rss_mb", lambda pid: 100)
    assert gpu.pid_mb({42}, "drm") == {42: 612}


def test_the_bar_on_an_amd_card_splits_by_fdinfo(monkeypatch):
    monkeypatch.setattr(gpu, "usage_by_pid", lambda: pytest.fail("asked nvidia-smi"))
    monkeypatch.setattr(gpu, "_card_mem_mb", lambda pid: {10: 2000, 20: 3000}[pid])
    by = {s["kind"]: s["used_mb"]
          for s in gpu.segments(6000, speech_pid=10, llm_pids={20}, per_process="drm")}
    assert by == {"speech": 2000, "llm": 3000, "other": 1000}


# -- a card in the machine that Vulkan cannot see -------------------------------


def test_an_amd_card_with_no_radv_is_named_with_its_package(monkeypatch):
    """This machine's case: RADV not installed, so the RX 9070 is in the box and
    not in the listing -- and nothing on screen said why."""
    monkeypatch.setattr(gpu, "_bound_cards", lambda: [
        {"driver": "nvidia", "slot": "0000:02:00.0"},
        {"driver": "amdgpu", "slot": "0000:06:00.0"}])
    monkeypatch.setattr(gpu, "_pci_name", lambda slot: "Navi 48")
    listed = gpu.parse_devices("  Vulkan0: NVIDIA GeForce RTX 5070 Ti (16303 MiB, 6599 MiB free)\n")
    assert gpu.unseen(listed) == [{"name": "Navi 48", "driver": "amdgpu",
                                   "package": "vulkan-radeon"}]
    assert gpu.unseen(gpu.parse_devices(LISTING)) == []


def test_the_boot_framebuffer_is_not_a_second_card(monkeypatch):
    monkeypatch.setattr(gpu, "_bound_cards", lambda: [
        {"driver": "simple-framebuffer", "slot": ""},
        {"driver": "amdgpu", "slot": "0000:06:00.0"}])
    assert gpu.several_cards() is False


# -- the engines are started on it ----------------------------------------------


class Spawned(Exception):
    pass


@pytest.fixture
def spawn(monkeypatch):
    """The argv an engine would have started, without starting it."""
    import subprocess

    seen: list[list[str]] = []

    def popen(argv, *a, **k):
        seen.append(list(argv))
        raise Spawned

    monkeypatch.setattr(subprocess, "Popen", popen)
    return seen


def _cfg(device: str = "") -> dict:
    cfg = config.defaults()
    cfg["gpu"]["device"] = device
    return cfg


def test_whisper_is_told_the_cards_place(two_cards, spawn, monkeypatch, tmp_path):
    from omavoi.asr import local_whispercpp

    monkeypatch.setattr(local_whispercpp, "find_server", lambda: "/usr/bin/whisper-server")
    monkeypatch.setattr(local_whispercpp.models, "local_path", lambda key: tmp_path / "m.bin")
    with pytest.raises(Spawned):
        local_whispercpp.WhisperCppBackend(_cfg(NVIDIA)).load()
    argv = spawn[-1]
    assert argv[argv.index("--device") + 1] == "1"


def test_whisper_on_the_cpu_is_told_no_card(two_cards, spawn, monkeypatch, tmp_path):
    from omavoi.asr import local_whispercpp

    monkeypatch.setattr(local_whispercpp, "find_server", lambda: "/usr/bin/whisper-server")
    monkeypatch.setattr(local_whispercpp.models, "local_path", lambda key: tmp_path / "m.bin")
    cfg = _cfg(NVIDIA)
    cfg["speech"]["local_whispercpp"]["gpu"] = False
    with pytest.raises(Spawned):
        local_whispercpp.WhisperCppBackend(cfg).load()
    assert "--device" not in spawn[-1] and "--no-gpu" in spawn[-1]


def test_qwen3_asr_is_told_the_cards_ggml_name(two_cards, spawn, monkeypatch):
    from omavoi.asr import local_llama_asr
    from omavoi.llm import llama_local

    monkeypatch.setattr(llama_local, "find_server", lambda: "/usr/bin/llama-server")
    backend = local_llama_asr.LlamaAsrBackend(_cfg(AMD))
    monkeypatch.setattr(backend, "_weights", lambda key: ("/m.gguf", []))
    with pytest.raises(Spawned):
        backend.load()
    argv = spawn[-1]
    assert argv[argv.index("--device") + 1] == "Vulkan0"


def test_the_ai_rewrite_server_is_told_the_card(home, two_cards, spawn, monkeypatch, tmp_path):
    from omavoi.llm import Registry, llama_local

    weights = tmp_path / "w.gguf"
    weights.write_bytes(b"0")
    monkeypatch.setattr(llama_local, "find_server", lambda: "/usr/bin/llama-server")
    monkeypatch.setattr(llama_local.models, "local_path", lambda key: weights)
    # The AMD card, whose 15.9 GB free fits any local model in the catalogue:
    # the fit gate runs first and would otherwise answer before the spawn.
    backend = Registry(_cfg(AMD)).get("local")
    with pytest.raises(Spawned):
        backend._ensure()
    argv = spawn[-1]
    assert argv[argv.index("--device") + 1] == "Vulkan0"


def test_no_setting_tells_no_engine_anything(two_cards, spawn, monkeypatch):
    """Empty is each engine's own choice, exactly as before the setting."""
    from omavoi.asr import local_llama_asr
    from omavoi.llm import llama_local

    monkeypatch.setattr(llama_local, "find_server", lambda: "/usr/bin/llama-server")
    backend = local_llama_asr.LlamaAsrBackend(_cfg(""))
    monkeypatch.setattr(backend, "_weights", lambda key: ("/m.gguf", []))
    with pytest.raises(Spawned):
        backend.load()
    assert "--device" not in spawn[-1]


def test_a_card_that_is_gone_does_not_stop_dictation(two_cards, spawn, monkeypatch, caplog):
    from omavoi.asr import local_llama_asr
    from omavoi.llm import llama_local

    monkeypatch.setattr(llama_local, "find_server", lambda: "/usr/bin/llama-server")
    backend = local_llama_asr.LlamaAsrBackend(_cfg("Intel Arc A770"))
    monkeypatch.setattr(backend, "_weights", lambda key: ("/m.gguf", []))
    with pytest.raises(Spawned):
        backend.load()
    assert "--device" not in spawn[-1]
    assert "Intel Arc A770" in caplog.text


# -- and moved when it changes ----------------------------------------------------


def test_choosing_another_card_restarts_the_running_ai_rewrite(home):
    from omavoi.llm import Registry

    reg = Registry(_cfg(NVIDIA))
    backend = reg.get("local")
    closed: list[bool] = []
    backend.close = lambda: closed.append(True)

    reg.update(_cfg(NVIDIA))
    assert not closed, "an unchanged card is no reason to drop 5 GB of weights"
    reg.update(_cfg(AMD))
    assert closed, "a server left on the old card is the setting not applying"
    assert reg.get("local").device == AMD


def test_choosing_another_card_leaves_remote_routes_alone(home):
    from omavoi.llm import Registry

    reg = Registry(_cfg(NVIDIA))
    agent = reg.get("agent")
    reg.update(_cfg(AMD))
    assert reg.get("agent") is agent


def test_choosing_another_card_reloads_the_voice_model():
    from omavoi.daemon import _speech_settings

    assert _speech_settings(_cfg(NVIDIA)) != _speech_settings(_cfg(AMD))
    assert _speech_settings(_cfg(AMD)) == _speech_settings(_cfg(AMD))


# -- and refused when it is not a card ----------------------------------------------


def test_config_set_takes_only_a_card_that_is_here(two_cards):
    from omavoi.commands.settings import _legal_values

    legal, _ = _legal_values("gpu.device", config.defaults())
    assert set(legal) == {"", AMD, NVIDIA}
