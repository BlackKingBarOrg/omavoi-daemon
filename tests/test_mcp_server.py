"""`omavoi mcp`: an agent edits My dictionary through the same transaction the console uses."""
from __future__ import annotations

import io
import json

import pytest

from omavoi import config, ipc
from omavoi import vocabulary as v
from omavoi.mcp_server import handle, serve


@pytest.fixture
def dictionary(home, monkeypatch):
    """A saved, modern dictionary and no daemon to tell."""
    cfg = config.defaults()
    cfg["dictionary"] = {"schema_version": 2, "revision": 0, "entries": [v.word("Hyprland")]}
    config.write(cfg)
    monkeypatch.setattr(ipc, "ping", lambda timeout=0.5: None)

    def down(*a, **k):
        raise OSError("no daemon")

    monkeypatch.setattr(ipc, "request", down)


def call(name, **args):
    out = handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                  "params": {"name": name, "arguments": args}})["result"]
    return out


def words():
    return {e["text"]: e for e in config.load()["dictionary"]["entries"]}


def test_the_agent_can_discover_the_tools():
    init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})["result"]
    assert init["serverInfo"]["name"] == "omavoi" and "tools" in init["capabilities"]
    names = {t["name"] for t in handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]}
    assert names == {"dictionary_list", "dictionary_save", "dictionary_remove",
                     "dictionary_restore", "dictionary_preview"}


def test_a_notification_gets_no_answer():
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_list_shows_the_words(dictionary):
    out = call("dictionary_list")["structuredContent"]
    assert [e["text"] for e in out["entries"]] == ["Hyprland"]
    assert "default" in out["modes"]


def test_save_adds_a_word_with_its_misheard_spellings(dictionary):
    out = call("dictionary_save", word="Quickshell", aliases=["quick shell"])
    assert not out.get("isError")
    assert out["structuredContent"]["created"] is True
    assert words()["Quickshell"]["aliases"] == ["quick shell"]
    assert out["structuredContent"]["activation"] == "pending", "no daemon was there to reload"


def test_saving_a_known_word_changes_it_rather_than_duplicating(dictionary):
    call("dictionary_save", word="hyprland", aliases=["hyperland"])
    assert list(words()) == ["hyprland"], "the saved spelling is the one asked for"
    assert len(config.load()["dictionary"]["entries"]) == 1


def test_add_aliases_keeps_the_ones_already_there(dictionary):
    call("dictionary_save", word="Hyprland", aliases=["hyperland"])
    call("dictionary_save", word="Hyprland", aliases=["high pr land"], add_aliases=True)
    assert words()["Hyprland"]["aliases"] == ["hyperland", "high pr land"]
    call("dictionary_save", word="Hyprland", aliases=["only this"])
    assert words()["Hyprland"]["aliases"] == ["only this"]


def test_a_conflicting_word_is_refused_and_nothing_is_written(dictionary):
    before = (config.load().source_bytes)
    out = call("dictionary_save", word="Hyprland Two", aliases=["Hyprland"])
    assert out["isError"] is True
    assert config.load().source_bytes == before


def test_remove_returns_the_entry_and_restore_puts_it_back(dictionary):
    gone = call("dictionary_remove", word="Hyprland")["structuredContent"]["removed"]
    assert words() == {}
    call("dictionary_restore", entry=gone)
    assert gone["id"] == words()["Hyprland"]["id"]


def test_removing_a_word_that_is_not_there_says_so(dictionary):
    out = call("dictionary_remove", word="Nonexistent")
    assert out["isError"] is True and "not_found" in out["content"][0]["text"]


def test_preview_tries_an_unsaved_word_and_saves_nothing(dictionary):
    before = config.load().source_bytes
    out = call("dictionary_preview", text="open the quick shell bar", word="Quickshell",
               aliases=["quick shell"])["structuredContent"]
    assert out["after"] == "open the Quickshell bar"
    assert config.load().source_bytes == before


def test_an_unknown_tool_is_an_error_result_not_a_crash(dictionary):
    assert call("dictionary_nuke")["isError"] is True


def test_the_stdio_loop_answers_one_line_per_request_and_survives_garbage():
    lines = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
        "not json",
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "nope"}),
    ]) + "\n"
    out = io.StringIO()
    assert serve(io.StringIO(lines), out) == 0
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [1, None, 2]
    assert replies[1]["error"]["code"] == -32700 and replies[2]["error"]["code"] == -32601


# -- `omavoi word`: the same edit from a shell ---------------------------------------


def word_cli(capsys, *argv):
    from omavoi import cli

    code = cli.main(["--no-color", "word", *argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_word_add_takes_the_word_then_what_it_is_misheard_as(dictionary, capsys):
    code, out, _ = word_cli(capsys, "add", "Quickshell", "quick shell", "quickshel")
    assert code == 0 and "added" in out
    assert words()["Quickshell"]["aliases"] == ["quick shell", "quickshel"]
    assert words()["Quickshell"]["recognition_hint"] is True, "it is a hot word: the model hears it too"


def test_word_add_again_adds_to_the_aliases_rather_than_replacing(dictionary, capsys):
    word_cli(capsys, "add", "Hyprland", "hyperland")
    code, out, _ = word_cli(capsys, "add", "Hyprland", "high pr land")
    assert code == 0 and "updated" in out
    assert words()["Hyprland"]["aliases"] == ["hyperland", "high pr land"]


def test_word_add_without_aliases_is_a_bare_hot_word(dictionary, capsys):
    word_cli(capsys, "add", "Ghostty")
    assert words()["Ghostty"]["aliases"] == []


def test_word_add_for_one_mode_only(dictionary, capsys):
    assert word_cli(capsys, "add", "kubectl", "--mode", "default")[0] == 0
    assert words()["kubectl"]["modes"] == ["default"]
    code, _, err = word_cli(capsys, "add", "nope", "--mode", "no-such-mode")
    assert code == 1 and "invalid_mode" in err


def test_word_rm_and_a_word_that_is_not_there(dictionary, capsys):
    assert word_cli(capsys, "rm", "hyprland")[0] == 0
    assert words() == {}
    code, _, err = word_cli(capsys, "rm", "Hyprland")
    assert code == 1 and "not_found" in err


def test_word_add_with_nothing_says_how(dictionary, capsys):
    code, _, err = word_cli(capsys, "add")
    assert code == 1 and "usage: omavoi word add" in err


def test_word_list_json(dictionary, capsys):
    word_cli(capsys, "add", "Quickshell", "quick shell")
    _, out, _ = word_cli(capsys, "list", "--json")
    rows = {r["text"]: r for r in json.loads(out)["words"]}
    assert rows["Quickshell"]["aliases"] == ["quick shell"] and "Hyprland" in rows
