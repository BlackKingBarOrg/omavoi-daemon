"""`omavoi mcp`: My dictionary, for an agent, over MCP on stdio.

A thin front on commands/vocabulary.py -- the same transactional edits the
console makes, so an agent gets the same guarantees: the whole dictionary is
validated before anything is written, a change made elsewhere in the meantime
is refused rather than overwritten, a config that predates the dictionary is
backed up first, and the running daemon is told to reload.

No MCP SDK: stdio MCP is newline-delimited JSON-RPC and this speaks four
methods of it, which is less than a dependency every install would carry for
a feature most never use. Nothing but protocol may reach stdout.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any

from . import __version__, config
from . import vocabulary as vocab
from .commands import vocabulary as api

PROTOCOL = "2025-06-18"
_ENTRY = ("id", "text", "aliases", "enabled", "modes", "recognition_hint", "normalize_case", "phonetic")


def _brief(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: entry[k] for k in _ENTRY if k in entry}


def _answer(snap: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"entries": [_brief(e) for e in snap["entries"]], "modes": snap["modes"],
            "active_mode": snap["active_mode"], "revision": snap["revision"], **extra}


def _list(_: dict[str, Any]) -> dict[str, Any]:
    return _answer(api.current())


def _save(args: dict[str, Any]) -> dict[str, Any]:
    fields = {k: args[k] for k in ("aliases", "enabled", "modes", "recognition_hint", "normalize_case", "phonetic")
              if k in args}
    result, created = api.save_word(args.get("word"), id=args.get("id") or "",
                                    append_aliases=bool(args.get("add_aliases")), **fields)
    return _answer(result, saved=_brief(result["saved"]), created=created, activation=result["activation"])


def _remove(args: dict[str, Any]) -> dict[str, Any]:
    result = api.remove_word(str(args.get("word", "")))
    # The whole entry back, so the removal can be undone with dictionary_restore.
    return _answer(result, removed=result["removed"], activation=result["activation"])


def _restore(args: dict[str, Any]) -> dict[str, Any]:
    snap = api.current()
    result = api.mutate("restore", {"etag": snap["etag"], "entry": args.get("entry")})
    return _answer(result, activation=result["activation"])


def _preview(args: dict[str, Any]) -> dict[str, Any]:
    text = args.get("text", "")
    body: dict[str, Any] = {"text": text, "mode": args.get("mode", "")}
    if args.get("word"):
        snap = api.current()
        existing = api.find(snap, args.get("id") or args["word"])
        body["entry"] = {"text": args["word"], **({"id": existing["id"]} if existing else {}),
                         **{k: args[k] for k in ("aliases", "modes", "enabled") if k in args}}
    out = api.preview(config.load(), body)
    return {"before": out["before"], "after": out["after"], "changes": out["changes"]}


def _obj(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


_STR = {"type": "string"}
_LIST = {"type": "array", "items": _STR}
_WORD_FIELDS = {
    "aliases": {**_LIST, "description": "Misspellings or mishearings to correct to the word, e.g. ['hyperland']."},
    "modes": {**_LIST, "description": "Mode names the entry applies to. Empty or omitted means every mode."},
    "enabled": {"type": "boolean"},
    "recognition_hint": {"type": "boolean", "description": "Also give the word to the speech model as a hint."},
    "normalize_case": {"type": "boolean", "description": "Correct the capitalization of the word itself."},
    "phonetic": {"type": "object",
                 "description": "Sound-based matching: {enabled: bool, method: auto|pinyin|phonetic|exact}."},
}

TOOLS: dict[str, tuple[str, dict[str, Any], Callable[[dict[str, Any]], dict[str, Any]], bool]] = {
    "dictionary_list": (
        "List every word in the user's voice-dictation dictionary (My dictionary), with its aliases, "
        "modes and switches, and the mode names that exist.",
        _obj({}), _list, True),
    "dictionary_save": (
        "Add a word to the dictionary, or change it if the word is already there (found by id or by its "
        "spelling). Aliases replace the existing ones unless add_aliases is true. The change is validated "
        "against the whole dictionary, written atomically, and the running daemon reloads it.",
        _obj({"word": {**_STR, "description": "The correct spelling."}, "id": _STR,
              "add_aliases": {"type": "boolean", "description": "Append aliases instead of replacing them."},
              **_WORD_FIELDS}, ["word"]), _save, False),
    "dictionary_remove": (
        "Remove a word, by id or by its spelling. The removed entry is returned whole; pass it to "
        "dictionary_restore to undo.",
        _obj({"word": {**_STR, "description": "The word's spelling or its id."}}, ["word"]), _remove, False),
    "dictionary_restore": (
        "Put back an entry that dictionary_remove returned.",
        _obj({"entry": {"type": "object"}}, ["entry"]), _restore, False),
    "dictionary_preview": (
        "Run a sentence through the dictionary and show what it would change, without saving anything. "
        "Give word (and aliases) to try an entry that is not saved yet.",
        _obj({"text": _STR, "mode": {**_STR, "description": "Defaults to the current mode."},
              "word": _STR, "id": _STR, **{k: _WORD_FIELDS[k] for k in ("aliases", "modes", "enabled")}},
             ["text"]), _preview, True),
}


def _tools_list() -> list[dict[str, Any]]:
    return [{"name": name, "description": desc, "inputSchema": schema,
             "annotations": {"readOnlyHint": read_only, "destructiveHint": name == "dictionary_remove",
                             "idempotentHint": name != "dictionary_restore", "openWorldHint": False}}
            for name, (desc, schema, _, read_only) in TOOLS.items()]


def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        if name not in TOOLS:
            raise vocab.InvalidWord("unknown_tool", name)
        data = TOOLS[name][2](args if isinstance(args, dict) else {})
        return {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
                "structuredContent": data}
    except vocab.InvalidWord as exc:
        text = f"{exc.code}: {exc.detail}" if exc.detail else exc.code
        if exc.code == "changed_elsewhere":
            text += " -- the dictionary changed while this was being saved; list it again and retry."
        return {"isError": True, "content": [{"type": "text", "text": text}]}
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {"isError": True, "content": [{"type": "text", "text": f"failed: {exc}"}]}


def handle(msg: dict[str, Any]) -> dict[str, Any] | None:
    """One JSON-RPC message in, its response out; None for a notification."""
    method, ident = msg.get("method"), msg.get("id")
    if ident is None:
        return None
    params = msg.get("params") or {}
    if method == "initialize":
        result: dict[str, Any] = {
            "protocolVersion": PROTOCOL, "capabilities": {"tools": {}},
            "serverInfo": {"name": "omavoi", "version": __version__},
            "instructions": "Edits the user's My dictionary for voice dictation: words to spell correctly, "
                            "and misheard variants to correct to them."}
    elif method == "tools/list":
        result = {"tools": _tools_list()}
    elif method == "tools/call":
        result = _call(str(params.get("name", "")), params.get("arguments") or {})
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"no method {method}"}}
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def serve(stdin=None, stdout=None) -> int:
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            reply = handle(msg) if isinstance(msg, dict) else {
                "jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "not a request"}}
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        if reply is not None:
            stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0


def cmd_mcp(_args: Any) -> int:
    return serve()
