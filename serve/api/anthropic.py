"""Anthropic messages events and their non-streaming collection."""
from __future__ import annotations

import json
import uuid

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, logprobs_part
from serve.frontend import Event
from serve.prompt import tokens_known
from serve.service import Service


# the API's error types by status; any other is the request's (4xx) or the server's (5xx). A 409: the model is busy.
ERROR_TYPES = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 409: "overloaded_error",
               413: "request_too_large"}


def error_body(status: int, message: str) -> dict:
    kind = ERROR_TYPES.get(status, "api_error" if status >= 500 else "invalid_request_error")
    return {"type": "error", "error": {"type": kind, "message": message}}


def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, session=None,
                     live=None):
    mid = live.id if live else "msg_" + uuid.uuid4().hex[:24]

    def start():
        return "message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": svc.model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}

    # the start carries the prompt's token count: when the engine tokenizes, it opens once the engine has counted
    started = tokens_known(ids)
    if started:
        yield start()
    index, open_kind = -1, None
    # granite's logprobs (the Messages API has none): each delta carries the entries of its tokens, the thinking's,
    # the text's or its call's; what is left rides message_delta
    want_lp = req.get(LOGPROBS_KEY) is not None
    lps: dict = {"content": [], "reasoning": [], "tool": {}}
    current = -1                                   # the number of the call being written

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    def delta(d, channel):
        e = {"type": "content_block_delta", "index": index, "delta": d}
        if want_lp:
            e["logprobs"] = lps["tool"].pop(current, []) if channel == "tool" else lps[channel]
            if channel != "tool":
                lps[channel] = []
        return "content_block_delta", e

    pieces = bool(req.get("stream"))               # a call goes out as it is written; a whole answer has it once it is over
    numbers, finished = {}, set()                  # call id -> its number; the ones whose final tool_call came
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, session=session, live=live):
        if not started and (kind != "ping" or tokens_known(ids)):
            started = True
            yield start()
        if kind == "ping":
            yield None
            continue
        if kind == "logprobs":
            channel, entry, call = x
            (lps["tool"].setdefault(call, []) if channel == "tool" else lps[channel]).append(entry)
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "reasoning_end":
                if open_kind == "thinking":
                    yield close()
                    open_kind = None
                continue
            if ev.kind == "tool_args":
                if pieces:
                    yield delta({"type": "input_json_delta", "partial_json": ev.text}, "tool")
                continue
            if ev.kind in ("tool_start", "tool_call"):
                sent = pieces and ev.call.id in numbers
                numbers.setdefault(ev.call.id, len(numbers))
                if ev.kind == "tool_call":
                    finished.add(ev.call.id)
                if sent or (ev.kind == "tool_start" and not pieces):
                    continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                if want == "tool_use":
                    current = numbers[ev.call.id]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield delta({"type": "thinking_delta", "thinking": ev.text}, "reasoning")
            elif want == "text":
                yield delta({"type": "text_delta", "text": ev.text}, "content")
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                yield delta({"type": "input_json_delta",
                             "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}, "tool")
        else:
            if open_kind is not None:
                yield close()
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if numbers and numbers.keys() <= finished and x["finish"] == "stop" else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # input_tokens excludes the cached part, which is cache_read_input_tokens
            reused = min(x.get("reused") or 0, len(ids))
            last = {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")},
                    "usage": {"input_tokens": len(ids) - reused, "cache_read_input_tokens": reused,
                              "output_tokens": x["completion_tokens"]}}
            if want_lp:                             # entries no delta took (a call's closing markup)
                last["logprobs"] = logprobs_part(lps["content"], lps["reasoning"], lps["tool"])
            yield "message_delta", last
            yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    lps, lps_reasoning, lps_tools, tool_n = None, [], {}, -1   # granite's logprobs, when the request asked
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "content_block_start" and e["content_block"]["type"] == "tool_use":
            tool_n += 1
        if "logprobs" in e:
            lps = lps or []
            if name == "message_delta":
                part = e["logprobs"]
                lps += part["content"]
                lps_reasoning += part.get("reasoning_content") or []
                for t in part.get("tool_calls") or []:
                    lps_tools.setdefault(t["index"], []).extend(t["content"])
            elif e["delta"]["type"] == "text_delta":
                lps += e["logprobs"]
            elif e["delta"]["type"] == "thinking_delta":
                lps_reasoning += e["logprobs"]
            else:
                lps_tools.setdefault(tool_n, []).extend(e["logprobs"])
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:                                  # a whole call: one the output ended inside is not sent
                b["input"] = json.loads(d["partial_json"])
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
    msg["content"] = blocks
    if lps is not None:
        msg["logprobs"] = logprobs_part(lps, lps_reasoning, lps_tools)
    return msg
