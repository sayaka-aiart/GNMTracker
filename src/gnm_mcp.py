"""Standalone stdio bridge and shared API contract. Requires only Python 3.10+."""

import http.client
import json
import os
import sys
from pathlib import Path

HOST = "127.0.0.1"
PORT = 17852
TOKEN_FILE = "local-api.token"
PRESET_IDS = ("edge", "large", "full", "compact", "fast")
OUTPUT_IDS = ("vbridger", "ifacial", "vbridger_standard", "vts", "combined", "vmc")


def choice(*values):
    return {"type": "string", "enum": list(values)}


def integer(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


def operation(description, required=(), **fields):
    schema = {"type": "object", "properties": fields, "additionalProperties": False}
    if required:
        schema["required"] = list(required)
    if fields:
        schema["minProperties"] = 1
    return {"description": description, "inputSchema": schema}


SWITCH = {"type": "boolean"}
OPERATIONS = {
    "status": operation(
        "Read tracker, transmission, calibration, mapper, FPS, latency and VRAM status."
    ),
    "sources": operation(
        "List current input IDs, presets and output modes. Check before choosing a camera."
    ),
    "parameters": operation("List adjustable channel names and current gains in percent."),
    "expressions": operation("Read one current face pose and expression snapshot. No images."),
    "set_input": operation(
        "Select an existing source, inference preset or FPS limit while stopped. Does not start capture.",
        source={"type": "integer", "minimum": 0},
        preset=choice(*PRESET_IDS),
        fps={"type": "integer", "enum": [60, 30, 20]},
    ),
    "set_tracking": operation(
        "Start the selected camera or video only on request. Stopping also ends transmission.",
        ("enabled",),
        enabled=SWITCH,
    ),
    "set_output": operation(
        "Select the output mode while not sending. Does not start transmission.",
        ("mode",),
        mode=choice(*OUTPUT_IDS),
    ),
    "set_sending": operation(
        "Start or stop transmitting numeric face motion to the configured destination. Start only on request.",
        ("enabled",),
        enabled=SWITCH,
    ),
    "calibrate": operation(
        "Capture neutral, closed eyes or puffed cheeks while tracking, or clear the current calibration.",
        ("kind",),
        kind=choice("neutral", "eyes", "cheeks", "clear"),
    ),
    "set_tuning": operation(
        "Change smoothing, strength or named gains (%) for the current input. See gnm_parameters.",
        smooth=integer(0, 100),
        strength=integer(10, 250),
        gains={"type": "object", "minProperties": 1, "additionalProperties": integer(0, 300)},
    ),
    "set_mapper": operation(
        "Switch mapper for this session. Personal uses the already loaded or saved approved model.",
        ("mode",),
        mode=choice("standard", "bundled", "personal"),
    ),
}


def method_for(key):
    return "POST" if OPERATIONS[key]["inputSchema"]["properties"] else "GET"


def validate(args, schema):
    kind = schema["type"]
    if kind == "object":
        if type(args) is not dict or len(args) < schema.get("minProperties", 0):
            raise ValueError("Expected an object with the specified fields")
        if not args.keys() >= set(schema.get("required", ())):
            raise ValueError("Missing required field")
        for name, value in args.items():
            field = schema.get("properties", {}).get(name, schema["additionalProperties"])
            if not field:
                raise ValueError("Unknown field")
            validate(value, field)
    elif type(args) is not {"integer": int, "boolean": bool, "string": str}[kind]:
        raise ValueError("Expected " + kind)
    elif "enum" in schema and args not in schema["enum"]:
        raise ValueError("Unknown option")
    elif kind == "integer" and not schema.get("minimum", args) <= args <= schema.get("maximum", args):
        raise ValueError("Number out of range")


def call_api(key, args):
    validate(args, OPERATIONS[key]["inputSchema"])
    folder = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "GNMTracker"
    conn = http.client.HTTPConnection(HOST, PORT, timeout=6)
    try:
        token = (folder / TOKEN_FILE).read_text(encoding="ascii").strip()
        headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
        method = method_for(key)
        body = json.dumps(args).encode() if method == "POST" else None
        conn.request(method, "/v1/" + key, body, headers)
        response = conn.getresponse()
        result = json.loads(response.read(262144))
        if response.status != 200:
            raise ValueError(result.get("error", "Local API request failed"))
        return result
    except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeError):
        raise ValueError("Start GNM Tracker and enable 外部操作 → ローカルAPI on this PC.") from None
    finally:
        conn.close()


VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")


class Bridge:
    def __init__(self):
        self.version = None
        self.ready = False

    def handle(self, msg):
        reply = {"jsonrpc": "2.0", "id": None}

        def error(code, message):
            return {**reply, "error": {"code": code, "message": message}}

        if (
            not isinstance(msg, dict)
            or msg.get("jsonrpc") != "2.0"
            or not isinstance(msg.get("method"), str)
        ):
            return error(-32600, "Invalid request")
        method, params = msg["method"], msg.get("params", {})
        if "id" not in msg:
            if method == "notifications/initialized" and self.version:
                self.ready = True
            return None
        if type(msg["id"]) not in (str, int):
            return error(-32600, "Invalid id")
        reply["id"] = msg["id"]
        if not isinstance(params, dict):
            return error(-32602, "Expected named parameters")
        if method == "initialize" and not self.version:
            requested = params.get("protocolVersion")
            if not isinstance(requested, str):
                return error(-32602, "Missing protocolVersion")
            self.version = requested if requested in VERSIONS else VERSIONS[0]
            result = {
                "protocolVersion": self.version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "gnm-tracker", "version": "1.0.0"},
            }
        elif method == "ping":
            result = {}
        elif not self.ready:
            return error(-32002, "Initialize first")
        elif method == "tools/list":
            result = {"tools": [{"name": "gnm_" + key, **spec} for key, spec in OPERATIONS.items()]}
        elif method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or not name.startswith("gnm_") or name[4:] not in OPERATIONS:
                return error(-32602, "Unknown tool")
            try:
                data = call_api(name[4:], params.get("arguments", {}))
                result = {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]}
                if self.version in VERSIONS[:2]:
                    result["structuredContent"] = data
            except ValueError as exc:
                result = {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
        else:
            return error(-32601, "Method not found")
        return {**reply, "result": result}


if __name__ == "__main__":
    bridge = Bridge()
    for line in sys.stdin.buffer:
        try:
            response = bridge.handle(json.loads(line))
        except (ValueError, RecursionError):
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
        if response is not None:
            print(json.dumps(response, allow_nan=False), flush=True)
