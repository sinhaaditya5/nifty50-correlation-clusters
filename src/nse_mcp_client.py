"""
Minimal client for the public NSE MCP servers (Streamable-HTTP transport).

The NSE Bhavcopy MCP server (https://mcp.nseindia.in/bhavcopy/cm/mcp) exposes
tools such as `get_stock_history` and `get_index_history`. This module speaks
just enough of the Model Context Protocol (JSON-RPC 2.0 over HTTP, with
optional Server-Sent-Events responses) to call those tools from plain Python,
so the whole analysis can be re-run without an AI assistant in the loop.

Every response is cached as JSON on disk, so re-running the pipeline does not
hit the server again.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests

BHAVCOPY_URL = "https://mcp.nseindia.in/bhavcopy/cm/mcp"
PROTOCOL_VERSION = "2025-03-26"


class MCPError(RuntimeError):
    pass


class NSEMCPClient:
    def __init__(self, url: str = BHAVCOPY_URL, cache_dir: Path | None = None,
                 timeout: int = 60, pause_s: float = 0.15):
        self.url = url
        self.timeout = timeout
        self.pause_s = pause_s
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "nifty50-correlation-research/1.0",
        })
        self._next_id = 0
        self._initialized = False

    # ---------------------------------------------------------------- protocol
    def _rpc(self, method: str, params: dict | None = None, notify: bool = False) -> Any:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        if not notify:
            self._next_id += 1
            payload["id"] = self._next_id

        resp = self.session.post(self.url, data=json.dumps(payload), timeout=self.timeout)
        if "Mcp-Session-Id" in resp.headers:
            self.session.headers["Mcp-Session-Id"] = resp.headers["Mcp-Session-Id"]
        resp.raise_for_status()
        if notify:
            return None

        ctype = resp.headers.get("Content-Type", "")
        if "text/event-stream" in ctype:
            message = None
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    chunk = json.loads(line[5:].strip())
                    if chunk.get("id") == payload["id"]:
                        message = chunk
            if message is None:
                raise MCPError(f"No JSON-RPC reply in SSE stream for {method}")
        else:
            message = resp.json()

        if "error" in message:
            raise MCPError(f"{method}: {message['error']}")
        return message["result"]

    def _ensure_init(self) -> None:
        if self._initialized:
            return
        self._rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "nifty50-correlation-research", "version": "1.0"},
        })
        self._rpc("notifications/initialized", notify=True)
        self._initialized = True

    # ------------------------------------------------------------------- tools
    def call_tool(self, name: str, arguments: dict, retries: int = 3) -> dict:
        """Call an MCP tool and return its JSON payload (parsed from the text content)."""
        cache_file = None
        if self.cache_dir:
            key = hashlib.sha1(json.dumps([name, arguments], sort_keys=True).encode()).hexdigest()[:16]
            cache_file = self.cache_dir / f"{name}_{key}.json"
            if cache_file.exists():
                return json.loads(cache_file.read_text())

        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                self._ensure_init()
                result = self._rpc("tools/call", {"name": name, "arguments": arguments})
                if result.get("isError"):
                    raise MCPError(f"{name} returned an error: {result.get('content')}")
                text = "".join(c.get("text", "") for c in result.get("content", [])
                               if c.get("type") == "text")
                data = json.loads(text)
                # Tool-level errors (e.g. "Symbol not found") are returned, not cached.
                if cache_file and "error" not in data:
                    cache_file.write_text(json.dumps(data))
                time.sleep(self.pause_s)
                return data
            except (requests.RequestException, MCPError, json.JSONDecodeError) as err:
                last_err = err
                self._initialized = False          # re-handshake on the next try
                self.session.headers.pop("Mcp-Session-Id", None)
                time.sleep(1.5 * (attempt + 1))
        raise MCPError(f"{name}({arguments}) failed after {retries} tries: {last_err}")

    def stock_history(self, symbol: str, start: str, end: str) -> list[dict]:
        """Daily bhavcopy rows for `symbol` between start and end (yyyy-mm-dd), chaining 3-month chunks."""
        rows: list[dict] = []
        end_date = end
        while end_date >= start:
            data = self.call_tool("get_stock_history",
                                  {"symbol": symbol, "months": 3, "endDate": end_date})
            chunk = data.get("data") or []
            rows.extend(r for r in chunk if start <= r["date"] <= end)
            nxt = data.get("next_end_date")
            # Stop at the start of the symbol's listing / naming history.
            if not nxt or not chunk or nxt >= end_date:
                break
            end_date = nxt
        return rows

    def index_history(self, index_name: str, start: str, end: str) -> list[dict]:
        """Daily index rows between start and end, chaining 12-month chunks."""
        rows: list[dict] = []
        end_date = end
        while end_date >= start:
            data = self.call_tool("get_index_history",
                                  {"indexName": index_name, "months": 12, "endDate": end_date})
            chunk = data.get("data") or []
            rows.extend(r for r in chunk if start <= r["date"] <= end)
            nxt = data.get("next_end_date")
            if not nxt or not chunk or nxt >= end_date:
                break
            end_date = nxt
        return rows

    def corporate_actions(self, symbol: str, start: str, end: str) -> dict:
        return self.call_tool("get_corporate_actions",
                              {"symbol": symbol, "fromDate": start, "toDate": end})
