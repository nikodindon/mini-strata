"""Test the qualification client's protocol parsing with a fake HTTP server.

This is not a GPU, real Strata server or model qualification.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest

SMOKE = Path(__file__).resolve().parents[1] / "tools/mini_strata_smoke.py"


class MockHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, response):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(response).encode())

    def do_GET(self):
        self.send_json({"data": [{"id": "ornith-1.5-35b-iq3_xxs"}]})

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        thinking = d.get("chat_template_kwargs", {}).get("enable_thinking")
        if d["stream"]:
            if thinking is not False:
                self.send_error(400, "Protocol probe must disable thinking")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"NEBULA-48163"}}]}\n\n')
            if not self.server.omit_done:
                self.wfile.write(b"data: [DONE]\n\n")
            return
        if d.get("tools"):
            if thinking is not True or d["max_tokens"] < 1024:
                self.send_error(400, "Tool probes require reasoning and a larger budget")
                return
            if d["messages"][-1]["role"] == "tool":
                m = {"role": "assistant", "content": "SAKURA-92648"}
            else:
                m = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "test", "type": "function", "function": {
                        "name": "lookup_code", "arguments": '{"label":"ALPHA"}'}}]}
        else:
            # Emulate thinking exhausting a short completion, as seen on real Ornith.
            if thinking is not False:
                self.send_json({"choices": [{"message": {"role": "assistant",
                    "content": "", "reasoning_content": "unfinished reasoning"},
                    "finish_reason": "length"}]})
                return
            m = {"role": "assistant", "content": "OK" if len(d["messages"]) == 1 else "KUMORI-73925"}
        self.send_json({"choices": [{"message": m, "finish_reason": "stop"}], "usage": {"total_tokens": 12}})


class SmokeTest(unittest.TestCase):
    def exercise(self, omit_done):
        with ThreadingHTTPServer(("127.0.0.1", 0), MockHandler) as server:
            server.omit_done = omit_done
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                return subprocess.run([sys.executable, str(SMOKE), "--port", str(server.server_port)],
                                      text=True, capture_output=True, timeout=15)
            finally:
                server.shutdown()
                t.join()

    def test_pass(self):
        result = self.exercise(False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("API QUALIFICATION: PASS", result.stdout)
        self.assertIn("finish=stop", result.stdout)
        self.assertIn("reasoning_chars=0", result.stdout)

    def test_incomplete_stream_fails(self):
        result = self.exercise(True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("STREAM_AND_RESET: FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
