import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread


def test_grounding_runner_carries_session_from_ingest_to_all_queries():
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "grounding"
    cases = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    by_question = {case["question"]: case["expected"] for case in cases}
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/api/ingest":
                if (root / "library_policy.txt").read_bytes() not in data:
                    self.send_error(400)
                    return
                self.send_response(200)
                self.send_header("Set-Cookie", "rag_session=test; Path=/")
                payload = {"success": True}
            elif self.path == "/api/query" and self.headers.get("Cookie") == "rag_session=test":
                question = json.loads(data)["query"]
                seen.append(question)
                expected = by_question[question]
                self.send_response(200)
                payload = (
                    {"answer_status": "cited", "response_text": " ".join(expected["answer_contains"]),
                     "evidence": [{"source_file": expected["source"]}]}
                    if expected else {"answer_status": "insufficient_evidence"}
                )
            else:
                self.send_error(403)
                return
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run(
                [sys.executable, str(root / "run_local.py"), "--port", str(server.server_port)],
                capture_output=True, text=True, timeout=15,
            )
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["passed"] == len(cases)
    assert seen == list(by_question)
