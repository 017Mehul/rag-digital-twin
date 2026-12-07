"""Run the synthetic grounding smoke suite against the local RAG HTTP API."""

import argparse
import json
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4

from score import evaluate

FIXTURES = Path(__file__).resolve().parent


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def run(port, timeout):
    # Deliberately use only localhost and the checked-in synthetic document.
    opener = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()), NoRedirects())
    base_url = f"http://127.0.0.1:{port}"

    def post(route, body, content_type):
        req = Request(base_url + route, data=body, headers={"Content-Type": content_type})
        with opener.open(req, timeout=timeout) as response:
            data = json.load(response)
            if not isinstance(data, dict):
                raise ValueError(f"{route}: expected a JSON object")
            return data

    policy = FIXTURES / "library_policy.txt"
    boundary = uuid4().hex
    payload = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{policy.name}"\r\n'
        "Content-Type: text/plain\r\n\r\n"
    ).encode() + policy.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    post("/api/ingest", payload, f"multipart/form-data; boundary={boundary}")
    cases = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
    captured = {
        case["id"]: post("/api/query", json.dumps({"query": case["question"]}).encode(), "application/json")
        for case in cases
    }
    return evaluate(cases, captured)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 0 < args.timeout <= 300:
        parser.error("Choose a valid port and timeout of 0-300 seconds.")
    try:
        report = run(args.port, args.timeout)
    except HTTPError as exc:
        parser.exit(2, f"Grounding smoke test: local API returned HTTP {exc.code}.\n")
    except (URLError, OSError, ValueError) as exc:
        parser.exit(2, f"Grounding smoke test could not run: {exc}\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
