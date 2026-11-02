"""Worker-scoped authenticated loopback broker; tunnel it, never bind publicly."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json

from shared_chunks import SharedChunks, Conflict, LedgerError, Unauthorized, MAX_CHUNK_BYTES

MAX_BODY = (MAX_CHUNK_BYTES * 4 // 3) + 2 * 1024 * 1024


def make_server(ledger, host="127.0.0.1", port=8791):
    if host != "127.0.0.1":
        raise ValueError("broker must bind IPv4 loopback")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass  # Credentials, generated text, and claims never enter logs.

        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def reply(self, status, value):
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                if self.path not in {"/claim", "/complete", "/heartbeat"}:
                    self.reply(404, {"error": "unknown endpoint"})
                    return
                lengths = self.headers.get_all("Content-Length", [])
                if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
                    raise LedgerError("one bounded Content-Length is required")
                length = int(lengths[0])
                limit = MAX_BODY if self.path == "/complete" else 2 * 1024 * 1024
                if not 0 < length <= limit:
                    raise LedgerError("request exceeds size limit")
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise LedgerError("incomplete body")
                request = json.loads(raw)
                if not isinstance(request, dict):
                    raise LedgerError("expected JSON object")
                worker_id = request.get("worker_id")
                if not isinstance(worker_id, str) or len(worker_id) != 32:
                    raise Unauthorized("invalid worker credentials")
                authorization = self.headers.get("Authorization", "")
                if not authorization.startswith("Bearer "):
                    raise Unauthorized("invalid worker credentials")
                ledger.authenticate(worker_id, authorization[7:])
                if self.path == "/claim":
                    if not isinstance(request.get("producer_manifest"), dict):
                        raise LedgerError("producer manifest required before claiming")
                    result = ledger.claim(worker_id, request["producer_manifest"])
                elif self.path == "/heartbeat":
                    result = ledger.heartbeat(worker_id)
                else:
                    data = base64.b64decode(request["data_b64"], validate=True)
                    result = ledger.complete(worker_id, request["claim_token"],
                                             request["chunk_number"], data,
                                             request["producer_manifest"], request["producer_identity"])
                self.reply(200, result)
            except Unauthorized:
                self.reply(401, {"error": "invalid or fenced worker credentials"})
            except Conflict as exc:
                self.reply(409, {"error": str(exc)})
            except (LedgerError, ValueError, TypeError, KeyError):
                self.reply(400, {"error": "invalid request"})
            except Exception:
                self.reply(500, {"error": "durable completion unavailable; retry same claim"})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args()
    server = make_server(SharedChunks(args.root), host=args.host, port=args.port)
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
