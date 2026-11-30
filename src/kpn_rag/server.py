"""Local web server for the presentation pages, with a live question endpoint.

    rag serve  ->  http://127.0.0.1:8000/rag_explorer.html

A browser cannot run the CLI, so this exposes the same pipeline over HTTP:
POST /api/ask {"question": "..."} returns the answer plus the explorer view data.
It listens on localhost only.
"""

import json
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler

from .explore import PRESENTATION_DIR, Projector, build_view
from .generate import answer_question
from .retrieve import Retriever


class Handler(SimpleHTTPRequestHandler):
    retriever: Retriever
    projector: Projector
    model: str

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._send_json({"ok": True, "model": self.model})
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self._send_json({"error": "unknown endpoint"}, 404)
            return
        length = int(self.headers.get("Content-Length", 0))
        question = json.loads(self.rfile.read(length)).get("question", "").strip()
        if not question:
            self._send_json({"error": "empty question"}, 400)
            return
        try:
            self._send_json(self._answer(question))
        except Exception as error:  # report the failure to the page instead of dropping the connection
            self._send_json({"error": f"{type(error).__name__}: {error}"}, 500)
            raise

    def _answer(self, question: str) -> dict:
        answer = answer_question(self.retriever, question, self.model)
        context_ids = [hit.doc_id for hit in answer.contexts]
        view = build_view(self.retriever, self.projector, question, context_ids, answer.cited_ids)
        return view | {
            "title": question,
            "text": question,
            "status": answer.status,
            "answer": answer.text,
            "seconds": round(answer.retrieval_seconds + answer.llm.seconds, 1),
            "cost_usd": round(answer.llm.cost_usd, 3),
            "live": True,
        }


def serve(model: str, port: int) -> None:
    Handler.retriever = Retriever()
    Handler.projector = Projector.load()
    Handler.model = model
    server = HTTPServer(("127.0.0.1", port), partial(Handler, directory=str(PRESENTATION_DIR)))
    print(f"Serving on http://127.0.0.1:{port}/rag_explorer.html  (architecture.html is there too)")
    print("Ctrl+C to stop.")
    server.serve_forever()
