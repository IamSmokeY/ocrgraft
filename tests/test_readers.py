import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from ocrgraft.readers import OpenAIReader


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.server.seen = (self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps(
                {"choices": [{"finish_reason": self.server.finish, "message": {"content": "hi"}}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.finish = "stop"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()


def test_openai_reader(server):
    reader = OpenAIReader("some-ocr", f"http://127.0.0.1:{server.server_port}/v1")
    assert reader(Image.new("RGB", (4, 4))) == "hi"
    path, body = server.seen
    assert path == "/v1/chat/completions"
    assert [part["type"] for part in body["messages"][0]["content"]] == ["image_url"]
    server.finish = "length"
    with pytest.raises(RuntimeError, match="cut off"):
        reader(Image.new("RGB", (4, 4)))


def test_a_server_address_works_without_http():
    assert str(OpenAIReader("m", "localhost:8000/v1")._client.base_url) == "http://localhost:8000/v1/"
