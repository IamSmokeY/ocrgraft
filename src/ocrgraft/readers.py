"""Built-in readers."""

import base64
import io
import re
import time

import httpx
from PIL.Image import Image

TRIES = 4
MAX_WAIT = 60  # seconds


class OpenAIReader:
    """Any OCR model behind an OpenAI-compatible chat endpoint (vLLM, SGLang, Ollama, hosted APIs).

    Some OCR models expect a fixed prompt and some expect only the image, so `prompt` is sent as given
    and left out when empty.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        prompt: str = "",
        api_key: str | None = None,
        max_tokens: int = 4096,
        timeout: float = 300,
    ) -> None:
        self.model, self.prompt, self.max_tokens, self.timeout = model, prompt, max_tokens, timeout
        if "://" not in base_url:
            base_url = f"http://{base_url}"
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key.strip()}"} if api_key else {},
            timeout=timeout,
        )

    def __call__(self, image: Image) -> str:
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        content: list[dict] = [{"type": "image_url", "image_url": {"url": url}}]
        if self.prompt:
            content.append({"type": "text", "text": self.prompt})
        reply = self._ask(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": self.max_tokens,
                "temperature": 0,
            }
        )
        choice = reply["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError(
                f"{self.model} hit max_tokens={self.max_tokens}; the page text is cut off. Raise max_tokens."
            )
        text = choice["message"]["content"] or ""
        if isinstance(text, list):  # some servers send the text in parts
            text = "".join(part.get("text", "") for part in text)
        return re.sub(r"\A\s*<think>.*?</think>", "", text, flags=re.S)

    def _ask(self, request: dict) -> dict:
        """Send the page, trying again when the server is busy or briefly unreachable."""
        where = self._client.base_url
        for attempt in range(1, TRIES + 1):
            wait = 2.0 ** (attempt - 1)
            try:
                response = self._client.post("chat/completions", json=request)
            except httpx.TimeoutException as error:
                raise RuntimeError(f"{where} did not answer within {self.timeout:g} seconds.") from error
            except httpx.TransportError as error:
                problem = f"Cannot reach {where}: {error}"
            else:
                if response.is_success:
                    try:
                        reply = response.json()
                    except ValueError:
                        reply = None
                    if isinstance(reply, dict) and reply.get("choices"):
                        return reply
                    raise RuntimeError(f"{where} sent an unexpected reply: {response.text[:300]}")
                problem = f"{where} answered with error {response.status_code}: {response.text[:300]}"
                if response.status_code != 429 and response.status_code < 500:
                    raise RuntimeError(problem)
                asked = response.headers.get("retry-after", "")
                wait = float(asked) if asked.isdigit() else wait
            if attempt < TRIES:
                time.sleep(min(wait, MAX_WAIT))
        raise RuntimeError(f"{problem} (tried {TRIES} times)")
