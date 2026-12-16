"""Small Ollama client: chat (cancellable from another thread), version, tags, show, ps."""
import os

from fusion_agent.model_server import ModelServer, normalize_url

DEFAULT_PORT = 11434


def base_url_from_env():
    """The Ollama address, honouring OLLAMA_HOST like the ollama CLI does (e.g. '0.0.0.0', 'host:port')."""
    return normalize_url(os.environ.get("OLLAMA_HOST", ""), DEFAULT_PORT)


class Ollama(ModelServer):
    name = "Ollama"

    def __init__(self, base_url=None):
        super().__init__(base_url or base_url_from_env())

    def chat(self, body, cancel_event=None, timeout_sec=900):
        return self._request("POST", "/api/chat", body, timeout_sec=timeout_sec, cancel_event=cancel_event)

    def version(self, timeout_sec=3):
        return self._request("GET", "/api/version", timeout_sec=timeout_sec).get("version", "")

    def tags(self):
        """Installed models: a list of dicts with name, size, details."""
        return self._request("GET", "/api/tags").get("models", [])

    def show(self, model):
        return self._request("POST", "/api/show", {"model": model})

    def ps(self):
        """Loaded models: a list of dicts with name, size, size_vram."""
        return self._request("GET", "/api/ps").get("models", [])
