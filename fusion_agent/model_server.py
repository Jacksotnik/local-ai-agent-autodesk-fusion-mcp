"""What the two model servers (Ollama and llama-server) share: one cancellable HTTP request and the errors."""
import http.client
import json
import socket
import threading
import urllib.parse


class ModelServerError(Exception):
    """The server answered with an error (unknown model, bad request, out of memory...)."""


class ModelServerUnavailable(ModelServerError):
    """The server did not answer at all."""


class ModelServerCancelled(ModelServerError):
    """The chat request was cancelled by cancel()."""


def normalize_url(address, default_port):
    """"host", "host:port" or a full URL as scheme://host:port; the any-address 0.0.0.0 becomes this computer."""
    address = address.strip()
    if "://" not in address:
        address = "http://" + address
    parsed = urllib.parse.urlparse(address)
    hostname = parsed.hostname or "127.0.0.1"
    if hostname in ("0.0.0.0", "::"):
        hostname = "127.0.0.1"
    return "%s://%s:%d" % (parsed.scheme or "http", hostname, parsed.port or default_port)


def error_text(parsed, status):
    """The message of an error reply: Ollama sends {"error": "text"}, llama-server {"error": {"message": "text"}}."""
    error = parsed.get("error") if isinstance(parsed, dict) else None
    if isinstance(error, dict):
        error = error.get("message")
    return str(error) if error else "HTTP %d" % status


class ModelServer:
    """The app uses a server through chat(), version(), tags(), show() and ps(), in the shape of Ollama's API;
    a subclass for another server translates."""

    name = "Model server"
    is_llama_server = False

    def __init__(self, base_url):
        self.base_url = base_url
        parsed = urllib.parse.urlparse(base_url)
        self.host = parsed.hostname
        self.port = parsed.port
        self.is_https = parsed.scheme == "https"
        self._lock = threading.Lock()
        self._active_connection = None

    def _connection(self, timeout_sec):
        if self.is_https:
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout_sec)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout_sec)

    def _request(self, method, path, body=None, timeout_sec=10, cancel_event=None):
        """One HTTP request. With cancel_event, cancel() can stop it from another thread."""
        connection = self._connection(timeout_sec)
        if cancel_event is not None:
            with self._lock:
                self._active_connection = connection
            if cancel_event.is_set():
                self._forget(connection)
                raise ModelServerCancelled("cancelled")
        try:
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Content-Type": "application/json"} if data is not None else {}
            connection.request(method, path, body=data, headers=headers)
            response = connection.getresponse()
            raw = response.read().decode("utf-8", errors="replace")
            status = response.status
        except (OSError, http.client.HTTPException) as error:
            if cancel_event is not None and cancel_event.is_set():
                raise ModelServerCancelled("cancelled") from None
            raise ModelServerUnavailable("%s at %s did not answer: %s" % (self.name, self.base_url, error)) from None
        finally:
            self._forget(connection)

        if cancel_event is not None and cancel_event.is_set():
            raise ModelServerCancelled("cancelled")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except ValueError:
            parsed = {"error": raw.strip()[:300]}
        if status >= 400:
            raise ModelServerError(error_text(parsed, status))
        return parsed

    def _forget(self, connection):
        with self._lock:
            if self._active_connection is connection:
                self._active_connection = None
        connection.close()

    def cancel(self):
        """Stop the request in flight (the caller sets its cancel_event first): closing the connection
        makes the server stop generating."""
        with self._lock:
            connection = self._active_connection
        if connection is not None and connection.sock is not None:
            try:
                connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def capabilities(show_reply):
    """Capability names from a show() reply, e.g. ['completion', 'tools', 'vision', 'thinking']."""
    found = show_reply.get("capabilities") if isinstance(show_reply, dict) else None
    if not isinstance(found, list):
        return []
    return [str(name) for name in found]
