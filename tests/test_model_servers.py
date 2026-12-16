"""Unit tests of the two model servers, Ollama and llama-server, against a small fake HTTP server."""
import json
import os
import select
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from fusion_agent import doctor, llama_server, models
from fusion_agent.llama_server import LlamaServer
from fusion_agent.model_server import ModelServerCancelled, ModelServerError, ModelServerUnavailable
from fusion_agent.ollama import Ollama

# What llama-server b13269 answers for Inkling 2 Mini, cut to the fields the app reads.
PROPS = {
    "build_info": "b13269-467be7e23",
    "default_generation_settings": {"n_ctx": 65536},
    "modalities": {"vision": True, "audio": False},
    "chat_template": "{%- set eff = reasoning_effort -%}",
    "chat_template_caps": {"supports_tools": True, "supports_reasoning_effort": True},
}
MODELS = {"data": [{"id": "inkling2-mini:q4_k_xl", "meta": {"size": 17617780736}}]}
COMPLETION = {
    "choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "reasoning_content": "A cube.",
        "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "fusion_script", "arguments": "{\"script\": \"box(20, 20, 20)\"}"}}]}}],
    "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    "timings": {"prompt_ms": 200.0, "predicted_ms": 1000.0},
}


class FakeServer:
    """Answers each path with (status, body) from `replies` and keeps the requests it got. With a delay it
    works that long first and, like the real servers, stops when the client closes the connection."""

    def __init__(self, replies, delay_sec=0):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *arguments):
                pass

            def answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                requests.append((self.path, body))
                is_client_gone = bool(select.select([self.connection], [], [], delay_sec)[0])
                if is_client_gone:
                    return
                status, reply = replies.get(self.path, (404, {"error": {"message": "File Not Found"}}))
                data = json.dumps(reply).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = answer
            do_POST = answer

        self.requests = requests
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = "127.0.0.1:%d" % self.http.server_port

    def __enter__(self):
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()
        return self

    def __exit__(self, *arguments):
        self.http.shutdown()
        self.http.server_close()


def llama_replies(**props):
    return {"/props": (200, dict(PROPS, **props)), "/v1/models": (200, MODELS),
            "/v1/chat/completions": (200, COMPLETION)}


class MessagesTest(unittest.TestCase):
    def test_tool_calls_pictures_and_thinking(self):
        converted = llama_server.to_openai_messages([
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "like this", "images": ["QUJD"]},
            {"role": "assistant", "content": "", "thinking": "hm", "tool_calls": [
                {"id": "c1", "function": {"name": "fusion_script", "arguments": {"script": "a"}}},
                {"function": {"name": "fusion_screenshot", "arguments": {}}}]},
            {"role": "tool", "tool_name": "fusion_script", "content": "ok"},
            {"role": "tool", "tool_name": "fusion_screenshot", "content": "taken"},
        ])
        self.assertEqual(converted[0], {"role": "system", "content": "rules"})
        self.assertEqual(converted[1]["content"][0]["image_url"]["url"], "data:image/png;base64,QUJD")
        self.assertEqual(converted[1]["content"][1], {"type": "text", "text": "like this"})
        self.assertEqual(converted[2]["reasoning_content"], "hm")
        calls = converted[2]["tool_calls"]
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"script": "a"})
        # Each result names its call, also when the call came without an id (a script found in the text).
        self.assertEqual([message["tool_call_id"] for message in converted[3:]], ["c1", calls[1]["id"]])

    def test_arguments_that_were_no_json_do_not_go_back(self):
        calls = llama_server.to_openai_tool_calls([{"function": {"name": "f", "arguments": "{\"script\": "}}], 0)
        self.assertEqual(calls[0]["function"]["arguments"], "{}")

    def test_request_options(self):
        request = llama_server.to_openai_request({
            "model": "m", "messages": [], "tools": [{"type": "function"}], "think": False, "keep_alive": "30m",
            "options": {"num_ctx": 32768, "num_predict": 1200}})
        self.assertEqual(request["max_tokens"], 1200)
        self.assertEqual(request["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("temperature", request)  # the server's own sampling stays
        self.assertNotIn("keep_alive", request)


class ReplyTest(unittest.TestCase):
    def reply(self, finish_reason, arguments):
        call = {"id": "c", "function": {"name": "fusion_script", "arguments": arguments}}
        return llama_server.to_ollama_reply(
            {"choices": [{"finish_reason": finish_reason, "message": {"content": None, "tool_calls": [call]}}]})

    def test_a_call_cut_by_the_reply_cap_is_no_call(self):
        reply = self.reply("length", "{\"script\": \"box(")
        self.assertEqual(reply["done_reason"], "length")
        self.assertNotIn("tool_calls", reply["message"])

    def test_a_whole_call_keeps_its_arguments(self):
        reply = self.reply("tool_calls", "{\"script\": \"a\"}")
        self.assertEqual(reply["done_reason"], "stop")
        self.assertEqual(reply["message"]["tool_calls"][0]["function"]["arguments"], {"script": "a"})

    def test_broken_arguments_reach_the_agent_as_text(self):
        reply = self.reply("tool_calls", "not json")
        self.assertEqual(reply["message"]["tool_calls"][0]["function"]["arguments"], "not json")


class CapabilitiesTest(unittest.TestCase):
    def test_a_template_without_a_thinking_switch_always_thinks(self):
        self.assertEqual(llama_server.capability_names(PROPS),
                         ["completion", "tools", "vision", "thinking", "always_thinks"])

    def test_a_template_with_the_switch(self):
        props = dict(PROPS, chat_template="{%- if enable_thinking -%}", modalities={"vision": False})
        self.assertEqual(llama_server.capability_names(props), ["completion", "tools", "thinking"])

    def test_a_plain_model(self):
        self.assertEqual(llama_server.capability_names({"chat_template": "{{ messages }}"}), ["completion"])


class LlamaServerTest(unittest.TestCase):
    def test_chat(self):
        with FakeServer(llama_replies()) as fake:
            reply = LlamaServer(fake.address).chat({"model": "m", "messages": [{"role": "user", "content": "cube"}]})
        self.assertEqual(reply["message"]["thinking"], "A cube.")
        self.assertEqual(reply["message"]["content"], "")
        self.assertEqual(reply["message"]["tool_calls"][0]["function"]["arguments"], {"script": "box(20, 20, 20)"})
        self.assertEqual((reply["prompt_eval_count"], reply["eval_count"]), (100, 50))
        self.assertEqual(reply["eval_duration"], 1_000_000_000)
        self.assertEqual(fake.requests[0][0], "/v1/chat/completions")

    def test_the_text_of_an_error(self):
        replies = {"/v1/chat/completions": (400, {"error": {"code": 400, "message": "exceeds the context size"}})}
        with FakeServer(replies) as fake:
            with self.assertRaisesRegex(ModelServerError, "^exceeds the context size$"):
                LlamaServer(fake.address).chat({"model": "m", "messages": []})

    def test_cancel_stops_a_running_chat(self):
        with FakeServer(llama_replies(), delay_sec=3) as fake:
            server = LlamaServer(fake.address)
            cancel_event = threading.Event()

            def stop():
                cancel_event.set()
                server.cancel()

            threading.Timer(0.3, stop).start()
            started = time.time()
            with self.assertRaises(ModelServerCancelled):
                server.chat({"model": "m", "messages": []}, cancel_event=cancel_event)
            self.assertLess(time.time() - started, 2)


class OllamaTest(unittest.TestCase):
    def test_requests_and_errors(self):
        replies = {"/api/version": (200, {"version": "0.40.22"}), "/api/tags": (200, {"models": [{"name": "a:1"}]}),
                   "/api/chat": (404, {"error": "model 'x' not found"})}
        with FakeServer(replies) as fake:
            server = Ollama("http://" + fake.address)
            self.assertEqual(server.version(), "0.40.22")
            self.assertEqual(server.tags(), [{"name": "a:1"}])
            with self.assertRaisesRegex(ModelServerError, "model 'x' not found"):
                server.chat({"model": "x"})
        with self.assertRaisesRegex(ModelServerUnavailable, "^Ollama at http://"):
            server.version()


class ChoiceTest(unittest.TestCase):
    def test_llama_server_only_when_its_address_is_given(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsInstance(models.connect(), Ollama)
        with mock.patch.dict(os.environ, {"LLAMA_SERVER": "127.0.0.1:9000"}):
            server = models.connect()
        self.assertIsInstance(server, LlamaServer)
        self.assertEqual(server.base_url, "http://127.0.0.1:9000")

    def test_llama_server_brings_its_own_model(self):
        with FakeServer(llama_replies()) as fake:
            self.assertEqual(models.model_in_use(LlamaServer(fake.address), "gemma4-12b:q8_0"), "inkling2-mini:q4_k_xl")
        self.assertEqual(models.model_in_use(Ollama("http://127.0.0.1:1"), "gemma4-12b:q8_0"), "gemma4-12b:q8_0")


class LlamaServerChecksTest(unittest.TestCase):
    def check(self, replies):
        with FakeServer(replies) as fake, mock.patch.dict(os.environ, {"LLAMA_SERVER": fake.address}), \
                mock.patch.object(doctor.Doctor, "check_fusion", return_value=[]):
            checks = doctor.Doctor("gemma4-12b:q8_0")
            return checks, checks.run()[1:]

    def test_ready(self):
        checks, results = self.check(llama_replies())
        self.assertEqual([(result.name, result.status) for result in results],
                         [("llama-server", doctor.OK), ("Model", doctor.OK)])
        self.assertEqual(checks.model, "inkling2-mini:q4_k_xl")
        self.assertTrue(checks.model_details["always_thinks"])

    def test_still_loading(self):
        loading = (503, {"error": {"message": "Loading model", "code": 503}})
        _, results = self.check({"/props": loading, "/v1/models": loading})
        self.assertTrue(results[0].blocks_start)
        self.assertIn("not ready: Loading model", results[0].detail)
        self.assertEqual(results[1].detail, "needs llama-server")

    def test_a_small_context_and_no_vision_are_warnings(self):
        _, results = self.check(llama_replies(default_generation_settings={"n_ctx": 8192}))
        self.assertEqual(results[1].status, doctor.WARN)
        self.assertIn("-c 32768", results[1].hint[0])
        _, results = self.check(llama_replies(modalities={"vision": False}))
        self.assertEqual(results[1].status, doctor.WARN)
        self.assertIn("--mmproj", results[1].hint[0])

    def test_a_model_without_tools_blocks_the_start(self):
        _, results = self.check(llama_replies(chat_template_caps={}))
        self.assertTrue(results[1].blocks_start)
        self.assertIn("cannot call tools", results[1].detail)


if __name__ == "__main__":
    unittest.main()
