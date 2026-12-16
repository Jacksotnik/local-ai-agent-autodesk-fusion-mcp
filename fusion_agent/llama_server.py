"""llama.cpp's llama-server as the model server: the app's requests, in the shape of Ollama's API, go to
/v1/chat/completions and the replies come back in the same shape.

llama-server runs the one model it was started with. The model file, the context, the sampling and the reasoning
effort are its start arguments; the app only connects to it.
"""
import json

from fusion_agent.model_server import ModelServer, normalize_url

DEFAULT_PORT = 8080


def to_openai_tool_calls(tool_calls, message_index):
    """Ollama's tool calls in OpenAI's form: the arguments as JSON text and an id on every call."""
    converted = []
    for number, call in enumerate(tool_calls):
        function = call.get("function", {})
        arguments = function.get("arguments")
        if not isinstance(arguments, dict):
            # Text here was no valid JSON (the model was told so); sent back, the server would refuse the conversation.
            arguments = {}
        converted.append({
            "id": call.get("id") or "call_%d_%d" % (message_index, number),
            "type": "function",
            "function": {"name": function.get("name", ""),
                         "arguments": json.dumps(arguments, ensure_ascii=False)},
        })
    return converted


def to_openai_messages(messages):
    """The conversation in OpenAI's form; a tool result names the call it answers."""
    converted = []
    waiting_ids = []
    for index, message in enumerate(messages):
        content = message.get("content") or ""

        if message["role"] == "tool":
            call_id = waiting_ids.pop(0) if waiting_ids else "call_%d" % index
            converted.append({"role": "tool", "tool_call_id": call_id, "name": message.get("tool_name", ""),
                              "content": content})
            continue

        item = {"role": message["role"], "content": content}
        if message.get("images"):
            parts = []
            for image in message["images"]:
                # images.py encodes every picture as PNG.
                parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}})
            parts.append({"type": "text", "text": content})
            item["content"] = parts
        if message.get("thinking"):
            item["reasoning_content"] = message["thinking"]
        if message.get("tool_calls"):
            item["tool_calls"] = to_openai_tool_calls(message["tool_calls"], index)
            waiting_ids = [call["id"] for call in item["tool_calls"]]
        converted.append(item)
    return converted


def to_openai_request(body):
    options = body.get("options") or {}
    request = {"model": body["model"], "messages": to_openai_messages(body["messages"]), "stream": False}
    if body.get("tools"):
        request["tools"] = body["tools"]
    if "num_predict" in options:
        request["max_tokens"] = options["num_predict"]
    if "temperature" in options:
        request["temperature"] = options["temperature"]
    if "think" in body:
        # A template without this switch ignores it (Inkling always thinks).
        request["chat_template_kwargs"] = {"enable_thinking": bool(body["think"])}
    return request


def to_ollama_reply(answer):
    """A chat completion in the shape of Ollama's /api/chat reply, with its counters in nanoseconds."""
    choice = answer["choices"][0]
    message = choice["message"]
    usage = answer.get("usage") or {}
    timings = answer.get("timings") or {}
    is_cut = choice.get("finish_reason") == "length"

    tool_calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        arguments = function.get("arguments")
        try:
            arguments = json.loads(arguments)
        except (TypeError, ValueError):
            if is_cut:
                continue  # a call cut in the middle by the reply cap is no call
        tool_calls.append({"id": call.get("id"), "function": {"name": function.get("name", ""),
                                                              "arguments": arguments}})

    reply_message = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("reasoning_content"):
        reply_message["thinking"] = message["reasoning_content"]
    if tool_calls:
        reply_message["tool_calls"] = tool_calls
    return {
        "message": reply_message,
        "done_reason": "length" if is_cut else "stop",
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "prompt_eval_duration": int(timings.get("prompt_ms", 0) * 1e6),
        "eval_count": usage.get("completion_tokens", 0),
        "eval_duration": int(timings.get("predicted_ms", 0) * 1e6),
    }


def capability_names(props):
    """What the loaded model can do, from a /props reply, in Ollama's names. "always_thinks" is this app's own:
    the chat template has no switch that turns the thinking off."""
    template = str(props.get("chat_template") or "")
    template_caps = props.get("chat_template_caps") or {}
    modalities = props.get("modalities") or {}

    found = ["completion"]
    if template_caps.get("supports_tools"):
        found.append("tools")
    if modalities.get("vision"):
        found.append("vision")
    has_thinking_switch = "enable_thinking" in template
    if has_thinking_switch or template_caps.get("supports_reasoning_effort"):
        found.append("thinking")
        if not has_thinking_switch:
            found.append("always_thinks")
    return found


class LlamaServer(ModelServer):
    name = "llama-server"
    is_llama_server = True

    def __init__(self, address):
        super().__init__(normalize_url(address, DEFAULT_PORT))

    def props(self):
        return self._request("GET", "/props")

    def chat(self, body, cancel_event=None, timeout_sec=900):
        answer = self._request("POST", "/v1/chat/completions", to_openai_request(body), timeout_sec=timeout_sec,
                               cancel_event=cancel_event)
        return to_ollama_reply(answer)

    def version(self):
        return str(self.props().get("build_info") or "")

    def tags(self):
        """The served model as a list of one, like Ollama's installed models."""
        found = []
        for entry in self._request("GET", "/v1/models").get("data", []):
            meta = entry.get("meta") or {}
            found.append({"name": str(entry.get("id") or ""), "size": int(meta.get("size") or 0)})
        return found

    def show(self, model):
        return {"capabilities": capability_names(self.props())}

    def context_size(self):
        """Tokens of context one request gets, or 0 when the server does not tell."""
        settings = self.props().get("default_generation_settings") or {}
        return int(settings.get("n_ctx") or 0)
