"""Pure CPU accumulator for vLLM 0.23 raw chat response fields.

Use out of band before serve_model.py assembles/drops raw upstream fields.
This is not an HTTP proxy or serving launcher and does not alter delivered
messages. Source semantics are documented in VLLM_API_AUDIT.md.
"""
if __package__:
    from .trace_contract import capture_turn, logprobs, require, token_ids
else:
    from trace_contract import capture_turn, logprobs, require, token_ids


# Merge these fields into TRAINING requests only. Existing evaluation
# sampling/transport remains untouched. n=1 is the deliberately small pilot.
TRAINING_RAW_REQUEST_FIELDS = {
    "return_token_ids": True, "return_tokens_as_token_ids": True,
    "logprobs": True, "top_logprobs": 0, "n": 1, "echo": False,
    "stream_options": {"include_usage": True},
}


class VLLMRawAccumulator:
    def __init__(self):
        self.request_id = None
        self.prompt_ids = None
        self.generated_ids = []
        self.old_logprobs = []
        self.finish_reason = None
        self.stop_reason = None
        self.completion_tokens = None
        self.transport_completion = None

    def feed(self, chunk):
        """Feed every parsed SSE JSON chunk, including empty delta chunks.

        The same method accepts one non-streaming ChatCompletion dictionary.
        SSE [DONE] is transport metadata, not a dictionary to pass here.
        """
        require(isinstance(chunk, dict) and "error" not in chunk, "invalid/error upstream chunk")
        require(self.transport_completion is None, "data arrived after completed transport")
        request_id = chunk.get("id")
        require(isinstance(request_id, str) and bool(request_id), "upstream request ID missing")
        require(self.request_id is None or self.request_id == request_id, "mixed upstream request IDs")
        self.request_id = request_id
        if chunk.get("prompt_token_ids") is not None:
            ids = token_ids(chunk["prompt_token_ids"], "upstream prompt IDs")
            require(self.prompt_ids is None or ids == self.prompt_ids, "prompt IDs changed across chunks")
            self.prompt_ids = ids
        usage = chunk.get("usage")
        if usage is not None:
            count = usage.get("completion_tokens")
            require(type(count) is int and count >= 0, "missing/invalid completion token usage")
            self.completion_tokens = count
        choices = chunk.get("choices")
        require(isinstance(choices, list), "upstream choices missing")
        for choice in choices:
            require(choice.get("index") == 0, "pilot accepts only choice index zero")
            ids_field = choice.get("token_ids")
            logprob_field = choice.get("logprobs")
            entries = logprob_field.get("content") if isinstance(logprob_field, dict) else None
            ids = token_ids(ids_field, "upstream generated IDs", allow_empty=True) if ids_field is not None else ()
            require(entries is None or isinstance(entries, list), "invalid upstream logprobs content")
            entries = entries or []
            require(len(ids) == len(entries), "upstream IDs/logprob entries length mismatch")
            require(not ids or self.finish_reason is None, "tokens arrived after finished completion")
            values = []
            for token, entry in zip(ids, entries):
                require(entry.get("token") == "token_id:" + str(token), "logprob token ID mismatch; do not retokenize text")
                require("logprob" in entry, "sampled logprob missing")
                values.append(entry["logprob"])
            values = logprobs(values, "upstream old-policy logprobs")
            self.generated_ids.extend(ids)
            self.old_logprobs.extend(values)
            if choice.get("finish_reason") is not None:
                require(self.finish_reason is None, "multiple terminal completion chunks")
                self.finish_reason = choice["finish_reason"]
                self.stop_reason = choice.get("stop_reason")

    def finish_transport(self, observed):
        """Call only after seeing SSE [DONE] or a complete nonstream body."""
        require(observed in ("sse_done", "nonstream_complete"), "transport completion must be explicit")
        require(self.finish_reason is not None, "transport ended without terminal completion")
        require(self.transport_completion is None, "transport already completed")
        self.transport_completion = observed

    def capture(self, **metadata):
        require(self.prompt_ids is not None, "rendered prompt token IDs were not captured")
        require(self.finish_reason is not None, "incomplete upstream generation")
        require(self.transport_completion is not None, "SSE DONE or complete nonstream body was not observed")
        require(self.completion_tokens is not None, "final completion usage is required to detect lost chunks")
        require(self.completion_tokens == len(self.generated_ids), "raw token count differs from upstream usage; a chunk may be lost")
        require(self.request_id == metadata.get("request_id"), "metadata/upstream request ID mismatch")
        return capture_turn(prompt_token_ids=self.prompt_ids, generated_token_ids=self.generated_ids,
                            old_policy_logprobs=self.old_logprobs, finish_reason=self.finish_reason,
                            finish_reason_source="chat_api", stop_reason=self.stop_reason, **metadata)
