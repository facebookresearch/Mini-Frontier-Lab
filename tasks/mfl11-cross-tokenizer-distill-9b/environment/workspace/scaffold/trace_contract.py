"""Training-only, exact-token episode records and causal scoring batches.

No tokenizer, model, network, container or provider is invoked here. Capture
the upstream engine's IDs and logprobs before the evaluation relay discards
them. Never reconstruct these fields from parsed messages or decoded text.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from typing import Mapping, Sequence

SCHEMA = "opd.agentic_turn_trace/v1"
CAPTURE_SOURCE = "raw_engine_fields_before_relay"


class TraceError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise TraceError(message)


def hash_string(value, name):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None,
            name + " must be a lowercase SHA256")


def token_ids(values, name, allow_empty=False):
    require(values is not None and isinstance(values, (list, tuple)), name + " are required")
    result = tuple(values)
    require(allow_empty or len(result) > 0, name + " cannot be empty")
    require(all(type(value) is int and value >= 0 for value in result), name + " must be nonnegative integer IDs")
    return result


def logprobs(values, name):
    require(values is not None and isinstance(values, (list, tuple)), name + " are required")
    require(all(type(value) in (int, float) and math.isfinite(value) and -9999 < value <= 1e-6 for value in values),
            name + " must contain finite log probabilities, not HTTP missing/clamped sentinels")
    return tuple(float(value) for value in values)


@dataclass(frozen=True)
class PolicyIdentity:
    # Must come from trusted loaded-weight state, not just request.model.
    version: str
    weights_manifest_sha256: str
    tokenizer_sha256: str
    renderer_sha256: str

    def validate(self):
        require(isinstance(self.version, str) and bool(self.version), "policy version is required")
        for name in ("weights_manifest_sha256", "tokenizer_sha256", "renderer_sha256"):
            hash_string(getattr(self, name), name)


@dataclass(frozen=True)
class Sampling:
    seed: int
    max_new_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    distribution_transform: str = "none"
    logprob_space: str = "raw_model"

    def validate(self):
        require(type(self.seed) is int and self.seed >= 0, "request seed must be recorded")
        require(type(self.max_new_tokens) is int and self.max_new_tokens > 0, "max_new_tokens must be positive")
        # This first pilot deliberately supports only unwarped on-policy draws.
        require(self.temperature == 1.0 and self.top_p == 1.0 and self.top_k in (-1, 0)
                and self.min_p == 0.0 and self.presence_penalty == 0.0
                and self.frequency_penalty == 0.0 and self.repetition_penalty == 1.0
                and self.distribution_transform == "none" and self.logprob_space == "raw_model",
                "pilot requires unwarped T=1, top_p=1, top_k off, raw-model behavior logprobs")


@dataclass(frozen=True)
class PromptSpan:
    """Optional audit annotation; all prompt tokens are masked regardless."""
    start: int
    end: int
    role: str


@dataclass(frozen=True)
class TurnTrace:
    schema: str
    purpose: str
    episode_id: str
    turn_index: int
    request_id: str
    environment_id: str
    screening_receipt_sha256: str
    policy: PolicyIdentity
    sampling: Sampling
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    old_policy_logprobs: tuple[float, ...]
    finish_reason: str
    finish_reason_source: str
    stop_reason: int | str | None
    capture_source: str
    parser_name: str
    parser_status: str
    # JSON is stored canonically and immutably. It never defines token targets.
    delivered_message_json: str
    prompt_spans: tuple[PromptSpan, ...] = ()

    def validate(self):
        require(self.schema == SCHEMA and self.purpose == "training", "not a training trace")
        require(bool(self.episode_id) and bool(self.request_id) and bool(self.environment_id), "missing trace identity")
        require(type(self.turn_index) is int and self.turn_index >= 0, "invalid turn index")
        hash_string(self.screening_receipt_sha256, "screening_receipt_sha256")
        self.policy.validate()
        self.sampling.validate()
        token_ids(self.prompt_token_ids, "prompt_token_ids")
        token_ids(self.generated_token_ids, "generated_token_ids", allow_empty=True)
        logprobs(self.old_policy_logprobs, "old_policy_logprobs")
        require(len(self.generated_token_ids) == len(self.old_policy_logprobs), "generated IDs/logprobs length mismatch")
        require(len(self.generated_token_ids) <= self.sampling.max_new_tokens, "response exceeds recorded generation limit")
        require(self.capture_source == CAPTURE_SOURCE, "IDs must originate from raw engine fields, not retokenization")
        require(self.finish_reason in ("stop", "length", "tool_calls", "error"), "invalid finish reason")
        require(self.finish_reason_source in ("chat_api", "engine"), "invalid finish reason source")
        require(self.stop_reason is None or type(self.stop_reason) in (int, str), "invalid stop reason")
        require(self.parser_status in ("ok", "error"), "invalid parser status")
        require(isinstance(self.parser_name, str) and bool(self.parser_name), "parser identity is required")
        try:
            message = json.loads(self.delivered_message_json)
            require(isinstance(message, dict) and message.get("role") == "assistant", "invalid delivered assistant message")
            require(canonical(message) == self.delivered_message_json, "message JSON is not canonical")
        except (ValueError, TypeError) as exc:
            raise TraceError("invalid delivered message JSON") from exc
        if self.prompt_spans:
            next_start = 0
            for span in self.prompt_spans:
                require(type(span.start) is int and type(span.end) is int and span.start == next_start
                        and span.start < span.end <= len(self.prompt_token_ids), "prompt spans must partition the actual prompt")
                require(span.role in ("system", "user", "assistant", "tool", "template"), "invalid prompt span role")
                next_start = span.end
            require(next_start == len(self.prompt_token_ids), "prompt spans do not cover actual prompt")

    def to_dict(self):
        return asdict(self)

    @property
    def trace_sha256(self):
        return sha256(self.to_dict())

    @property
    def prompt_sha256(self):
        return sha256(self.prompt_token_ids)


def capture_turn(*, episode_id, turn_index, request_id, environment_id,
                 screening_receipt_sha256, policy, sampling, prompt_token_ids,
                 generated_token_ids, old_policy_logprobs, finish_reason,
                 delivered_message, parser_name, parser_status="ok", prompt_spans=(),
                 capture_source=CAPTURE_SOURCE, finish_reason_source="chat_api", stop_reason=None):
    """Called on retained raw upstream fields; there is no text fallback."""
    trace = TurnTrace(
        schema=SCHEMA, purpose="training", episode_id=episode_id, turn_index=turn_index,
        request_id=request_id, environment_id=environment_id,
        screening_receipt_sha256=screening_receipt_sha256, policy=policy, sampling=sampling,
        prompt_token_ids=token_ids(prompt_token_ids, "prompt_token_ids"),
        generated_token_ids=token_ids(generated_token_ids, "generated_token_ids", allow_empty=True),
        old_policy_logprobs=logprobs(old_policy_logprobs, "old_policy_logprobs"),
        finish_reason=finish_reason, finish_reason_source=finish_reason_source, stop_reason=stop_reason,
        capture_source=capture_source, parser_name=parser_name,
        parser_status=parser_status, delivered_message_json=canonical(delivered_message),
        prompt_spans=tuple(prompt_spans),
    )
    trace.validate()
    return trace


def load_trace(record):
    """Fail closed on unknown/missing fields rather than silently repair data."""
    try:
        value = dict(record)
        value["policy"] = PolicyIdentity(**value["policy"])
        value["sampling"] = Sampling(**value["sampling"])
        for key in ("prompt_token_ids", "generated_token_ids", "old_policy_logprobs"):
            value[key] = tuple(value[key])
        value["prompt_spans"] = tuple(PromptSpan(**span) for span in value.get("prompt_spans", ()))
        trace = TurnTrace(**value)
        trace.validate()
        return trace
    except (KeyError, TypeError) as exc:
        raise TraceError("missing or unknown trace fields") from exc


def build_scoring_batch(traces: Sequence[TurnTrace], *, expected_policy: PolicyIdentity,
                        allowed_environments: Mapping[str, str],
                        token_alignment_receipt_sha256: str, teacher_vocab_size: int,
                        pad_token_id: int, max_sequence_length: int = 32768,
                        allow_empty_targets: bool = False):
    """Right-pad exact per-turn contexts; target only that turn's assistant IDs.

    prediction_positions[b][j] indexes logits for target_ids[b][j]. In
    particular the first response token is predicted at prompt_length - 1.
    labels follow normal HF convention (shift ONCE inside causal LM loss);
    causal_loss_mask instead already indexes logits[:, :-1, :]. Do not
    shift prediction_positions or causal_loss_mask a second time.
    """
    require(bool(traces), "empty batch")
    expected_policy.validate()
    hash_string(token_alignment_receipt_sha256, "token_alignment_receipt_sha256")
    require(type(teacher_vocab_size) is int and teacher_vocab_size > 0, "invalid teacher vocab size")
    require(type(pad_token_id) is int and 0 <= pad_token_id < teacher_vocab_size, "invalid pad token")
    require(type(max_sequence_length) is int and max_sequence_length > 1, "invalid sequence limit")
    seen_requests, seen_turns, seen_seeds = set(), set(), set()
    for trace in traces:
        trace.validate()
        require(trace.policy == expected_policy, "stale or mismatched policy/tokenizer/renderer")
        require(allowed_environments.get(trace.environment_id) == trace.screening_receipt_sha256,
                "environment is not cleared by the supplied training receipt")
        require(allow_empty_targets or trace.generated_token_ids, "turn has no assistant target tokens")
        require(trace.finish_reason != "error", "engine error turn cannot enter scoring batch")
        require(trace.request_id not in seen_requests, "duplicate request")
        turn = (trace.episode_id, trace.turn_index)
        require(turn not in seen_turns, "duplicate episode turn")
        require(trace.sampling.seed not in seen_seeds, "request seed reused within rollout batch")
        seen_requests.add(trace.request_id)
        seen_turns.add(turn)
        seen_seeds.add(trace.sampling.seed)
        ids = trace.prompt_token_ids + trace.generated_token_ids
        require(len(ids) <= max_sequence_length, "sequence overflow: do not silently truncate teacher context")
        require(all(token < teacher_vocab_size for token in ids), "token outside teacher vocabulary")
    max_length = max(len(t.prompt_token_ids) + len(t.generated_token_ids) for t in traces)
    max_response = max(len(t.generated_token_ids) for t in traces)
    rows = []
    for trace in traces:
        p, r = len(trace.prompt_token_ids), len(trace.generated_token_ids)
        actual = trace.prompt_token_ids + trace.generated_token_ids
        length = len(actual)
        # A later prompt can re-render previous turns; never splice traces.
        labels = [-100] * p + list(trace.generated_token_ids) + [-100] * (max_length - length)
        rows.append({
            "episode_id": trace.episode_id, "turn_index": trace.turn_index, "request_id": trace.request_id,
            "trace_sha256": trace.trace_sha256, "prompt_sha256": trace.prompt_sha256,
            "prompt_length": p, "response_length": r,
            "input_ids": list(actual) + [pad_token_id] * (max_length - length),
            "attention_mask": [1] * length + [0] * (max_length - length),
            "position_ids": list(range(length)) + [0] * (max_length - length),
            "labels": labels,
            "token_loss_mask": [int(label != -100) for label in labels],
            "causal_loss_mask": [int(label != -100) for label in labels[1:]],
            "target_ids": list(trace.generated_token_ids) + [pad_token_id] * (max_response - r),
            "prediction_positions": list(range(p - 1, p + r - 1)) + [0] * (max_response - r),
            "target_mask": [1] * r + [0] * (max_response - r),
            "old_policy_logprobs": list(trace.old_policy_logprobs) + [0.0] * (max_response - r),
        })
    return {"schema": "opd.assistant_scoring_batch/v1", "policy": asdict(expected_policy),
            "token_alignment_receipt_sha256": token_alignment_receipt_sha256,
            "teacher_vocab_size": teacher_vocab_size, "max_sequence_length": max_sequence_length,
            "normalization": "sum_loss_over_all_valid_assistant_tokens_divided_by_valid_token_count",
            "valid_assistant_tokens": sum(len(t.generated_token_ids) for t in traces), "rows": rows}


def bind_teacher_scores(trace: TurnTrace, *, teacher_weights_manifest_sha256,
                        prompt_token_ids, generated_token_ids, teacher_logprobs):
    """Bind selected teacher probabilities to exactly the captured context."""
    trace.validate()
    hash_string(teacher_weights_manifest_sha256, "teacher_weights_manifest_sha256")
    require(token_ids(prompt_token_ids, "scored prompt IDs") == trace.prompt_token_ids,
            "teacher context differs from rollout prompt")
    require(token_ids(generated_token_ids, "scored target IDs") == trace.generated_token_ids,
            "teacher targets differ from rollout generation")
    values = logprobs(teacher_logprobs, "teacher_logprobs")
    require(len(values) == len(trace.generated_token_ids), "teacher score length mismatch")
    return {"trace_sha256": trace.trace_sha256, "prompt_sha256": trace.prompt_sha256,
            "teacher_weights_manifest_sha256": teacher_weights_manifest_sha256,
            "teacher_logprobs": list(values),
            "sampled_reverse_kl_log_ratio": [old - teacher for old, teacher in zip(trace.old_policy_logprobs, values)]}


def select_teacher_prompt_scores(trace: TurnTrace, *, teacher_weights_manifest_sha256,
                                 submitted_token_ids, prompt_logprobs):
    """Select response scores from vLLM token-endpoint prompt_logprobs.

    prompt_logprobs[i] scores submitted_token_ids[i], unlike a dense model's
    logits[i], which predicts token i+1. The first response score is at
    index len(prompt), not len(prompt)-1. Extra scorer generation is ignored
    and must never be appended to submitted_token_ids or learner targets.
    """
    actual = token_ids(submitted_token_ids, "teacher submitted IDs")
    require(actual == trace.prompt_token_ids + trace.generated_token_ids, "teacher submitted IDs differ from captured context")
    require(isinstance(prompt_logprobs, (list, tuple)) and len(prompt_logprobs) == len(actual), "teacher prompt score count mismatch")
    require(prompt_logprobs[0] is None, "teacher position zero must have no causal predecessor")
    scores = []
    for position in range(len(trace.prompt_token_ids), len(actual)):
        entry = prompt_logprobs[position]
        require(isinstance(entry, dict), "teacher target score is missing")
        token = actual[position]
        selected = entry.get(str(token), entry.get(token))
        require(isinstance(selected, dict) and "logprob" in selected, "teacher sampled token is absent from prompt scores")
        scores.append(selected["logprob"])
    return bind_teacher_scores(trace, teacher_weights_manifest_sha256=teacher_weights_manifest_sha256,
                               prompt_token_ids=trace.prompt_token_ids, generated_token_ids=trace.generated_token_ids,
                               teacher_logprobs=scores)
