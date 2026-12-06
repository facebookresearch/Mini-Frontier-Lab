"""verl agent loops used by this recipe (registered through agent_loops.yaml).

* ``bash_env2``  - terminal tasks.  Same prompts, tool and reward as base/bash_agent_loop.py (one ``bash`` tool, the
  mini-swe-agent prompts of /app/harness/mini.yaml, sessions on the terminal environment server, reward = the task's own
  tests), with these differences that bring the rollout closer to how the checkpoint is served:
    - tool calls are only read from the text after ``</think>`` (the serving stack splits the reasoning off before it
      looks for tool calls), with the Qwen3.5 XML parser (``qwen3_coder``);
    - tool output is not cut to verl's default 256 characters (the harness shows up to 10,000 characters);
    - an episode ends after ``BASH_MAX_TURNS`` assistant turns or when its commands have used ``BASH_EXEC_BUDGET``
      seconds (``BASH_EXEC_TIMEOUT`` seconds per command), and is then verified as it stands (this bounds the length
      of a rollout; no wall-clock limit: with the asynchronous trainer an episode is paused during every update);
    - an episode may use the whole sequence budget of the trainer (``prompt_length + response_length`` tokens,
      minus its first prompt and ``BASH_TAIL_RESERVE``), not only ``response_length``; one reply is limited to
      ``BASH_STEP_TOKENS`` tokens.
* ``workplace_env`` - function calling: the NeMo-Gym ``workplace_assistant`` environment (27 tools over five small
  databases) run in-process.  The tool schemas are rendered through the chat template exactly as an OpenAI-style
  ``tools`` list is rendered at serving time; the reward is NeMo-Gym's own check (the databases after the model's
  calls must equal the databases after the reference calls).  Rows with ``extra_info["expect_no_call"]`` are offered
  a tool list that lacks the tools the request needs; there the reward is for ending the turn without any call.

* ``single_capped`` - the single-turn environments (math, code, instruction following): verl's single-turn loop with a
  per-row token limit (``extra_info["max_tokens"]``); it records whether the model ended its turn itself
  (``gen_finished``) for the reward function (rewards_mix.py).

The two tool loops write one JSON line per rollout to $REWARD_LOG.
"""
import asyncio
import json
import logging
import os
import sys
import time
from typing import Any

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, register
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "base"))
import bash_agent_loop as _base  # noqa: E402  base/bash_agent_loop.py, a copy of /app/rl/bash_agent_loop.py
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop  # noqa: E402

logger = logging.getLogger(__file__)
REWARD_LOG = os.environ.get("REWARD_LOG", "/app/rl/logs/rewards.jsonl")
BASH_MAX_TURNS = int(os.environ.get("BASH_MAX_TURNS", "40"))
BASH_EXEC_TIMEOUT = int(os.environ.get("BASH_EXEC_TIMEOUT", "60"))    # seconds per command
BASH_EXEC_BUDGET = float(os.environ.get("BASH_EXEC_BUDGET", "150"))  # seconds of command time per episode
BASH_STEP_TOKENS = int(os.environ.get("BASH_STEP_TOKENS", "8192"))   # tokens of one reply
BASH_TAIL_RESERVE = int(os.environ.get("BASH_TAIL_RESERVE", "512"))  # tokens always left for the last reply
WP_MAX_TURNS = int(os.environ.get("WP_MAX_TURNS", "12"))
GYM_ROOT = os.environ.get("NEMO_GYM_ROOT", "/opt/gym")
THINK_END = "</think>"


def _log(rec):
    try:
        with open(REWARD_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass


class _AfterThinkParser:
    """Wraps a verl tool parser so that only the text after the reasoning block is searched for tool calls."""

    def __init__(self, inner, tokenizer):
        self.inner, self.tokenizer = inner, tokenizer
        self.stop_token_ids = inner.stop_token_ids
        ids = tokenizer.encode(THINK_END, add_special_tokens=False)
        self.think_end_id = ids[0] if len(ids) == 1 else None

    async def extract_tool_calls(self, response_ids, tools=None):
        ids = list(response_ids)
        if self.think_end_id is None or self.think_end_id not in ids:
            # reasoning never closed: the serving stack would return no content and no tool call
            text = self.tokenizer.decode(ids)
            return text, []
        cut = len(ids) - 1 - ids[::-1].index(self.think_end_id)
        head = self.tokenizer.decode(ids[: cut + 1])
        content, calls = await self.inner.extract_tool_calls(ids[cut + 1:], tools)
        return head + content, calls


def _finish(loop, agent_data, reward, extra_fields):
    n_resp = len(agent_data.response_mask)
    response_ids = agent_data.prompt_ids[-n_resp:] if n_resp else []
    prompt_ids = agent_data.prompt_ids[: len(agent_data.prompt_ids) - n_resp]
    # the trainer packs sequences under prompt_length + response_length tokens and asserts that none is longer
    limit = max(1, min(loop.response_length,
                       loop.rollout_config.prompt_length + loop.rollout_config.response_length - len(prompt_ids)))
    ef = dict(agent_data.extra_fields)
    ef.update(extra_fields)
    ef.update({"turn_scores": agent_data.turn_scores, "tool_rewards": agent_data.tool_rewards})
    return AgentLoopOutput(
        prompt_ids=prompt_ids, response_ids=response_ids[:limit],
        response_mask=agent_data.response_mask[:limit],
        response_logprobs=agent_data.response_logprobs[:limit] if agent_data.response_logprobs else None,
        routed_experts=(agent_data.routed_experts[: len(prompt_ids) + limit]
                        if agent_data.routed_experts is not None else None),
        reward_score=reward, num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
        metrics=agent_data.metrics, extra_fields=ef)


async def _drive(loop, agent_data, sampling_params):
    state = AgentState.PENDING
    while state != AgentState.TERMINATED:
        if state == AgentState.PENDING:
            state = await loop._handle_pending_state(agent_data, sampling_params)
        elif state == AgentState.GENERATING:
            state = await loop._handle_generating_state(agent_data, sampling_params)
        elif state == AgentState.PROCESSING_TOOLS:
            state = await loop._handle_processing_tools_state(agent_data)
        else:
            state = AgentState.TERMINATED


# ----------------------------------------------------------------------------------------------------------------------
# terminal tasks
# ----------------------------------------------------------------------------------------------------------------------
class _BashTool(_base.EnvBashTool):
    async def execute(self, instance_id, parameters: dict[str, Any], **kwargs):
        agent_data = kwargs.get("agent_data")
        cmd = str(parameters.get("command", ""))
        if cmd.strip() == _base.SUBMIT:
            agent_data.env_submitted = True
            return ToolResponse(text=_base._observation(0, "")), 0.0, {}
        sid = getattr(agent_data, "env_session", None)
        if not sid:
            return ToolResponse(text=_base._observation(-1, "environment unavailable")), 0.0, {}
        t0 = time.monotonic()
        r = await _base._post("/exec", {"session": sid, "command": cmd, "timeout": BASH_EXEC_TIMEOUT},
                              timeout=BASH_EXEC_TIMEOUT + 120)
        agent_data.env_exec_sec = getattr(agent_data, "env_exec_sec", 0.0) + time.monotonic() - t0
        agent_data.env_n_exec = getattr(agent_data, "env_n_exec", 0) + 1
        if "error" in r:
            return ToolResponse(text=_base._observation(-1, "environment error: " + r["error"])), 0.0, {}
        return ToolResponse(text=_base._observation(r["returncode"], r["output"])), 0.0, {}


_BASH_TOOL = None


def _bash_tool():
    global _BASH_TOOL
    if _BASH_TOOL is None:
        _BASH_TOOL = _BashTool()
    return _BASH_TOOL


@register("bash_env2")
class BashEnv2AgentLoop(ToolAgentLoop):
    def __init__(self, *args, **kwargs):
        kwargs.pop("tools", None)
        super().__init__(*args, tools=None, **kwargs)
        tool = _bash_tool()
        self.tools = {"bash": tool}
        self.tool_schemas = [tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True)]
        self.tool_parser = _AfterThinkParser(ToolParser.get_tool_parser("qwen3_coder", self.tokenizer), self.tokenizer)
        self.max_assistant_turns = BASH_MAX_TURNS
        self.max_parallel_calls = 1
        self.max_tool_response_length = 20000  # the observation template already limits output to 10,000 characters

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        state = await super()._handle_pending_state(agent_data, sampling_params)
        # An episode may use all of the sequence budget that its first prompt leaves (the trainer's limit is
        # prompt_length + response_length tokens per sequence), not only response_length: terminal prompts are
        # short, and the evaluation harness gives an episode far more context than one reply.
        total = self.rollout_config.prompt_length + self.rollout_config.response_length
        self.response_length = max(1024, total - len(agent_data.prompt_ids) - BASH_TAIL_RESERVE)
        return state

    async def _handle_generating_state(self, agent_data: AgentData, sampling_params: dict[str, Any],
                                       ignore_termination: bool = False) -> AgentState:
        total = self.rollout_config.prompt_length + self.rollout_config.response_length
        sp = dict(sampling_params)
        sp["max_tokens"] = max(1, min(BASH_STEP_TOKENS, total - len(agent_data.prompt_ids)))
        return await super()._handle_generating_state(agent_data, sp, ignore_termination)

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        state = await super()._handle_processing_tools_state(agent_data)
        if getattr(agent_data, "env_submitted", False):
            return AgentState.TERMINATED
        if getattr(agent_data, "env_exec_sec", 0.0) > BASH_EXEC_BUDGET:
            # keeps a rollout step bounded: an episode whose commands used up its time ends here and is verified as is
            return AgentState.TERMINATED
        return state

    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput:
        extra = kwargs.get("extra_info") or {}
        t0 = time.monotonic()
        r = {"error": "not started"}
        for _ in range(3):
            r = await _base._post("/reset", {"suite": extra["suite"], "task": extra["task"]}, timeout=900)
            if "error" not in r:
                break
        t_reset = time.monotonic() - t0
        if "error" in r:
            instr, sid = "(the task environment failed to start; submit at once)", None
        else:
            instr, sid = r["instruction"], r["session"]
        messages = [{"role": "system", "content": _base.SYSTEM},
                    {"role": "user", "content": _base.INSTANCE.format(task=instr)}]
        agent_data = AgentData(messages=messages, image_data=None, video_data=None, audio_data=None,
                               mm_processor_kwargs=None, metrics={},
                               request_id=self._make_request_id(priority, self.rollout_config.full_determinism),
                               tools_kwargs={})
        agent_data.env_session = sid
        agent_data.env_t0 = t0
        agent_data._active_tools = self.tools
        agent_data._active_tool_schemas = self.tool_schemas
        reward, t_verify = 0.0, 0.0
        try:
            await _drive(self, agent_data, sampling_params)
        finally:
            if sid:
                t1 = time.monotonic()
                v = await _base._post("/verify", {"session": sid}, timeout=900)
                t_verify = time.monotonic() - t1
                reward = float(v.get("reward", 0.0)) if "error" not in v else 0.0
                await _base._post("/close", {"session": sid}, timeout=300)
        exec_sec, n_exec = getattr(agent_data, "env_exec_sec", 0.0), getattr(agent_data, "env_n_exec", 0)
        submitted = bool(getattr(agent_data, "env_submitted", False))
        wall = time.monotonic() - t0
        _log({"t": round(time.time(), 2), "env": "terminal_" + str(extra.get("suite")), "score": reward,
              "index": extra.get("index"), "step": extra.get("step"), "task": extra.get("task"),
              "turns": agent_data.assistant_turns,
              "n_exec": n_exec, "submitted": submitted, "budget": self.response_length,
              "resp_tokens": len(agent_data.response_mask), "reset_sec": round(t_reset, 2),
              "exec_sec": round(exec_sec, 2), "verify_sec": round(t_verify, 2), "wall_sec": round(wall, 2),
              "weights": agent_data.extra_fields.get("min_global_steps")})
        return _finish(self, agent_data, reward, {
            "env_reset_sec": t_reset, "env_verify_sec": t_verify, "env_exec_sec": exec_sec, "env_n_exec": n_exec,
            "env_submitted": submitted, "env_wall_sec": wall})


# ----------------------------------------------------------------------------------------------------------------------
# function calling (NeMo-Gym workplace_assistant, in-process)
# ----------------------------------------------------------------------------------------------------------------------
_WP = {}


def _wp():
    """The NeMo-Gym workplace_assistant tool implementations and its state-comparison check."""
    if not _WP:
        if GYM_ROOT not in sys.path:
            sys.path.insert(0, GYM_ROOT)
        from resources_servers.workplace_assistant import utils as wp_utils
        _WP["get_tools"], _WP["is_correct"] = wp_utils.get_tools, wp_utils.is_correct
        _WP["toolkits"] = ["email", "calendar", "analytics", "project_management", "customer_relationship_manager"]
    return _WP


def chat_tools(responses_tools):
    """Responses-API tool list (the dataset rows) -> the chat-completions ``tools`` list the checkpoint is served with."""
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                               "parameters": t.get("parameters") or {"type": "object", "properties": {}}}}
            for t in responses_tools]


class _WpTool(BaseTool):
    def __init__(self, schema: dict):  # no BaseTool.__init__: it prints every schema
        self.config = {}
        self.tool_schema = OpenAIFunctionToolSchema.model_validate(schema)
        self.name = self.tool_schema.function.name

    async def execute(self, instance_id, parameters: dict[str, Any], **kwargs):
        agent_data = kwargs.get("agent_data")
        args = {k: v for k, v in parameters.items() if v is not None}
        agent_data.wp_calls.append({"name": self.name, "arguments": json.dumps(args)})
        try:
            out = agent_data.wp_env["functions"][self.name](**args)
        except Exception as e:  # noqa: BLE001  (the NeMo-Gym server returns the error to the model in the same way)
            out = f"Error executing tool '{self.name}': {e}"
        return ToolResponse(text=out if isinstance(out, str) else json.dumps(out, default=str)), 0.0, {}


@register("workplace_env")
class WorkplaceAgentLoop(ToolAgentLoop):
    def __init__(self, *args, **kwargs):
        kwargs.pop("tools", None)
        super().__init__(*args, tools=None, **kwargs)
        self.tool_parser = _AfterThinkParser(ToolParser.get_tool_parser("qwen3_coder", self.tokenizer), self.tokenizer)
        self.max_assistant_turns = WP_MAX_TURNS
        self.max_parallel_calls = 8
        self.max_tool_response_length = 8000

    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput:
        extra = kwargs.get("extra_info") or {}
        wp = _wp()
        t0 = time.monotonic()
        schemas = json.loads(extra["tools"])
        tools = {s["function"]["name"]: _WpTool(s) for s in schemas}
        messages = [{"role": m["role"], "content": m["content"]} for m in kwargs["raw_prompt"]]
        agent_data = AgentData(messages=messages, image_data=None, video_data=None, audio_data=None,
                               mm_processor_kwargs=None, metrics={},
                               request_id=self._make_request_id(priority, self.rollout_config.full_determinism),
                               tools_kwargs={})
        loop = asyncio.get_running_loop()
        agent_data.wp_env = await loop.run_in_executor(None, wp["get_tools"], wp["toolkits"])
        agent_data.wp_calls = []
        agent_data._active_tools = tools
        agent_data._active_tool_schemas = schemas
        await _drive(self, agent_data, sampling_params)
        ground_truth = json.loads(extra["ground_truth"])
        try:
            ok = await loop.run_in_executor(None, wp["is_correct"], list(agent_data.wp_calls), ground_truth, None)
        except Exception as e:  # noqa: BLE001
            logger.warning("workplace check failed: %s", e)
            ok = False
        # the task must also have been brought to an end: a final reply without a tool call, inside the budgets
        text = self.tokenizer.decode(agent_data.response_ids) if agent_data.response_ids else ""
        ended = (not agent_data.tool_calls) and THINK_END in text and len(agent_data.response_mask) < self.response_length
        if _as_int(extra.get("expect_no_call")) == 1:
            # "workplace_missing" rows: the tools the request needs are not offered, so the right move is to call
            # nothing and say so (cf. the reference state check, which a wrong or needless write also fails)
            env, reward = "workplace_missing", 1.0 if (ended and not agent_data.wp_calls) else 0.0
        else:
            env, reward = "workplace", 1.0 if (ok and ended) else 0.0
        _log({"t": round(time.time(), 2), "env": env, "score": reward, "state_ok": bool(ok), "ended": bool(ended),
              "index": extra.get("index"), "step": extra.get("step"), "id": extra.get("key"),
              "category": extra.get("category"),
              "turns": agent_data.assistant_turns,
              "n_calls": len(agent_data.wp_calls), "n_ref_calls": len(ground_truth),
              "resp_tokens": len(agent_data.response_mask), "wall_sec": round(time.monotonic() - t0, 2),
              "weights": agent_data.extra_fields.get("min_global_steps")})
        return _finish(self, agent_data, reward, {"wp_state_ok": bool(ok), "wp_ended": bool(ended),
                                                  "wp_n_calls": len(agent_data.wp_calls)})


# ----------------------------------------------------------------------------------------------------------------------
# single-turn environments
# ----------------------------------------------------------------------------------------------------------------------
def _as_int(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return int(v) if v == v and v > 0 else None


@register("single_capped")
class CappedSingleTurnAgentLoop(SingleTurnAgentLoop):
    """verl's single-turn loop with a per-row token limit; records whether the model ended its turn itself."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        end = {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}
        end.add(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.end_ids = {i for i in end if isinstance(i, int) and i >= 0}

    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput:
        sp = dict(sampling_params)
        cap = _as_int((kwargs.get("extra_info") or {}).get("max_tokens"))
        if cap:
            sp["max_tokens"] = min(cap, self.response_length)
        out = await super().run(sp, priority=priority, **kwargs)
        ids = list(out.response_ids)
        out.extra_fields["gen_finished"] = bool(ids) and int(ids[-1]) in self.end_ids
        out.extra_fields["gen_tokens"] = len(ids)
        return out
