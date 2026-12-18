"""The spans of an agent run, named as the OpenTelemetry GenAI semantic conventions name them: invoke_agent, chat and execute_tool.
No database, no network, no waits."""
import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from fakeco import config, faults, telemetry
from fakeco.agents import loop, tools
from fakeco.agents.loop import ToolResult
from fakeco.model import jd

BASE = {"gen_ai.conversation.id": "conv-1", "gen_ai.provider.name": "anthropic", "app.customer.id": "CUS-0007", "app.customer.name": "Customer 7"}
QUESTION = "Where does ticket TKT-1A2B3C4D stand?"
TIMEOUT = "tool check_ticket did not finish within 8000 ms"


@pytest.fixture
def spans(monkeypatch):
    out, tp = InMemorySpanExporter(), TracerProvider()
    tp.add_span_processor(telemetry.RunAttributes())
    tp.add_span_processor(SimpleSpanProcessor(out))
    monkeypatch.setattr(telemetry, "tracer", lambda: tp.get_tracer("test"))
    monkeypatch.setenv("FAKECO_MODEL_SPEED", "0")

    async def no_faults(name):
        return None
    monkeypatch.setattr(faults, "get", no_faults)
    return out


def ticket_run(monkeypatch, answer):
    """A TicketSpecialist run for QUESTION, with `answer(tool name, arguments)` as what the tool returns."""
    async def backend(name, args):
        return answer(name, args)
    monkeypatch.setattr(tools, "backend", backend)
    return asyncio.run(loop.run(tools.specialist("ticket-specialist"), [{"role": "user", "content": QUESTION}], BASE))


def completed(name, args):
    r = {"ticket_id": args["ticket_id"], "kind": "transfer", "state": "completed"}
    return ToolResult(jd(r), data=r)


def named(spans, prefix):
    return sorted((s for s in spans.get_finished_spans() if s.name.startswith(prefix)), key=lambda s: s.start_time)


def test_a_run_is_an_agent_span_with_a_chat_span_per_model_call_and_a_tool_span_per_tool_call(spans, monkeypatch):
    res = ticket_run(monkeypatch, completed)
    model = config.model_for("TicketSpecialist")
    [agent], chats, [tool] = named(spans, "invoke_agent "), named(spans, "chat "), named(spans, "execute_tool ")
    assert res.answer.startswith("Good news") and res.span_context.span_id == agent.context.span_id
    assert agent.name == "invoke_agent TicketSpecialist" and tool.name == "execute_tool check_ticket" and [c.name for c in chats] == [f"chat {model}"] * 2
    for s in (agent, tool, *chats):
        assert (s.attributes["gen_ai.conversation.id"], s.attributes["app.customer.id"], s.attributes["gen_ai.agent.name"]) == ("conv-1", "CUS-0007", "TicketSpecialist")
        assert s.status.status_code == StatusCode.UNSET
    assert all(s.parent.span_id == agent.context.span_id for s in (tool, *chats))
    assert agent.attributes["gen_ai.operation.name"] == "invoke_agent" and agent.attributes["app.agent.outcome"] == "ok"
    assert tool.attributes["gen_ai.operation.name"] == "execute_tool" and tool.attributes["gen_ai.tool.call.id"].startswith("toolu_")
    for c in chats:
        assert c.attributes["gen_ai.operation.name"] == "chat" and c.attributes["gen_ai.request.model"] == c.attributes["gen_ai.response.model"] == model
        assert c.attributes["gen_ai.usage.input_tokens"] > 0 and c.attributes["gen_ai.usage.output_tokens"] > 0
    assert [c.attributes["gen_ai.response.finish_reasons"] for c in chats] == [("tool_use",), ("end_turn",)]
    posts = named(spans, "POST")   # the provider's HTTP requests: not GenAI spans, but they carry the customer too
    assert len(posts) == 2 and all(p.attributes["app.customer.id"] == "CUS-0007" for p in posts)
    assert {p.parent.span_id for p in posts} == {c.context.span_id for c in chats}


def test_a_failed_tool_call_and_a_rejected_model_call_say_why(spans, monkeypatch):
    res = ticket_run(monkeypatch, lambda name, args: ToolResult(f"ToolTimeoutError: {TIMEOUT}", error=("ToolTimeoutError", TIMEOUT), outcome="tool_timeout_recovered"))
    [agent], [tool] = named(spans, "invoke_agent "), named(spans, "execute_tool ")
    assert res.outcome == "tool_timeout_recovered"
    assert tool.status.status_code == StatusCode.ERROR and tool.attributes["error.type"] == "ToolTimeoutError" and tool.attributes["app.tool.outcome"] == "tool_timeout_recovered"
    assert agent.status.status_code == StatusCode.UNSET and agent.attributes["app.agent.outcome"] == "tool_timeout_recovered"   # the agent still answered

    spans.clear()
    monkeypatch.setattr(config, "CONTEXT_LIMIT_TOKENS", 10)   # every request is too long
    res = ticket_run(monkeypatch, completed)
    [agent], [chat] = named(spans, "invoke_agent "), named(spans, "chat ")
    assert res.error[0] == "ContextWindowExceededError"
    for s in (agent, chat):
        assert s.status.status_code == StatusCode.ERROR and s.attributes["error.type"] == "ContextWindowExceededError"
    assert "gen_ai.usage.input_tokens" not in chat.attributes   # a rejected request uses no tokens
