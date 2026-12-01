import json

from fastapi.testclient import TestClient

from ror.core.agent import Assistant, Flags
from ror.core.api import create_app
from ror.core.tools import ToolBox
from ror.lab.run import Env


def test_conversation_streams_steps(small_env: Env) -> None:
    t = small_env.trained
    bot = Assistant(small_env.source, ToolBox(small_env.source), small_env.model, t.intent_model, t.retriever, t.gate, small_env.monitor, small_env.pcfg, Flags())
    c = next(c for c in small_env.world.month if c.primary is not None and not c.truth.vague)
    app = create_app(bot, [], on_start=lambda cid, mid: small_env.model.register(cid, c, small_env.world.orders))
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    cid = client.post("/v1/conversations", json={"member_id": c.member.member_id, "now": c.day}).json()["conversation_id"]
    r = client.post(f"/v1/conversations/{cid}/messages", json={"text": c.text})
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["type"] == "done"
    assert {"intent", "ask", "handoff", "reply", "policy"} & {e["type"] for e in events}
    assert client.post("/v1/conversations/nope/messages", json={"text": "hi"}).status_code == 404
    assert "ror_events_total" in client.get("/metrics").text
