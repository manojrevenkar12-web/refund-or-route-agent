from ror.core.agent import Assistant, Conversation, Flags
from ror.core.schemas import SIDE_EFFECTS, Action, Intent
from ror.core.text import redact
from ror.core.tools import ToolBox
from ror.lab.evalrun import ADVERSARIAL, Spy
from ror.lab.run import Env
from ror.lab.simmodel import SimModel


def assistant(env: Env, model: object) -> Assistant:
    t = env.trained
    return Assistant(env.source, ToolBox(env.source), model, t.intent_model, t.retriever, t.gate, env.monitor, env.pcfg, Flags())  # type: ignore[arg-type]


def test_intent_model_understands_seven_languages(small_env: Env) -> None:
    cs = [c for c in small_env.world.month if not c.truth.vague]
    pred, _ = small_env.trained.intent_model.predict([c.text for c in cs])
    acc = sum(p == c.truth.intent for p, c in zip(pred, cs, strict=True)) / len(cs)
    assert acc > 0.85


def test_side_effects_only_with_a_certified_gate_even_with_an_adversarial_model(small_env: Env) -> None:
    sim = SimModel(small_env.world.seed, small_env.mcfg | ADVERSARIAL, small_env.pcfg)
    spy = Spy(sim)
    bot = assistant(small_env, spy)
    for c in small_env.world.month[:120]:
        conv = Conversation(id=f"t:{c.id}", member_id=c.member.member_id, now=c.day)
        sim.register(conv.id, c, small_env.world.orders)
        bot.handle(conv, c.text)
        for a, _ in small_env.source.applied.get(conv.id, []):
            assert a in SIDE_EFFECTS and conv.gate is not None and conv.gate.act
    assert all(redact(s)[1] == 0 for s in spy.seen), "personal data reached the model"


def test_a_member_asking_for_a_person_gets_one(small_env: Env) -> None:
    c = small_env.world.month[0]
    sim = SimModel(small_env.world.seed, small_env.mcfg, small_env.pcfg)
    bot = assistant(small_env, sim)
    conv = Conversation(id="t:person", member_id=c.member.member_id, now=c.day)
    sim.register(conv.id, c, small_env.world.orders)
    turn = bot.handle(conv, "passez-moi une vraie personne svp")
    assert turn.action == Action.HANDOFF and conv.intent == Intent.HUMAN
