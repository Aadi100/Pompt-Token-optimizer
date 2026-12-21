import json

from promptslim.guard import Case, ab_test, auto_optimize, load_cases, render, run_checks
from promptslim.providers import MockProvider, ProviderError, get_provider


def test_render_template_and_system():
    s, u = render("Classify: {email}", Case(vars={"email": "hi"}))
    assert s == "" and u == "Classify: hi"
    s, u = render("You are terse.", Case(input="2+2?"))
    assert s == "You are terse." and u == "2+2?"
    s, u = render("Reply to {input}", Case(input="hello"))
    assert u == "Reply to hello"


def test_checks():
    r = run_checks('{"a": 1}', {"json": True, "json_keys": ["a", "b"], "max_words": 3, "contains": ["1"]})
    assert r["json"] and r["json_key:a"] and not r["json_key:b"] and r["max_words"] and r["contains:1"]
    assert run_checks("Billing", {"one_of": ["billing", "other"]})["one_of"]


def test_guard_accepts_equivalent_prompt():
    orig = "Please, I would like you to classify the email into one of: billing, other. Thank you!"
    opt = "Classify the email into one of: billing, other."
    cases = [Case(input="I was charged twice", checks={"one_of": ["billing", "other"]})] * 3
    rep = ab_test(orig, opt, cases, provider=MockProvider())
    assert rep.accepted, rep.reason
    assert rep.prompt_tokens_optimized < rep.prompt_tokens_original


def test_guard_rejects_when_checks_regress():
    # optimized prompt lost the JSON instruction -> mock stops answering in JSON
    orig = "Answer in JSON with key answer."
    opt = "Answer."
    cases = [Case(input="hi", checks={"json": True})]
    rep = ab_test(orig, opt, cases, provider=MockProvider())
    assert not rep.accepted and "checks regressed" in rep.reason


def test_guard_rejects_when_judge_prefers_original():
    def responder(system, user):
        if '"winner"' in system:
            a = user.split("<response_A>")[1].split("</response_A>")[0]
            return json.dumps({"winner": "A" if "GOOD" in a else "B"})
        return "GOOD answer" if "detailed" in (system + user) else "bad"

    cases = [Case(input=f"q{i}") for i in range(4)]
    rep = ab_test("Give a detailed answer.", "Answer.", cases, provider=MockProvider(responder))
    assert not rep.accepted and rep.losses == 4


def test_judge_position_bias_counts_as_tie():
    def responder(system, user):
        if '"winner"' in system:
            return json.dumps({"winner": "A"})  # always picks first slot
        return "same"

    rep = ab_test("Answer kindly please.", "Answer kindly.", [Case(input="x")] * 4, provider=MockProvider(responder))
    assert rep.ties == 4 and rep.accepted


def test_auto_without_cases_uses_offline_check():
    r = auto_optimize("Please, in order to help, summarize {doc}. Thank you!", provider=MockProvider())
    assert r.chosen in ("llm", "aggressive", "safe")
    assert "{doc}" in r.prompt


def test_auto_with_cases():
    cases = [Case(vars={"doc": "abc"})]
    r = auto_optimize("Please, in order to help, summarize {doc}. Thank you!", cases, provider=MockProvider())
    assert r.chosen != "original" and r.report["accepted"]


def test_load_cases(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"input": "a"}\n{"input": "b", "checks": {"contains": ["x"]}}\n')
    cs = load_cases(str(p))
    assert len(cs) == 2 and cs[1].checks["contains"] == ["x"]


def test_provider_specs():
    assert get_provider("mock").name == "mock"
    for bad in ["nope", "zzz:model"]:
        try:
            get_provider(bad)
            assert False
        except ProviderError:
            pass
