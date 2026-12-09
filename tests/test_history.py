"""Session history: one autosave per session (pruned), descriptions worked out from the messages, /history-style
listing, search and recaps, --resume without a name, and the read-only history tool (never in sub-agents or evals)."""
import json
import os

import pytest

from agent_harness import sessions
from agent_harness.loop import Agent
from agent_harness.redact import Redactor
from agent_harness.tools import build_tools
from agent_harness.tools.base import ToolContext, dispatch, wrap_untrusted
from conftest import LLM_KEY, FakeClient, response, tool_call

PLAN_RESULT = "Plan saved.\nPlan (1/2 done)\n  [x] 1. write the scraper\n  [ ] 2. test it\nNext: mark the step"


def convo(request, reply, files=(), web=False, plan=False, extra_requests=()):
    msgs = [{"role": "system", "content": "s"}]
    for r in extra_requests:
        msgs += [{"role": "user", "content": r}, {"role": "assistant", "content": f"answer to {r}"}]
    msgs.append({"role": "user", "content": request})
    for i, f in enumerate(files):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"w{i}", "type": "function", "function": {
            "name": "write_file", "arguments": json.dumps({"path": f, "content": "x" * 50})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"w{i}", "content": f"Wrote {f}"})
    if web:
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": "f1", "type": "function", "function": {
            "name": "fetch_url", "arguments": '{"url": "https://ex.test"}'}}]})
        msgs.append({"role": "tool", "tool_call_id": "f1", "content": wrap_untrusted("https://ex.test", "fetch_url", "pg")})
    if plan:
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": "p1", "type": "function", "function": {
            "name": "update_plan", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": "p1", "content": PLAN_RESULT})
    msgs.append({"role": "assistant", "content": reply})
    return msgs


def save_series(d, n, keep=sessions.MAX_AUTOSAVES):
    names = []
    for i in range(n):
        name = f"auto-2026010{i}T000000Z"
        sessions.autosave(d, name, convo(f"request {i}", f"reply {i}", files=[f"proj{i}/main.py"]), "m", Redactor(),
                          keep=keep)
        os.utime(d / f"{name}.json", (1_700_000_000 + i, 1_700_000_000 + i))
        names.append(name)
    return names


def test_autosave_keeps_one_file_per_session_plus_last_and_prunes_only_autosaves(tmp_path):
    d = tmp_path / "s"
    sessions.save(d, "keepme", convo("named", "ok"), "m", Redactor())
    os.utime(d / "keepme.json", (1_600_000_000, 1_600_000_000))
    names = save_series(d, 5)
    sessions.prune(d, keep=3)
    assert sorted(p.stem for p in d.glob("auto-*.json")) == names[2:]
    assert (d / "keepme.json").exists()                                  # named saves are never pruned
    messages, _ = sessions.load(d, "last")
    assert messages[1]["content"] == "request 4"
    assert oct((d / names[-1]).with_suffix(".json").stat().st_mode & 0o777) == "0o600"


def test_an_old_style_last_session_is_kept_in_history_not_overwritten(tmp_path):
    d = tmp_path / "s"
    sessions.save(d, "last", convo("write the municode scraper", "done"), "m", Redactor())   # saved before history
    saved_at = json.loads((d / "last.json").read_text())["saved_at"]
    sessions.autosave(d, "auto-20991231T000000Z", convo("what were we doing?", "checking"), "m", Redactor())
    rows = sessions.history(d, exclude={"auto-20991231T000000Z"})
    assert [r["title"] for r in rows] == ["write the municode scraper"]
    assert rows[0]["name"] == "auto-" + saved_at[:19].replace("-", "").replace(":", "") + "Z"
    assert sessions.load(d, "last")[0][1]["content"] == "what were we doing?"
    sessions.autosave(d, "auto-20991231T000001Z", convo("again", "ok"), "m", Redactor())
    assert len(list(d.glob("auto-*.json"))) == 3                  # a new-style last.json is not copied again


def test_history_lists_newest_first_without_last_or_the_current_session(tmp_path):
    d = tmp_path / "s"
    names = save_series(d, 4)
    rows = sessions.history(d, exclude={names[-1]})
    assert [r["name"] for r in rows] == [names[2], names[1], names[0]]
    assert rows[0]["title"] == "request 2" and rows[0]["files"] == ["proj2/main.py"] and rows[0]["requests"] == 1


def test_descriptions_come_from_the_messages_not_the_file(tmp_path):
    d = tmp_path / "s"
    name = save_series(d, 1)[0]
    path = d / f"{name}.json"
    data = json.loads(path.read_text())
    data["meta"] = {"title": "FAKE TITLE", "name": "../../etc/passwd", "files": ["/etc/shadow"]}
    path.write_text(json.dumps(data))
    row = sessions.history(d)[0]
    assert row["name"] == name and row["title"] == "request 0" and row["files"] == ["proj0/main.py"]


def test_resolve_picks_latest_numbers_and_names(tmp_path):
    d = tmp_path / "s"
    names = save_series(d, 3)
    assert sessions.resolve(d, "", {names[2]}) == names[1]
    assert sessions.resolve(d, "latest") == names[2]
    assert sessions.resolve(d, "2") == names[1]
    assert sessions.resolve(d, "last") == "last" and sessions.resolve(d, "keepme") == "keepme"
    with pytest.raises(sessions.SessionError, match="no number 9"):
        sessions.resolve(d, "9")
    with pytest.raises(sessions.SessionError, match="no earlier sessions"):
        sessions.resolve(tmp_path / "empty", "")


def test_search_finds_requests_and_replies_in_any_case(tmp_path):
    d = tmp_path / "s"
    sessions.autosave(d, "auto-a", convo("Write a Municode scraper", "Done: municode_scraper.py"), "m", Redactor())
    sessions.autosave(d, "auto-b", convo("Fix the invoice totals", "Rounding fixed"), "m", Redactor())
    found = sessions.search(d, "MUNICODE")
    assert [r["name"] for r in found] == ["auto-a"] and any("Municode scraper" in s for s in found[0]["snippets"])
    assert sessions.search(d, "rounding")[0]["name"] == "auto-b"
    assert sessions.search(d, "nothing like this") == []


def test_recap_has_requests_replies_files_and_the_last_plan(tmp_path):
    d = tmp_path / "s"
    msgs = convo("Write the scraper", "It works; run python main.py", files=["scrapers/main.py", "scrapers/README.md"],
                 plan=True, extra_requests=["first question"])
    sessions.autosave(d, "auto-x", msgs, "m", Redactor())
    text, web = sessions.recap(d, "auto-x")
    assert not web
    assert "USER: first question" in text and "USER: Write the scraper" in text
    assert "It works; run python main.py" in text and "scrapers/main.py, scrapers/README.md" in text
    assert "Plan (1/2 done)" in text and "2. test it" in text and "Next:" not in text
    small, _ = sessions.recap(d, "auto-x", max_chars=300)
    assert "(1 earlier request(s) not shown)" in small and "Write the scraper" in small


def test_recaps_of_sessions_with_web_content_or_a_summary_are_flagged(tmp_path):
    d = tmp_path / "s"
    sessions.autosave(d, "auto-web", convo("read ex.test", "read it", web=True), "m", Redactor())
    assert sessions.recap(d, "auto-web")[1] is True
    summarized = convo("go on", "ok")
    summarized.insert(1, {"role": "user", "content": sessions.SUMMARY_HEADER + "earlier: read a page"})
    summarized.insert(2, {"role": "assistant", "content": "Noted."})
    sessions.autosave(d, "auto-sum", summarized, "m", Redactor())
    text, web = sessions.recap(d, "auto-sum")
    assert web and "earlier: read a page" in text and "1 request(s)" in text


def test_reads_refuse_symlinks_bad_names_and_other_files(tmp_path):
    d = tmp_path / "s"
    save_series(d, 1)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"messages": convo("SECRET OUTSIDE", "x"), "saved_at": "2026-01-01T00:00:00+00:00"}))
    os.symlink(outside, d / "auto-link.json")
    (d / "auto-dir.json").mkdir()
    assert [r["name"] for r in sessions.history(d)] == ["auto-20260100T000000Z"]
    for name in ("auto-link", "auto-dir", "../outside", "a/b"):
        with pytest.raises(sessions.SessionError):
            sessions.recap(d, name)
    with pytest.raises(sessions.SessionError):
        sessions.load(d, "auto-link")
    assert not sessions.search(d, "SECRET OUTSIDE")
    sessions.prune(d, keep=0)
    assert (d / "auto-link.json").is_symlink() and outside.exists()       # pruning never follows or removes links


# ---- the history tool -------------------------------------------------------------------------------------------

def test_the_tool_is_only_there_when_asked_for(cfg):
    assert "history" not in build_tools(cfg)[0]                           # evals and other runners: never
    assert "history" in build_tools(cfg, history=True)[0]
    cfg.history = False
    assert "history" not in build_tools(cfg, history=True)[0]


def test_the_tool_lists_searches_and_recaps_without_the_current_session(cfg):
    d = cfg.sessions_dir
    sessions.autosave(d, "auto-old", convo("Write a Municode scraper", "Done: municode.py", files=["m/municode.py"]),
                      "m", Redactor())
    sessions.autosave(d, "auto-now", convo("what were we doing?", "checking"), "m", Redactor())
    tools = build_tools(cfg, history=True)[0]
    ctx = ToolContext(cfg=cfg, approver=lambda *a: False, session_name="auto-now")
    out, ok = dispatch(tools, "history", "{}", ctx)
    assert ok and "auto-old" in out and "auto-now" not in out and "m/municode.py" in out
    out, ok = dispatch(tools, "history", json.dumps({"action": "search", "query": "municode"}), ctx)
    assert ok and "auto-old" in out and "Municode scraper" in out
    out, ok = dispatch(tools, "history", json.dumps({"action": "show", "session": "auto-old"}), ctx)
    assert ok and out.startswith("[Recap of an earlier session") and "Done: municode.py" in out
    assert not ctx.web_content_in_session
    out, _ = dispatch(tools, "history", json.dumps({"action": "show", "session": "last"}), ctx)
    assert "auto-old" in out                                              # 'last' means the newest other session
    out, _ = dispatch(tools, "history", json.dumps({"action": "show", "session": "auto-now"}), ctx)
    assert "session in progress" in out
    out, ok = dispatch(tools, "history", json.dumps({"action": "show", "session": "../../etc/passwd"}), ctx)
    assert not ok
    out, ok = dispatch(tools, "history", json.dumps({"action": "delete"}), ctx)
    assert not ok and "list, search or show" in out


def test_a_recap_of_a_session_that_read_web_pages_marks_this_session(cfg):
    sessions.autosave(cfg.sessions_dir, "auto-web", convo("read ex.test", "read it", web=True), "m", Redactor())
    ctx = ToolContext(cfg=cfg, approver=lambda *a: False, session_name="auto-now")
    dispatch(build_tools(cfg, history=True)[0], "history", json.dumps({"action": "show", "session": "auto-web"}), ctx)
    assert ctx.web_content_in_session


def test_sub_agents_never_get_the_history_tool(cfg, ctx):
    tools = build_tools(cfg, history=True)[0]
    client = FakeClient([response(tool_calls=[tool_call("delegate", '{"task": "look around"}', id="d1")]),
                         response(content="nothing here"), response(content="done")])
    Agent(cfg, client, tools, ctx).run_turn("delegate")
    assert "history" in [t["function"]["name"] for t in client.requests[0]["tools"]]
    assert "history" not in [t["function"]["name"] for t in client.requests[1]["tools"]]


# ---- the CLI ---------------------------------------------------------------------------------------------------

def _env(tmp_path):
    env = tmp_path / ".env"
    env.write_text("\n".join([f"LLM_API_KEY={LLM_KEY}", "LLM_BASE_URL=https://llm.test/v1", "MODEL=m",
                              f"WORKSPACE_DIR={tmp_path}/ws", f"LOG_DIR={tmp_path}/logs",
                              f"SNAPSHOT_DIR={tmp_path}/snap", f"SESSIONS_DIR={tmp_path}/sessions",
                              f"AGENTS_FILE={tmp_path}/AGENTS.md", f"SCOPE_FILE={tmp_path}/SCOPE.toml",
                              f"NOTES_FILE={tmp_path}/NOTES.md", "STREAM=false"]) + "\n")
    env.chmod(0o600)
    return env


def test_each_session_is_autosaved_and_resume_without_a_name_loads_the_latest(tmp_path, monkeypatch, capsys):
    import agent_harness.__main__ as cli
    env = _env(tmp_path)
    first = FakeClient([response(content="the scraper is in scrapers/")])
    monkeypatch.setattr(cli, "OpenAI", lambda **kw: first)
    assert cli.main(["-p", "build the municode scraper", "--env-file", str(env), "--no-browser"]) == 0
    assert "history" in [t["function"]["name"] for t in first.requests[0]["tools"]]
    autos = list((tmp_path / "sessions").glob("auto-*.json"))
    assert len(autos) == 1 and (tmp_path / "sessions" / "last.json").exists()
    assert json.loads(autos[0].read_text())["meta"]["title"] == "build the municode scraper"
    second = FakeClient([response(content="picked it up")])
    monkeypatch.setattr(cli, "OpenAI", lambda **kw: second)
    assert cli.main(["-p", "carry on", "--resume", "--env-file", str(env), "--no-browser"]) == 0
    sent = [m.get("content") for m in second.requests[0]["messages"]]
    assert "build the municode scraper" in sent and sent[-1] == "carry on"
    assert len(list((tmp_path / "sessions").glob("auto-*.json"))) == 2
    capsys.readouterr()
