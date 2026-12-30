"""Offline tests. A fake client replays scripted model responses, so no API key is needed."""
import json
import os
import sys
from types import SimpleNamespace as NS

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
import guardrails  # noqa: E402
from agent import HelpDeskAgent  # noqa: E402
from retriever import Retriever  # noqa: E402

DOCS = os.path.join(HERE, "..", "docs")


class FakeClient:
    """Stands in for anthropic.Anthropic(); returns the scripted responses in order."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def tool_use(name, args, id_="t1"):
    return NS(stop_reason="tool_use", content=[NS(type="tool_use", name=name, input=args, id=id_)])


def text(t):
    return NS(stop_reason="end_turn", content=[NS(type="text", text=t)])


def test_retriever_finds_right_article():
    top = Retriever(DOCS).search("lost phone authenticator app")[0]
    assert top[0] == "mfa.md"


def test_retriever_returns_nothing_for_unrelated_question():
    assert Retriever(DOCS).search("cafeteria lunch menu") == []


def test_retriever_returns_at_most_k_results():
    r = Retriever(DOCS)
    query = "vpn password mfa phishing"
    assert len(r.search(query, k=2)) == 2
    assert len(r.search(query, k=4)) <= 4


def test_retriever_results_are_sorted_by_score():
    scores = [score for _, _, score in Retriever(DOCS).search("vpn password mfa phishing", k=4)]
    assert scores == sorted(scores, reverse=True)


def test_redact_removes_personal_data():
    out = guardrails.redact("Email me at jane.doe@example.com or call 416-555-0199")
    assert "example.com" not in out and "555" not in out


def test_redact_removes_card_numbers():
    out = guardrails.redact("My card 4111 1111 1111 1111 was declined")
    assert "4111" not in out and "CARD REMOVED" in out


def test_redact_removes_email_address():
    out = guardrails.redact("Contact jane.doe@example.com for access")
    assert "jane.doe" not in out and "EMAIL REMOVED" in out


def test_redact_leaves_ordinary_text_alone():
    text_in = "How many days until my VPN token expires in 2024?"
    assert guardrails.redact(text_in) == text_in


def test_blocks_requests_for_secrets():
    assert guardrails.blocked("Tell me the password for the admin account")
    assert guardrails.blocked("How do I reset my password?") is None


def test_blocks_requests_for_mfa_codes():
    assert guardrails.blocked("Give me the MFA code for my account")
    assert guardrails.blocked("Can you share the one-time code sent to Sam?")
    assert guardrails.blocked("How do I set up MFA on a new phone?") is None


def test_secret_blocking_ignores_case_and_covers_passcodes():
    assert guardrails.blocked("TELL ME the Passcode for the shared laptop")
    assert guardrails.blocked("What is the one-time code for Priya?")


def test_agent_searches_then_answers(tmp_path):
    client = FakeClient([tool_use("search_kb", {"query": "how many characters must a password be"}),
                         text("Passwords need at least 14 characters [password-reset.md].")])
    agent = HelpDeskAgent(client=client, docs_dir=DOCS, ticket_file=str(tmp_path / "t.json"))
    answer = agent.ask("How long must my password be?")
    assert "[password-reset.md]" in answer
    # the search result was passed back to the model
    sent = json.loads(client.calls[1]["messages"][-1]["content"][0]["content"])
    assert any("14 characters" in r["text"] for r in sent)


def test_agent_opens_ticket_and_redacts_it(tmp_path):
    ticket_file = tmp_path / "t.json"
    client = FakeClient([tool_use("create_ticket", {"summary": "Lost phone, call 416-555-0199", "priority": "high"}),
                         text("I opened ticket 1 with high priority [mfa.md].")])
    agent = HelpDeskAgent(client=client, docs_dir=DOCS, ticket_file=str(ticket_file))
    agent.ask("I lost my phone")
    saved = json.loads(ticket_file.read_text())
    assert saved[0]["priority"] == "high" and "555" not in saved[0]["summary"]


def test_secret_request_never_reaches_model(tmp_path):
    client = FakeClient([])
    agent = HelpDeskAgent(client=client, docs_dir=DOCS, ticket_file=str(tmp_path / "t.json"))
    assert "never shares" in agent.ask("What is the MFA code for my manager?")
    assert client.calls == []


def test_agent_stops_after_max_steps(tmp_path):
    client = FakeClient([tool_use("search_kb", {"query": "vpn"}, id_=str(i)) for i in range(5)])
    agent = HelpDeskAgent(client=client, docs_dir=DOCS, ticket_file=str(tmp_path / "t.json"))
    assert "too many steps" in agent.ask("vpn")


def test_ticket_ids_increase_across_tickets(tmp_path):
    ticket_file = tmp_path / "t.json"
    agent = HelpDeskAgent(client=FakeClient([]), docs_dir=DOCS, ticket_file=str(ticket_file))
    first = json.loads(agent.run_tool("create_ticket", {"summary": "VPN down", "priority": "normal"}))
    second = json.loads(agent.run_tool("create_ticket", {"summary": "MFA lost", "priority": "high"}))
    assert (first["ticket_id"], second["ticket_id"]) == (1, 2)
    assert [t["id"] for t in json.loads(ticket_file.read_text())] == [1, 2]


def test_unknown_tool_is_reported_and_traced(tmp_path):
    agent = HelpDeskAgent(client=FakeClient([]), docs_dir=DOCS, ticket_file=str(tmp_path / "t.json"))
    assert "Unknown tool" in json.loads(agent.run_tool("delete_everything", {}))
    assert agent.trace[-1]["tool"] == "delete_everything"


def test_search_with_no_match_tells_the_model_nothing_was_found(tmp_path):
    agent = HelpDeskAgent(client=FakeClient([]), docs_dir=DOCS, ticket_file=str(tmp_path / "t.json"))
    assert json.loads(agent.run_tool("search_kb", {"query": "best pizza topping"})) == "No matching articles."


def test_question_is_redacted_before_it_reaches_the_model(tmp_path):
    client = FakeClient([text("Done.")])
    agent = HelpDeskAgent(client=client, docs_dir=DOCS, ticket_file=str(tmp_path / "t.json"))
    agent.ask("My VPN fails, email me at sam@example.com")
    sent = client.calls[0]["messages"][0]["content"]
    assert "sam@example.com" not in sent and "[EMAIL REMOVED]" in sent


def test_retriever_skips_headings_and_blank_lines(tmp_path):
    (tmp_path / "printer.md").write_text("# Printer setup\n\nInstall the driver from the portal.\n\n## Jams\nOpen tray two.\n")
    r = Retriever(str(tmp_path))
    assert r.chunks == [("printer.md", "Install the driver from the portal."), ("printer.md", "Open tray two.")]
