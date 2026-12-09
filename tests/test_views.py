"""The playground's view functions, tested without a browser."""
from wklab.p01_evidence_chat import playground as P1
from wklab.p03_support_copilot import copilot as C, playground as P3
from wklab.p10_agent_recovery import playground as P10


def test_p01_unanswerable_question_abstains():
    label = next(lb for lb in [P1._qlabel(q) for q in P1.P.questions()] if lb.startswith("q09"))
    head, *_ = P1.ask_view(label, "", [], True, 4, None)
    assert "not enough evidence" in head


def test_p01_own_question_and_uploaded_pdf(tmp_path):
    from wklab.core.minipdf import write_pdf
    pdf = tmp_path / "gift-v1.pdf"
    write_pdf(pdf, [["1.1 Gift wrapping. Gift wrapping costs $3 per item and is available at checkout."]],
              title="Gift Wrapping", meta={"DocId": "GFT", "Version": "1"})
    head, claims, evidence, *_ = P1.ask_view("", "How much does gift wrapping cost?", [], True, 4, [str(pdf)])
    assert "answered" in head and "$3" in head
    assert "GFT-v1-p1-1.1" in evidence.to_string()


def test_p03_state_view(tmp_path):
    cp = C.Copilot(tmp_path / "p03.db")
    d = cp.draft("T-1002")
    head, rcpt, *_ = P3.state_view(cp, d)
    assert "v1" in head and rcpt == "ben.ortiz@example.com"


def test_p10_scenario_view():
    md, events, service = P10.scenario_view("lose_response", True)
    assert "as expected" in md and len(service) == 1
