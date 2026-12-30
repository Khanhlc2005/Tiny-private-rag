"""Test cho scripts/ask.py."""

import sys

import pytest

from app.rag.prompt import NO_ANSWER
from app.services.rag_service import Citation, RAGAnswer
from scripts import ask

SOURCE = Citation(
    source_file="file1.pdf", page=1, chunk_id="c1", score=0.5, text="đoạn thử"
)


def _run(monkeypatch, capsys, answer: str, *flags: str) -> str:
    class FakeService:
        def answer(self, question, source_file=None):
            return RAGAnswer(answer=answer, sources=[SOURCE])

        def stream_answer(self, question, source_file=None):
            yield [SOURCE]
            yield answer

    monkeypatch.setattr(ask, "RAGService", FakeService)
    monkeypatch.setattr(sys, "argv", ["ask", "q", *flags])
    assert ask.main() == 0
    return capsys.readouterr().out


def test_refusal_hides_sources(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, NO_ANSWER)

    assert NO_ANSWER in out
    assert "file1.pdf" not in out


def test_stream_refusal_explains_sources(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, NO_ANSWER, "--stream")

    assert ask.REFUSAL_NOTE in out


@pytest.mark.parametrize("flags", [(), ("--stream",)])
def test_normal_answer_shows_sources(monkeypatch, capsys, flags):
    out = _run(monkeypatch, capsys, "Có [1]", *flags)

    assert "file1.pdf" in out
    assert ask.REFUSAL_NOTE not in out
