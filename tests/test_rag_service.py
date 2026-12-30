"""Test cho RAG Service (issue #31, #32).

Unit test dùng retriever và LLM giả. Test integration cuối file cần Qdrant, Ollama,
BGE-M3 và hai file đã nạp; thiếu điều kiện nào thì tự skip.
"""

import logging

import httpx
import pytest

from app.core.config import settings
from app.rag.prompt import NO_ANSWER
from app.retrieval.hybrid import RetrievedChunk
from app.services.rag_service import Citation, RAGError, RAGService


def _chunk(text: str, source: str = "file1.pdf", page: int = 1):
    return RetrievedChunk(
        text=text,
        source_file=source,
        page=page,
        chunk_id=f"{source}::p{page}::c1",
        score=0.5,
    )


class FakeRetriever:
    def __init__(self, chunks=(), error: Exception | None = None):
        self.chunks = list(chunks)
        self.error = error
        self.calls: list[tuple[str, str | None]] = []

    def search(self, query, *, source_file=None):
        self.calls.append((query, source_file))
        if self.error:
            raise self.error
        return self.chunks


class FakeLLM:
    def __init__(self, tokens=("Câu ", "trả lời [1]"), error: Exception | None = None):
        self.tokens = list(tokens)
        self.error = error
        self.calls: list[list] = []

    def chat(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return "".join(self.tokens)

    def stream_chat(self, messages):
        self.calls.append(messages)
        yield from self.tokens
        # Lỗi sau các token: mô phỏng lỗi giữa luồng
        if self.error:
            raise self.error


@pytest.fixture
def chunks():
    return [
        _chunk("Đoạn thử A.", "file1.pdf", 3),
        _chunk("Đoạn thử B.", "file2.pdf", 7),
    ]


def test_answer_calls_llm_once_with_chunks_in_prompt(chunks):
    retriever, llm = FakeRetriever(chunks), FakeLLM()

    result = RAGService(retriever, llm).answer("Câu hỏi?", source_file="file1.pdf")

    assert retriever.calls == [("Câu hỏi?", "file1.pdf")]
    assert len(llm.calls) == 1
    prompt = llm.calls[0][-1]["content"]
    assert "Đoạn thử A." in prompt and "Đoạn thử B." in prompt
    assert result.answer == "Câu trả lời [1]"
    assert result.sources == [Citation(**c.model_dump()) for c in chunks]


def test_sources_exclude_chunks_dropped_by_context_limit(chunks, monkeypatch):
    # Đủ chỗ cho chunk 1, không đủ cho chunk 2
    monkeypatch.setattr(settings, "rag_max_context_chars", 60)
    llm = FakeLLM()

    result = RAGService(FakeRetriever(chunks), llm).answer("q")

    assert [s.chunk_id for s in result.sources] == [chunks[0].chunk_id]
    assert "Đoạn thử B." not in llm.calls[0][-1]["content"]


def test_no_chunks_does_not_call_llm(caplog):
    llm = FakeLLM()

    result = RAGService(FakeRetriever([]), llm).answer("q")

    assert (result.answer, result.sources) == (NO_ANSWER, [])
    assert llm.calls == []
    assert "RAG_MAX_CONTEXT_CHARS" not in caplog.text


def test_first_chunk_over_limit_does_not_call_llm_and_warns(
    chunks, monkeypatch, caplog
):
    monkeypatch.setattr(settings, "rag_max_context_chars", 10)
    llm = FakeLLM()

    with caplog.at_level(logging.WARNING):
        result = RAGService(FakeRetriever(chunks), llm).answer("q")

    assert (result.answer, result.sources) == (NO_ANSWER, [])
    assert llm.calls == []
    assert "RAG_MAX_CONTEXT_CHARS" in caplog.text


def test_stream_yields_sources_before_first_token(chunks):
    llm = FakeLLM()
    events = RAGService(FakeRetriever(chunks), llm).stream_answer("q")

    sources = next(events)

    assert [s.chunk_id for s in sources] == [c.chunk_id for c in chunks]
    assert llm.calls == []  # LLM chưa được gọi khi nguồn đã tới
    assert list(events) == ["Câu ", "trả lời [1]"]
    assert len(llm.calls) == 1


def test_stream_without_chunks_does_not_call_llm():
    llm = FakeLLM()

    events = list(RAGService(FakeRetriever([]), llm).stream_answer("q"))

    assert events == [[], NO_ANSWER]
    assert llm.calls == []


@pytest.mark.parametrize("error", [RuntimeError("hỏng"), OSError("hỏng")])
def test_retriever_error_is_wrapped(error):
    service = RAGService(FakeRetriever(error=error), FakeLLM())

    for call in (lambda: service.answer("q"), lambda: next(service.stream_answer("q"))):
        with pytest.raises(RAGError, match="khâu truy xuất.*hỏng") as exc_info:
            call()
        assert exc_info.value.__cause__ is error


def test_llm_error_is_wrapped(chunks):
    service = RAGService(FakeRetriever(chunks), FakeLLM(error=RuntimeError("hỏng")))

    with pytest.raises(RAGError, match="khâu sinh câu trả lời.*hỏng"):
        service.answer("q")


def test_mid_stream_error_keeps_sent_tokens_then_raises(chunks):
    llm = FakeLLM(tokens=["một "], error=httpx.ReadError("đứt"))
    events = RAGService(FakeRetriever(chunks), llm).stream_answer("q")

    next(events)
    assert next(events) == "một "
    with pytest.raises(RAGError, match="khâu sinh câu trả lời.*đứt"):
        next(events)


def test_stream_without_token_raises(chunks):
    events = RAGService(FakeRetriever(chunks), FakeLLM(tokens=[])).stream_answer("q")

    next(events)
    with pytest.raises(RAGError, match="không trả về nội dung"):
        next(events)


# ---------- Integration test (chỉ đọc collection đang cấu hình) ----------

# file1: quy chế đào tạo tín chỉ (QĐ 1015); file2: quy định đánh giá kết quả học tập (QĐ 254)
CASES = [
    ("Sinh viên bị cảnh báo kết quả học tập trong những trường hợp nào?", "file1.pdf"),
    ("Bài thi tự luận bị lệch điểm giữa hai vòng chấm thì xử lý thế nào?", "file2.pdf"),
]


@pytest.fixture(scope="module")
def real_service(qdrant_available):
    try:
        httpx.get(f"{settings.ollama_base_url}/api/version", timeout=2.0)
    except httpx.HTTPError:
        pytest.skip("Ollama server không chạy, bỏ qua integration test")
    pytest.importorskip("FlagEmbedding")

    from app.vectorstore.qdrant_store import QdrantStore

    store = QdrantStore()
    if not store.client.collection_exists(store.collection):
        pytest.skip("Chưa có collection, hãy ingest file1.pdf và file2.pdf")
    missing = {source for _, source in CASES} - set(store.list_sources())
    if missing:
        pytest.skip(f"Chưa nạp {sorted(missing)}, bỏ qua integration test")
    return RAGService()


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(("question", "expected_file"), CASES)
def test_answer_cites_file_containing_answer(real_service, question, expected_file):
    result = real_service.answer(question)

    assert result.answer
    assert expected_file in {s.source_file for s in result.sources}
    assert all(s.page >= 1 for s in result.sources)
