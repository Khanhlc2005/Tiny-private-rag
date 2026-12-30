"""RAG Service: retrieve -> prompt -> LLM, trả câu trả lời kèm nguồn trích dẫn."""

import logging
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import Protocol

from pydantic import BaseModel

from app.core.config import settings
from app.llm.ollama_client import Message, OllamaClient
from app.rag.prompt import NO_ANSWER, build_messages, select_chunks
from app.retrieval.hybrid import HybridRetriever, RetrievedChunk

logger = logging.getLogger(__name__)

RETRIEVE_ERROR = "Lỗi ở khâu truy xuất tài liệu"
GENERATE_ERROR = "Lỗi ở khâu sinh câu trả lời"


class RAGError(RuntimeError):
    """Lỗi khi truy xuất hoặc khi sinh câu trả lời"""


class Citation(BaseModel):
    source_file: str
    page: int
    chunk_id: str
    score: float
    text: str


class RAGAnswer(BaseModel):
    answer: str
    sources: list[Citation]


class Retriever(Protocol):
    def search(
        self, query: str, *, source_file: str | None = None
    ) -> list[RetrievedChunk]: ...


class LLMClient(Protocol):
    def chat(self, messages: list[Message]) -> str: ...
    def stream_chat(self, messages: list[Message]) -> Iterator[str]: ...


@contextmanager
def _timed(step: str) -> Generator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info("%s xong trong %.2fs", step, time.perf_counter() - start)


class RAGService:
    def __init__(
        self,
        retriever: Retriever | None = None,
        llm: LLMClient | None = None,
    ):
        self.retriever = retriever or HybridRetriever()
        self.llm = llm or OllamaClient()

    def answer(self, question: str, source_file: str | None = None) -> RAGAnswer:
        messages, sources = self._prepare(question, source_file)
        if not sources:
            return RAGAnswer(answer=NO_ANSWER, sources=[])

        try:
            with _timed("generate"):
                text = self.llm.chat(messages)
        except Exception as exc:
            raise RAGError(f"{GENERATE_ERROR}: {exc}") from exc

        return RAGAnswer(answer=text, sources=sources)

    def stream_answer(
        self, question: str, source_file: str | None = None
    ) -> Iterator[list[Citation] | str]:
        """Phần tử đầu là list[Citation], các phần tử sau là token (str).

        Là generator nên lỗi truy xuất chỉ xuất hiện khi đọc phần tử đầu.
        """
        messages, sources = self._prepare(question, source_file)
        yield sources
        if not sources:
            yield NO_ANSWER
            return

        has_token = False
        try:
            # Thời gian generate tính cả lúc bên nhận xử lý từng token
            with _timed("generate"):
                for token in self.llm.stream_chat(messages):
                    has_token = True
                    yield token
        except Exception as exc:
            raise RAGError(f"{GENERATE_ERROR}: {exc}") from exc

        if not has_token:
            raise RAGError(f"{GENERATE_ERROR}: LLM không trả về nội dung nào.")

    def _prepare(
        self, question: str, source_file: str | None
    ) -> tuple[list[Message], list[Citation]]:
        """Truy xuất và dựng prompt. sources rỗng nghĩa là không gọi LLM."""
        try:
            with _timed("retrieve"):
                chunks = self.retriever.search(question, source_file=source_file)
        except Exception as exc:
            raise RAGError(f"{RETRIEVE_ERROR}: {exc}") from exc

        max_chars = settings.rag_max_context_chars
        selected = select_chunks(chunks, max_chars)
        if chunks and not selected:
            logger.warning(
                "Chunk hạng 1 dài hơn RAG_MAX_CONTEXT_CHARS=%d nên không có tài liệu "
                "nào vào prompt. Hãy tăng RAG_MAX_CONTEXT_CHARS.",
                max_chars,
            )

        sources = [Citation(**chunk.model_dump()) for chunk in selected]
        return build_messages(question, selected, max_chars), sources
