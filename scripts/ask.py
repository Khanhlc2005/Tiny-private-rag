"""CLI hỏi đáp để kiểm tra bằng mắt.

Chạy từ thư mục gốc của repo:
    python -m scripts.ask "Một tín chỉ bằng bao nhiêu tiết?"
"""

import argparse
import logging
import sys

from app.services.rag_service import Citation, RAGService


def print_sources(sources: list[Citation]) -> None:
    print(f"\nNguồn ({len(sources)}):")
    for n, s in enumerate(sources, start=1):
        preview = " ".join(s.text.split())[:200]
        print(
            f"\n[{n}] score={s.score:.4f} | {s.source_file} | trang {s.page} | {s.chunk_id}"
        )
        print(f"   {preview}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Hỏi đáp trên tài liệu đã nạp")
    parser.add_argument("question", help="Câu hỏi")
    parser.add_argument("--source", default=None, help="Chỉ tìm trong file này")
    parser.add_argument("--stream", action="store_true", help="In từng token khi sinh")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        service = RAGService()
        if args.stream:
            events = service.stream_answer(args.question, source_file=args.source)
            sources = next(events)
            print_sources(sources)
            print("\nTrả lời:")
            for token in events:
                print(token, end="", flush=True)
            print()
        else:
            result = service.answer(args.question, source_file=args.source)
            print(f"\nTrả lời:\n{result.answer}")
            print_sources(result.sources)
    except RuntimeError as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
