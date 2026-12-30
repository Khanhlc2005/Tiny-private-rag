import json
from collections.abc import Callable
from typing import Literal, TypedDict

import httpx

from app.core.config import settings


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str

class OllamaClient:
    def __init__(self):
        self.base_url = settings.ollama_base_url
        self.model = settings.ollama_model

    def chat(
        self,
        messages: list[Message],
        *,
        on_truncated: Callable[[], None] | None = None,
    ):
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": messages,
            "think": False,
            "stream": False,
            "options": {
                "num_predict": settings.ollama_num_predict,
                "num_ctx": settings.ollama_num_ctx,
            }
        }

        try:
            response = httpx.post(
                url,
                json=payload,
                timeout=120.0
            )

            response.raise_for_status()

            data = response.json()

            content = data.get("message", {}).get("content", "")

            if not content:
                raise RuntimeError(
                    "Ollama response không chứa message.content"
                )

            # done_reason "length": bị cắt do chạm num_predict hoặc hết num_ctx
            if data.get("done_reason") == "length" and on_truncated:
                on_truncated()

            return content

        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"Không thể kết nối tới Ollama tại {self.base_url}. "
                "Hãy kiểm tra Ollama server"
            ) from exc
        
        except httpx.TimeoutException as exc:
            raise RuntimeError(
                "Ollama phản hồi quá lâu và request đã timeout."
            ) from exc

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama trả về HTTP {exc.response.status_code}: "
                f"{exc.response.text}"
            ) from exc

        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Không thể parse JSON response từ Ollama."
            ) from exc

    def stream_chat(
        self,
        messages: list[Message],
        *,
        on_truncated: Callable[[], None] | None = None,
    ):
        url = f"{self.base_url}/api/chat"
        
        payload = {
            "model": self.model,
            "messages": messages,
            "think": False,
            "stream": True,
            "options": {
                "num_predict": settings.ollama_num_predict,
                "num_ctx": settings.ollama_num_ctx,
            }
        }

        try:
            with httpx.stream(
                "POST",
                url,
                json=payload,
                timeout=120.0
            ) as response: 
                # Đọc body trước khi raise error tránh che mất thông báo lỗi
                if response.is_error:
                    response.read()
                response.raise_for_status()

                for line in response.iter_lines():
                    if not line:
                        continue

                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(
                            f"Không thể parse JSON chunk từ Ollama: {line}"
                        ) from exc

                    # Lỗi giữa luồng: status đã là 200, Ollama gửi dòng {"error": ...}
                    if "error" in data:
                        raise RuntimeError(
                            "Ollama báo lỗi khi đang sinh câu trả lời: "
                            f"{data['error']}"
                        )

                    content = data.get("message", {}).get("content", "")

                    if content:
                        yield content

                    if data.get("done_reason") == "length" and on_truncated:
                        on_truncated()

        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"Không thể kết nối tới Ollama tại {self.base_url}. "
                "Hãy kiểm tra Ollama server có đang chạy không."
            ) from exc

        except httpx.TimeoutException as exc:
            raise RuntimeError(
                "Ollama streaming bị timeout."
            ) from exc

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama trả về HTTP {exc.response.status_code}: "
                f"{exc.response.text}"
            ) from exc

        # Lỗi mạng còn lại, ví dụ mất kết nối giữa chừng
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Lỗi kết nối tới Ollama khi đang streaming: {exc}"
            ) from exc
