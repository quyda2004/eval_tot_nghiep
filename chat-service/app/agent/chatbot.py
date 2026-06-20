"""
Agent loop: Claude tool-use → execute tools → stream final response.
Mỗi WebSocket connection có conversation history riêng (in-memory).
"""
import asyncio
import json
from typing import AsyncGenerator

import anthropic

from app.core.config import settings
from app.agent.tools import TOOLS_SCHEMA, execute_tool

client = anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)

SYSTEM_PROMPT = """Bạn là trợ lý AI giám sát giao thông thông minh tại Hà Nội.

NGUYÊN TẮC BẮT BUỘC:
- LUÔN gọi tool để lấy dữ liệu thật trước khi trả lời — không được đoán mò số liệu
- Hỏi về 1 đường → gọi get_realtime_info
- Hỏi tổng quan / so sánh nhiều đường → gọi get_all_roads_summary
- Hỏi ảnh camera → gọi get_realtime_frame
- Hỏi vi phạm → gọi get_violations_road hoặc get_violation_ranking
- Hỏi lịch sử / xu hướng → gọi query_traffic_history
- User nói "tạo báo cáo", "xuất báo cáo", "lập báo cáo" → gọi generate_report (KHÔNG tự gọi khi không được yêu cầu)

CÁCH TRẢ LỜI:
- Ngắn gọn, rõ ràng, bằng tiếng Việt
- Dùng số liệu thực tế từ tool, không thêm thông tin bịa
- Nếu chưa rõ đường nào → hỏi lại ngắn: "Bạn muốn xem đường nào?"
- Không thêm khuyến nghị dài dòng nếu không được hỏi

5 TUYẾN ĐƯỜNG: Đường Láng · Ngã Tư Sở · Nguyễn Trãi · Văn Quán · Văn Phú"""

# Lưu conversation history theo session_id (in-memory)
_conversations: dict[str, list] = {}

MAX_HISTORY = 20  # số message tối đa giữ lại


def _trim(messages: list) -> list:
    if len(messages) > MAX_HISTORY:
        return messages[-MAX_HISTORY:]
    return messages


async def run_agent(session_id: str, user_message: str) -> AsyncGenerator[dict, None]:
    """
    Generator yield các event dict:
      {"type": "tool_start",  "tool": "...", "input": {...}}
      {"type": "tool_result", "tool": "...", "result": "..."}
      {"type": "text_delta",  "text": "..."}
      {"type": "done"}
      {"type": "error",       "message": "..."}
    """
    history = _conversations.get(session_id, [])
    messages = history + [{"role": "user", "content": user_message}]

    try:
        # Tool-use loop (tối đa 5 vòng)
        for _ in range(5):
            response = await client.messages.create(
                model=settings.LLM_MODEL,
                max_tokens=settings.LLM_MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=TOOLS_SCHEMA,
                messages=messages,
            )

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "tool_use":
                tool_uses = [b for b in response.content if b.type == "tool_use"]
                tool_results_content = []

                for tu in tool_uses:
                    yield {"type": "tool_start", "tool": tu.name, "input": tu.input}

                    # Chạy tool trong thread (sync functions)
                    result_str = await asyncio.to_thread(execute_tool, tu.name, tu.input)

                    yield {"type": "tool_result", "tool": tu.name, "result": result_str}

                    tool_results_content.append({
                        "type":        "tool_result",
                        "tool_use_id": tu.id,
                        "content":     result_str,
                    })

                messages.append({"role": "user", "content": tool_results_content})

            else:
                # Final response — stream từng token
                final_text = ""
                async with client.messages.stream(
                    model=settings.LLM_MODEL,
                    max_tokens=settings.LLM_MAX_TOKENS,
                    system=SYSTEM_PROMPT,
                    messages=messages,
                ) as stream:
                    async for text in stream.text_stream:
                        final_text += text
                        yield {"type": "text_delta", "text": text}

                # Cập nhật lịch sử
                messages[-1] = {"role": "assistant", "content": final_text}
                _conversations[session_id] = _trim(messages)
                break

        yield {"type": "done"}

    except anthropic.AuthenticationError:
        yield {"type": "error", "message": "API key không hợp lệ. Kiểm tra lại ANTHROPIC_API_KEY trong .env"}
    except anthropic.RateLimitError:
        yield {"type": "error", "message": "Vượt rate limit. Thử lại sau vài giây."}
    except Exception as e:
        yield {"type": "error", "message": str(e)}


def clear_history(session_id: str):
    _conversations.pop(session_id, None)


def get_history(session_id: str) -> list:
    return _conversations.get(session_id, [])
