"""PD 分离（P-first）拓扑：prefill 预填充 + decode 流式生成。"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from typing import AsyncIterator

import httpx

from .. import config
from ..backends import Backend, ReadinessMonitor
from ..contracts import (
    PASSTHROUGH_PATHS,
    BackendUnavailable,
    PassthroughRoute,
    RequestContext,
    UpstreamHTTPError,
    auth_headers,
)
from ..sse import (
    OutputEvent,
    aclose_quietly,
    encode_response_chunk,
    extract_cached_tokens,
    iter_output_events,
    loads as json_loads,
    merge_cached_tokens_in_chunk,
)

logger = logging.getLogger("gateway.topology.pd")


def recompute_max_tokens(origin_max_tokens: int, completion_tokens: int, retry_count: int) -> int:
    """重算后剩余的 output 预算; 晚到的重算可能已超过原预算, 必须钳到 >=1."""
    return max(1, origin_max_tokens - completion_tokens + retry_count)


def recompute_retry_budget(
    origin_max_tokens: int, completion_tokens: int, retry_count: int
) -> int | None:
    """返回本轮重算的 max_tokens; 超过重试上限时返回 None (调用方终止)."""
    if retry_count > config.MAX_RECOMPUTE_RETRIES:
        return None
    return recompute_max_tokens(origin_max_tokens, completion_tokens, retry_count)


def build_prefill_request(req_data: dict) -> dict:
    """预填请求: P 只做 prefill (max_tokens=1), 返回 kv_transfer_params 供 D 取 KV."""
    payload = req_data.copy()
    payload["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    payload["stream"] = False
    payload["max_tokens"] = 1
    payload["min_tokens"] = 1
    # token id 现场记录只需要 decode 侧；prefill 不需要回传整段 prompt ids。
    payload.pop("return_token_ids", None)
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    payload.pop("stream_options", None)
    return payload


def _set_recompute_prompt(
    req_data: dict,
    origin_prompt,
    generated_text: str,
    chat_flag: bool,
    chat_last_index: int | None,
    capture,
) -> bool:
    """把已生成内容拼回 prompt；不支持的 prompt 形态返回 False（调用方终止重算）。

    chat 场景拼到最后一条 message（通常是 user），而不是 messages[0]（多半是
    system）；每次都从 origin_prompt 重建，保证多次重算不会重复拼接。
    """
    if chat_flag:
        messages = req_data.get("messages")
        if not isinstance(messages, list) or chat_last_index is None or not messages:
            return False
        target = messages[chat_last_index]
        if isinstance(origin_prompt, list):
            target["content"] = origin_prompt + (
                [{"type": "text", "text": generated_text}] if generated_text else []
            )
        else:
            target["content"] = (origin_prompt or "") + generated_text
        return True
    prompt = req_data.get("prompt")
    if isinstance(prompt, str) or prompt is None:
        req_data["prompt"] = (prompt or "") + generated_text
        return True
    if isinstance(prompt, list):
        # completions 也支持 token id 列表；只有拿到已生成 id 时才能安全续接。
        if (
            prompt
            and all(isinstance(item, int) for item in prompt)
            and capture is not None
            and capture.token_ids
        ):
            req_data["prompt"] = list(origin_prompt) + list(capture.token_ids)
            return True
        return False
    return False


def startup_log_paths() -> tuple[tuple[str, str], ...]:
    return (
        ("Prefill", os.environ.get("QWEN36_PREFILL_LOG", "/tmp/qwen36_pd_prefill.log")),
        ("Decode", os.environ.get("QWEN36_DECODE_LOG", "/tmp/qwen36_pd_decode.log")),
    )


class PDTopology:
    name = "pd"

    def __init__(
        self,
        cfg: config.GatewayConfig,
        prefiller_host: str,
        prefiller_port: int,
        decoder_host: str,
        decoder_port: int,
        prefill_client: httpx.AsyncClient | None = None,
        decode_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.cfg = cfg
        self.prefiller = (prefiller_host, prefiller_port)
        self.decoder = (decoder_host, decoder_port)
        self.prefill_backend = Backend(
            "prefill", prefiller_host, prefiller_port, client=prefill_client, display_name="Prefill"
        )
        self.decode_backend = Backend(
            "decode", decoder_host, decoder_port, client=decode_client, display_name="Decode"
        )
        self.prefill_client = self.prefill_backend.client
        self.decode_client = self.decode_backend.client
        self.monitor = ReadinessMonitor(
            {"prefill": self.prefill_backend, "decode": self.decode_backend},
            cfg.backend_check_interval,
        )
        self._tail_task: asyncio.Task | None = None

    def backend_readiness(self) -> dict[str, bool]:
        return self.monitor.snapshot()

    def is_ready(self) -> bool:
        return self.monitor.all_ready

    def healthcheck_fields(self) -> dict:
        snap = self.monitor.snapshot()
        return {
            "prefill_instances": 1,
            "decode_instances": 1,
            "ready_prefill": snap["prefill"],
            "ready_decode": snap["decode"],
        }

    def backend_client(self, role: str) -> Backend:
        if role == "prefill":
            return self.prefill_backend
        if role == "decode":
            return self.decode_backend
        raise KeyError(role)

    async def start(self) -> None:
        self.monitor.start()
        self._tail_task = asyncio.create_task(self.tail_startup_logs())

    async def close(self) -> None:
        if self._tail_task is not None:
            self._tail_task.cancel()
            await asyncio.gather(self._tail_task, return_exceptions=True)
            self._tail_task = None
        await self.monitor.stop()
        await self.prefill_backend.aclose()
        await self.decode_backend.aclose()

    async def tail_startup_logs(self) -> None:
        """把 P/D 启动日志带前缀转发到 stdout (docker logs 可见)。

        两者都 ready 后停止; 某个后端一直不起时 tail 持续进行 (崩溃循环时最
        需要这些日志)。从文件头开始读, 因此代理启动前已产生的日志会一次性补发。
        """
        paths = startup_log_paths()
        pos = {path: 0 for _tag, path in paths}
        buf = {path: b"" for _tag, path in paths}
        while not self.is_ready():
            for tag, path in paths:
                try:
                    size = os.path.getsize(path)
                except OSError:
                    continue
                if size < pos[path]:  # 文件被截断/轮转
                    pos[path] = 0
                    buf[path] = b""
                if size == pos[path]:
                    continue
                try:
                    with open(path, "rb") as f:
                        f.seek(pos[path])
                        data = f.read(size - pos[path])
                except OSError as e:
                    logger.warning("startup log tail %s: %s", path, e)
                    continue
                pos[path] = size
                chunk = buf[path] + data
                while b"\n" in chunk:
                    line, chunk = chunk.split(b"\n", 1)
                    buf[path] = chunk
                    text = line.decode("utf-8", errors="replace").rstrip("\r")
                    if text:
                        logger.info("[%s] %s", tag, text)
            await asyncio.sleep(1.0)
        logger.info("Both backends ready; stopping startup log tail")

    async def send_prefill_request(
        self, api: str, req_data: dict, request_id: str
    ) -> httpx.Response:
        payload = build_prefill_request(req_data)
        headers = auth_headers(request_id)
        max_attempts = max(1, self.cfg.max_retries)
        timeout = httpx.Timeout(
            connect=config.CONNECT_TIMEOUT_S,
            read=config.PREFILL_TIMEOUT_S,
            write=config.WRITE_TIMEOUT_S,
            pool=config.CONNECT_TIMEOUT_S,
        )
        for attempt in range(1, max_attempts + 1):
            try:
                response = await self.prefill_client.post(
                    f"/v1{api}", json=payload, headers=headers, timeout=timeout
                )
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 400 or attempt == max_attempts:
                    raise
                logger.warning("req=%s prefill attempt %d failed: %s", request_id, attempt, exc)
            except httpx.RequestError as exc:
                if attempt == max_attempts:
                    raise
                logger.warning("req=%s prefill attempt %d failed: %s", request_id, attempt, exc)
            delay = max(self.cfg.prefill_retry_delay, self.cfg.retry_delay) * (2 ** (attempt - 1))
            await asyncio.sleep(delay * (0.5 + random.random() * 0.5))

    async def stream_decode_response(
        self, api: str, req_data: dict, request_id: str
    ) -> AsyncIterator[bytes]:
        """解码流。仅允许在首个 chunk 发出之前重试; 发出后绝不重试."""
        headers = auth_headers(request_id)
        max_attempts = max(1, self.cfg.max_retries)
        for attempt in range(1, max_attempts + 1):
            first_chunk_sent = False
            try:
                async with self.decode_client.stream(
                    "POST", f"/v1{api}", json=req_data, headers=headers
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        response.raise_for_status()
                    async for chunk in response.aiter_bytes():
                        first_chunk_sent = True
                        yield chunk
                return
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 400 or attempt == max_attempts:
                    raise
                logger.warning("req=%s decode attempt %d failed: %s", request_id, attempt, exc)
            except httpx.RequestError as exc:
                if first_chunk_sent:
                    logger.error(
                        "req=%s decode stream interrupted after sending: %s", request_id, exc
                    )
                    raise
                if attempt == max_attempts:
                    raise
                logger.warning("req=%s decode attempt %d failed: %s", request_id, attempt, exc)
            except Exception as exc:
                if first_chunk_sent:
                    logger.error(
                        "req=%s decode stream interrupted after sending: %s", request_id, exc
                    )
                    raise
                if attempt == max_attempts:
                    raise
                logger.warning("req=%s decode attempt %d failed: %s", request_id, attempt, exc)
            delay = self.cfg.retry_delay * (2 ** (attempt - 1))
            await asyncio.sleep(delay * (0.5 + random.random() * 0.5))

    @staticmethod
    async def _replay_first_chunk(
        first_chunk: bytes, gen: AsyncIterator[bytes]
    ) -> AsyncIterator[bytes]:
        if first_chunk:
            yield first_chunk
        async for chunk in gen:
            yield chunk

    async def open_generation(
        self, api: str, payload: dict, ctx: RequestContext
    ) -> AsyncIterator[OutputEvent]:
        req_data = payload.copy()
        # chat 重算会原地修改 messages 里的 content；避免污染 ctx.original_payload。
        if isinstance(req_data.get("messages"), list):
            req_data["messages"] = [
                dict(item) if isinstance(item, dict) else item
                for item in req_data["messages"]
            ]
        if isinstance(req_data.get("prompt"), list):
            req_data["prompt"] = list(req_data["prompt"])
        request_id = ctx.request_id
        stream_flag = ctx.stream

        messages = req_data.get("messages")
        chat_flag = "messages" in req_data
        chat_last_index = None
        if "prompt" in req_data:
            origin_prompt = req_data["prompt"]
        elif isinstance(messages, list) and messages:
            chat_last_index = len(messages) - 1
            origin_prompt = messages[chat_last_index].get("content", "")
        else:
            origin_prompt = ""
        if req_data.get("max_completion_tokens") is not None:
            max_tokens_key = "max_completion_tokens"
        else:
            max_tokens_key = "max_tokens"
        origin_max_tokens = req_data.get(max_tokens_key)
        if not isinstance(origin_max_tokens, int):
            origin_max_tokens = 16

        # ---- 阶段 1: P prefill, 取 kv_transfer_params ----
        ctx.phase = "prefill"
        try:
            response = await self.send_prefill_request(api, req_data, request_id)
        except httpx.HTTPStatusError as exc:
            raise UpstreamHTTPError(
                exc.response.status_code,
                exc.response.content,
                media_type=exc.response.headers.get("content-type", "application/json"),
            ) from exc
        except httpx.RequestError as exc:
            raise BackendUnavailable(f"Prefill backend request to {api} failed: {exc}") from exc
        response_json = response.json()
        kv_transfer_params = response_json.get("kv_transfer_params") or {}
        # 无条件清掉旧值：重算时 P 若返回空，不能把上一次的 block ids 带进 decode。
        req_data.pop("kv_transfer_params", None)
        if kv_transfer_params:
            req_data["kv_transfer_params"] = kv_transfer_params
        prefiller_cached_tokens = extract_cached_tokens(response_json)
        ctx.reported_cached_tokens = prefiller_cached_tokens
        p_usage = response_json.get("usage")
        if isinstance(p_usage, dict):
            if isinstance(p_usage.get("prompt_tokens"), int):
                ctx.prompt_tokens = p_usage["prompt_tokens"]
            p_details = p_usage.get("prompt_tokens_details")
            if isinstance(p_details, dict) and isinstance(
                p_details.get("cached_tokens"), int
            ):
                ctx.cached_tokens_reported = True
        logger.debug(
            "req=%s kv_transfer=%s prefill_usage=%s",
            request_id,
            bool(kv_transfer_params),
            response_json.get("usage"),
        )

        # ---- 阶段 2: 预开 decode 流 (不变量 2): 失败可返回真实状态码 ----
        ctx.prefill_done_at = time.time()
        ctx.phase = "decode"
        if ctx.capture is not None:
            # 调试用：让 decode 回传 token id。prefill 侧已在 build_prefill_request 剥掉。
            req_data["return_token_ids"] = True
        gen = self.stream_decode_response(api, req_data, request_id)
        try:
            preopened_first = await gen.__anext__()
        except asyncio.CancelledError:
            await aclose_quietly(gen)
            raise
        except StopAsyncIteration:
            preopened_first = b""
        except httpx.HTTPStatusError as exc:
            await aclose_quietly(gen)
            raise UpstreamHTTPError(
                exc.response.status_code,
                exc.response.content,
                media_type=exc.response.headers.get("content-type", "application/json"),
            ) from exc
        except httpx.RequestError as exc:
            await aclose_quietly(gen)
            raise BackendUnavailable(f"Decode backend request to {api} failed: {exc}") from exc
        except Exception:
            await aclose_quietly(gen)
            raise

        async def generate_events() -> AsyncIterator[OutputEvent]:
            generated_token = ""
            continuation_text = ""
            capture = ctx.capture
            retry_count = 0
            completion_tokens = 0
            reported_cached = prefiller_cached_tokens
            cur_gen = self._replay_first_chunk(preopened_first, gen)
            try:
                while True:
                    recomputed = False
                    events = iter_output_events(cur_gen, stream_flag)
                    async for event in events:
                        if event.obj is None:
                            yield event
                            continue
                        chunk_json = event.obj
                        choices = chunk_json.get("choices", [])
                        if not choices:
                            # 流式末块 (stream_options.include_usage) 等无 choices 的 chunk
                            merge_cached_tokens_in_chunk(chunk_json, reported_cached)
                            yield OutputEvent(obj=chunk_json)
                            continue
                        if not stream_flag:
                            # 非流式: 单 JSON 响应, 回填 P 侧缓存命中数
                            merge_cached_tokens_in_chunk(chunk_json, reported_cached)

                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        message = choice.get("message") or {}
                        content = (
                            delta.get("content")
                            or message.get("content")
                            or choice.get("text")
                            or ""
                        )
                        reasoning = (
                            delta.get("reasoning")
                            or delta.get("reasoning_content")
                            or message.get("reasoning")
                            or message.get("reasoning_content")
                            or ""
                        )
                        generated_token += content
                        # 重算续写要带上 reasoning，否则思考模型会丢掉前半段思考。
                        continuation_text += reasoning + content
                        stop_reason = choice.get("stop_reason")
                        usage = chunk_json.get("usage") or {}
                        completion_tokens = (
                            (completion_tokens + 1)
                            if stream_flag
                            else completion_tokens + usage.get("completion_tokens", 0)
                        )

                        if stop_reason == "recomputed":
                            # 不变量 4: D 侧 KV 传输失败改本地重算, 拼回已生成 token 重跑
                            recomputed = True
                            retry_count += 1
                            ctx.retry_count = retry_count
                            budget = recompute_retry_budget(
                                origin_max_tokens, completion_tokens, retry_count
                            )
                            if budget is None:
                                logger.error(
                                    "req=%s recompute retry limit %d hit; terminating",
                                    request_id,
                                    config.MAX_RECOMPUTE_RETRIES,
                                )
                                yield OutputEvent(
                                    obj={
                                        "error": {
                                            "message": (
                                                "KV recompute retry limit "
                                                f"({config.MAX_RECOMPUTE_RETRIES}) exceeded"
                                            ),
                                            "type": "recompute_retry_exhausted",
                                            "code": "recompute_retry_exhausted",
                                        }
                                    }
                                )
                                return
                            if not _set_recompute_prompt(
                                req_data,
                                origin_prompt,
                                continuation_text,
                                chat_flag,
                                chat_last_index,
                                capture,
                            ):
                                logger.error(
                                    "req=%s recompute unsupported prompt type; terminating",
                                    request_id,
                                )
                                yield OutputEvent(
                                    obj={
                                        "error": {
                                            "message": (
                                                "Cannot recompute a request whose prompt is "
                                                "a token-id/batch list"
                                            ),
                                            "type": "recompute_unsupported",
                                            "code": "recompute_unsupported",
                                        }
                                    }
                                )
                                return
                            req_data[max_tokens_key] = budget
                            logger.info(
                                "req=%s recompute retry %d: completion_tokens=%d, %s=%d",
                                request_id,
                                retry_count,
                                completion_tokens,
                                max_tokens_key,
                                req_data[max_tokens_key],
                            )
                            ctx.phase = "prefill"
                            resp = await self.send_prefill_request(api, req_data, request_id)
                            resp_json = resp.json()
                            kvtp = resp_json.get("kv_transfer_params") or {}
                            req_data.pop("kv_transfer_params", None)
                            if kvtp:
                                req_data["kv_transfer_params"] = kvtp
                            reported_cached = extract_cached_tokens(resp_json)
                            ctx.reported_cached_tokens = reported_cached
                            p_usage = resp_json.get("usage")
                            if isinstance(p_usage, dict):
                                if isinstance(p_usage.get("prompt_tokens"), int):
                                    ctx.prompt_tokens = p_usage["prompt_tokens"]
                                p_details = p_usage.get("prompt_tokens_details")
                                if isinstance(p_details, dict) and isinstance(
                                    p_details.get("cached_tokens"), int
                                ):
                                    ctx.cached_tokens_reported = True
                            ctx.phase = "decode"
                            logger.info(
                                "req=%s recomputed: retry %d, new prefill_usage=%s",
                                request_id,
                                retry_count,
                                resp_json.get("usage"),
                            )
                            await aclose_quietly(events)
                            old_gen = cur_gen
                            cur_gen = self.stream_decode_response(api, req_data, request_id)
                            await aclose_quietly(old_gen)
                            break
                        if retry_count > 0 and not stream_flag:
                            # 非流式: 客户端只应看到最终拼接全文, 覆盖中间重算的输出
                            if chat_flag:
                                choice.setdefault("message", {})["content"] = generated_token
                            else:
                                choice["text"] = generated_token
                        yield OutputEvent(obj=chunk_json)
                    if not recomputed:
                        break
            finally:
                await aclose_quietly(cur_gen)

        return generate_events()

    async def fetch_models(self, request_id: str) -> bytes:
        for name, backend in (("prefill", self.prefill_backend), ("decode", self.decode_backend)):
            try:
                resp = await backend.client.get(
                    "/v1/models", headers=auth_headers(request_id), timeout=3.0
                )
                resp.raise_for_status()
                return resp.content
            except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                logger.warning("GET /models from %s failed: %s", name, exc)
        raise BackendUnavailable("All backend instances failed to serve /v1/models")

    async def reset_prefix_cache(self, params: dict) -> list[str]:
        failures: list[str] = []
        for name, backend in (("prefill", self.prefill_backend), ("decode", self.decode_backend)):
            try:
                resp = await backend.client.post(
                    "/reset_prefix_cache", params=params, timeout=10.0
                )
                resp.raise_for_status()
            except Exception as e:
                logger.error("reset_prefix_cache failed for %s: %s", backend.host, e)
                failures.append(backend.host)
        return failures

    def route_passthrough(self, method: str, path: str) -> PassthroughRoute:
        if not PASSTHROUGH_PATHS.allows(method, path):
            return PassthroughRoute()
        if path in ("/start_profile", "/stop_profile"):
            return PassthroughRoute(backends=("prefill", "decode"), aggregate="all")
        return PassthroughRoute(backends=("decode", "prefill"), aggregate="first")
