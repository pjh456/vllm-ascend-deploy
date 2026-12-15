#!/usr/bin/env python3
"""qwen36 PD 分离 (1P1D) 代理 —— vllm-ascend 官方示例的精简版.

相比官方 load_balance_proxy_server_example.py 删除:
  - 多实例调度脚手架: min-heap 打分 / taint / drain / waiting-nodes /
    NodeListener 线程 / /instances/add|remove 路由
  - 多 worker 进程支持: SchedulerManager RPC / authkey / manager 配置文件
  - 请求打分函数与 P 侧 KV 压力记账 (仅服务于 heap 选择, 单实例下零作用)

保留 (五条正确性不变量, 修改时勿破坏):
  1. 每条路径 (正常/断开/异常/重试) 都释放 active 计数, release() 只许一次
  2. 提交 200 响应头之前预开 decode 流: decode 侧 4xx/5xx 能返回真实状态码;
     预读的首 chunk 重放回流中
  3. 监听客户端断开 (http.disconnect), 取消任务并经由 generator finally 释放
  4. stop_reason == "recomputed" (D 侧 KV 传输失败改本地重算) 时, 把已生成
     token 拼回 prompt 重新 prefill 续跑
  5. 首个 chunk 已发给客户端之后绝不重试 (first_chunk_sent 守卫)

端点: /v1/completions, /v1/chat/completions, /v1/models, /healthcheck,
/metrics, /reset_prefix_cache。日志双写 /tmp/pd_proxy.log (可用 LB_PROXY_LOG_FILE
覆盖) + stdout (docker logs 可见)。

启动行为:
  - 就绪门控: 轮询 P/D 的 /health (默认 5s); 两者都 ready 之前, 新请求直接
    返回干净的 503 backends_not_ready (不喷 traceback); ready 后每 15s 复查,
    后端掉线时降级回 503 并告警, 恢复后自动重新服务
  - 启动日志 tail: 两者 ready 之前, 把 P/D 启动日志 (qwen36.sh 里重定向的
    /tmp/qwen36_pd_{prefill,decode}.log, 可用 QWEN36_PREFILL_LOG /
    QWEN36_DECODE_LOG 覆盖) 带 [Prefill]/[Decode] 前缀转发到 stdout;
    都 ready 后停止, 此后只输出本进程日志。某个后端一直不起 (崩溃循环) 时
    tail 持续进行——这正是最需要这些日志的时候
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import random
import sys
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from typing import AsyncIterator

# pd_proxy.py 既可能被直接执行（router_entry.py 用 execv），也可能被测试用
# spec_from_file_location 加载；两种情况都要保证 shim/ 在 sys.path 上。
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect

from pdproxy import metrics
from pdproxy.capture import _TokenCapture, _maybe_record_repetition, _sanitize_stream
from pdproxy.config import (
    BACKEND_CHECK_TIMEOUT_S,
    BACKEND_FAILURES_BEFORE_DOWN,
    CAPTURE_TOKEN_IDS,
    CONNECT_TIMEOUT_S,
    MAX_BODY_BYTES,
    MAX_INFLIGHT,
    MAX_RECOMPUTE_RETRIES,
    PREFILL_TIMEOUT_S,
    RESET_TOKEN,
    WRITE_TIMEOUT_S,
    Args,
    get_args,
    parse_args,
)
from pdproxy.sse import (
    aclose_quietly,
    encode_response_chunk,
    event_payload,
    extract_cached_tokens,
    iter_stream_events,
    loads as json_loads,
    merge_cached_tokens_in_chunk,
)

try:
    import uvloop

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass

logger = logging.getLogger("pd_proxy")

def recompute_max_tokens(origin_max_tokens: int, completion_tokens: int, retry_count: int) -> int:
    """重算后剩余的 output 预算; 晚到的重算可能已超过原预算, 必须钳到 >=1."""
    return max(1, origin_max_tokens - completion_tokens + retry_count)


def recompute_retry_budget(
    origin_max_tokens: int, completion_tokens: int, retry_count: int
) -> int | None:
    """返回本轮重算的 max_tokens; 超过重试上限时返回 None (调用方终止)."""
    if retry_count > MAX_RECOMPUTE_RETRIES:
        return None
    return recompute_max_tokens(origin_max_tokens, completion_tokens, retry_count)


def setup_logging(log_level: str) -> None:
    """双写: 日志文件 + stdout (容器 runtime 捕获 stdout -> docker logs)."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    file_handler = logging.FileHandler(
        os.environ.get("LB_PROXY_LOG_FILE", "/tmp/pd_proxy.log"), encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    root.setLevel(logging.WARNING)
    logger.setLevel(getattr(logging, log_level.upper()))


# ---------------------------------------------------------------------------
# 运行时 (单 prefiller + 单 decoder)
# ---------------------------------------------------------------------------


def build_server_url(host: str, port: int) -> str:
    url = f"http://{host}:{port}"
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address):
            url = f"http://[{host}]:{port}"
    except ValueError:
        pass
    return url


@dataclass
class Runtime:
    prefiller: tuple[str, int]
    decoder: tuple[str, int]
    prefill_client: httpx.AsyncClient
    decode_client: httpx.AsyncClient
    active_requests: int = 0
    total_requests: int = 0
    ready_prefill: bool = False
    ready_decode: bool = False


_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    if _runtime is None:
        raise RuntimeError("runtime not initialized")
    return _runtime


# ---------------------------------------------------------------------------
# 后端就绪检查 + 启动日志 tail
# ---------------------------------------------------------------------------


async def check_backend(client: httpx.AsyncClient) -> bool:
    try:
        resp = await client.get("/models", timeout=BACKEND_CHECK_TIMEOUT_S)
        return resp.status_code == 200
    except (httpx.RequestError, httpx.HTTPStatusError):
        return False


async def readiness_loop(rt: Runtime) -> None:
    """轮询 P/D /models。未 ready 时 handle_pd 返回 503; ready 后慢速复查,
    后端连续失败 N 次才降级 (避免长 prefill 期间短暂超时导致 503 抖动),
    恢复后自动重新服务."""
    args = get_args()
    prefill_failures = 0
    decode_failures = 0
    while True:
        interval = args.backend_check_interval
        prefill_ok = await check_backend(rt.prefill_client)
        decode_ok = await check_backend(rt.decode_client)
        if prefill_ok:
            prefill_failures = 0
            if not rt.ready_prefill:
                rt.ready_prefill = True
                logger.info("Prefill backend ready")
        else:
            prefill_failures += 1
            if rt.ready_prefill and prefill_failures >= BACKEND_FAILURES_BEFORE_DOWN:
                rt.ready_prefill = False
                logger.warning(
                    "Prefill backend unavailable (%d consecutive checks); "
                    "rejecting new requests until it recovers",
                    prefill_failures,
                )
        if decode_ok:
            decode_failures = 0
            if not rt.ready_decode:
                rt.ready_decode = True
                logger.info("Decode backend ready")
        else:
            decode_failures += 1
            if rt.ready_decode and decode_failures >= BACKEND_FAILURES_BEFORE_DOWN:
                rt.ready_decode = False
                logger.warning(
                    "Decode backend unavailable (%d consecutive checks); "
                    "rejecting new requests until it recovers",
                    decode_failures,
                )
        metrics.set_backend_ready("prefill", rt.ready_prefill)
        metrics.set_backend_ready("decode", rt.ready_decode)
        if rt.ready_prefill and rt.ready_decode:
            interval = 15.0
        await asyncio.sleep(interval)


def startup_log_paths() -> tuple[tuple[str, str], ...]:
    return (
        ("Prefill", os.environ.get("QWEN36_PREFILL_LOG", "/tmp/qwen36_pd_prefill.log")),
        ("Decode", os.environ.get("QWEN36_DECODE_LOG", "/tmp/qwen36_pd_decode.log")),
    )


async def tail_startup_logs(rt: Runtime) -> None:
    """把 P/D 启动日志带前缀转发到 stdout (docker logs 可见)。

    两者都 ready 后停止; 某个后端一直不起时 tail 持续进行 (崩溃循环时最
    需要这些日志)。从文件头开始读, 因此代理启动前已产生的日志会一次性补发。
    """
    paths = startup_log_paths()
    pos = {path: 0 for _tag, path in paths}
    buf = {path: b"" for _tag, path in paths}
    while not (rt.ready_prefill and rt.ready_decode):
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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _runtime
    args = get_args()
    limits = httpx.Limits(max_connections=100000, max_keepalive_connections=100000)
    # decode 可能长时间无新 token（长 prefill/排队），read 不设上限；connect 必须有界，
    # 否则后端挂死时请求会永久占住 inflight。prefill 的总时长在 send_prefill_request 里覆盖。
    timeout = httpx.Timeout(
        connect=CONNECT_TIMEOUT_S, read=None, write=WRITE_TIMEOUT_S, pool=CONNECT_TIMEOUT_S
    )
    _runtime = Runtime(
        prefiller=(args.prefiller_host, args.prefiller_port),
        decoder=(args.decoder_host, args.decoder_port),
        prefill_client=httpx.AsyncClient(
            timeout=timeout,
            base_url=build_server_url(args.prefiller_host, args.prefiller_port) + "/v1",
            limits=limits,
        ),
        decode_client=httpx.AsyncClient(
            timeout=timeout,
            base_url=build_server_url(args.decoder_host, args.decoder_port) + "/v1",
            limits=limits,
        ),
    )
    logger.info(
        "proxy up; prefill=%s:%d decode=%s:%d (waiting for readiness)",
        args.prefiller_host,
        args.prefiller_port,
        args.decoder_host,
        args.decoder_port,
    )
    metrics.set_inflight(0)
    metrics.set_backend_ready("prefill", False)
    metrics.set_backend_ready("decode", False)
    readiness_task = asyncio.create_task(readiness_loop(_runtime))
    tail_task = asyncio.create_task(tail_startup_logs(_runtime))
    try:
        yield
    finally:
        for task in (readiness_task, tail_task):
            task.cancel()
        await asyncio.gather(readiness_task, tail_task, return_exceptions=True)
        await _runtime.prefill_client.aclose()
        await _runtime.decode_client.aclose()
        _runtime = None


# ---------------------------------------------------------------------------
# 请求转换 / chunk 处理
# ---------------------------------------------------------------------------


def next_req_id() -> str:
    return str(uuid.uuid4())


def auth_headers(request_id: str) -> dict[str, str]:
    headers = {"X-Request-Id": request_id}
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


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


# ---------------------------------------------------------------------------
# 上游请求
# ---------------------------------------------------------------------------


async def send_prefill_request(api: str, req_data: dict, request_id: str) -> httpx.Response:
    args = get_args()
    rt = get_runtime()
    payload = build_prefill_request(req_data)
    headers = auth_headers(request_id)
    max_attempts = max(1, args.max_retries)
    timeout = httpx.Timeout(
        connect=CONNECT_TIMEOUT_S,
        read=PREFILL_TIMEOUT_S,
        write=WRITE_TIMEOUT_S,
        pool=CONNECT_TIMEOUT_S,
    )
    for attempt in range(1, max_attempts + 1):
        try:
            response = await rt.prefill_client.post(
                api, json=payload, headers=headers, timeout=timeout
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
        delay = max(args.prefill_retry_delay, args.retry_delay) * (2 ** (attempt - 1))
        await asyncio.sleep(delay * (0.5 + random.random() * 0.5))


async def stream_decode_response(
    api: str, req_data: dict, request_id: str
) -> AsyncIterator[bytes]:
    """解码流。仅允许在首个 chunk 发出之前重试; 发出后绝不重试."""
    args = get_args()
    rt = get_runtime()
    headers = auth_headers(request_id)
    max_attempts = max(1, args.max_retries)
    for attempt in range(1, max_attempts + 1):
        first_chunk_sent = False
        try:
            async with rt.decode_client.stream("POST", api, json=req_data, headers=headers) as response:
                if response.status_code >= 400:
                    # 缓冲上游错误体再抛出, 让调用方拿到真实原因与状态码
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
                # 已经向客户端发过数据，不能重试；但也不能静默 EOF，否则客户端会把
                # 截断的 200 当成完整回答（表现为 IncompleteRead / 提前结束）。
                logger.error("req=%s decode stream interrupted after sending: %s", request_id, exc)
                raise
            if attempt == max_attempts:
                raise
            logger.warning("req=%s decode attempt %d failed: %s", request_id, attempt, exc)
        except Exception as exc:
            if first_chunk_sent:
                logger.error("req=%s decode stream interrupted after sending: %s", request_id, exc)
                raise
            if attempt == max_attempts:
                raise
            logger.warning("req=%s decode attempt %d failed: %s", request_id, attempt, exc)
        delay = args.retry_delay * (2 ** (attempt - 1))
        await asyncio.sleep(delay * (0.5 + random.random() * 0.5))


async def _replay_first_chunk(first_chunk: bytes, gen: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """重放预读的首 chunk, 再续接 gen (预开流用于在提交响应头前探 decode 状态)."""
    if first_chunk:
        yield first_chunk
    async for chunk in gen:
        yield chunk


def _set_recompute_prompt(
    req_data: dict,
    origin_prompt,
    generated_text: str,
    chat_flag: bool,
    chat_last_index: int | None,
    capture: "_TokenCapture | None",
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


# ---------------------------------------------------------------------------
# 客户端断开
# ---------------------------------------------------------------------------


async def listen_for_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            break


def with_cancellation(handler_func):
    @wraps(handler_func)
    async def wrapper(*args, **kwargs):
        request = kwargs["request"]
        handler_task = asyncio.create_task(handler_func(*args, **kwargs))
        cancellation_task = asyncio.create_task(listen_for_disconnect(request))
        done, pending = await asyncio.wait(
            [handler_task, cancellation_task], return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        if pending:
            # 等取消真正落地：release()/capture.finish()/上游流关闭都在 finally 里。
            await asyncio.gather(*pending, return_exceptions=True)
        if handler_task in done:
            return handler_task.result()
        return None

    return wrapper


# ---------------------------------------------------------------------------
# 核心: 两段式 PD 处理
# ---------------------------------------------------------------------------


async def handle_pd(api: str, request: Request):
    rt = get_runtime()
    if not (rt.ready_prefill and rt.ready_decode):
        # 启动窗口: 干净 503, 不打 traceback (模型加载要几分钟)
        logger.warning(
            "%s rejected: backends not ready (prefill=%s decode=%s)",
            api,
            rt.ready_prefill,
            rt.ready_decode,
        )
        metrics.observe_request(api, False, 503, 0.0)
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": "Prefill/decode backends are starting; retry shortly",
                    "type": "server_error",
                    "code": "backends_not_ready",
                }
            },
        )
    if MAX_INFLIGHT > 0 and rt.active_requests >= MAX_INFLIGHT:
        logger.warning(
            "%s rejected: inflight %d >= limit %d", api, rt.active_requests, MAX_INFLIGHT
        )
        metrics.observe_request(api, False, 429, 0.0)
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": "1"},
            content={
                "error": {
                    "message": f"Proxy inflight limit ({MAX_INFLIGHT}) reached; retry shortly",
                    "type": "rate_limit_error",
                    "code": "too_many_requests",
                }
            },
        )
    released = False

    def release() -> None:
        """active 计数只许释放一次 (不变量 1)."""
        nonlocal released
        if not released:
            released = True
            rt.active_requests = max(0, rt.active_requests - 1)
            metrics.set_inflight(rt.active_requests)

    try:
        try:
            req_body = await request.body()
        except ClientDisconnect:
            return Response(status_code=499)
        if MAX_BODY_BYTES > 0 and len(req_body) > MAX_BODY_BYTES:
            return JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "message": f"Request body exceeds {MAX_BODY_BYTES} bytes",
                        "type": "invalid_request_error",
                        "code": "body_too_large",
                    }
                },
            )
        try:
            req_data = json_loads(req_body)
        except (ValueError, TypeError):
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "Request body is not valid JSON",
                        "type": "invalid_request_error",
                        "code": "invalid_json",
                    }
                },
            )
        if not isinstance(req_data, dict):
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "Request body must be a JSON object",
                        "type": "invalid_request_error",
                        "code": "invalid_json",
                    }
                },
            )
        request_length = len(req_body)
        stream_flag = bool(req_data.get("stream", False))
        messages = req_data.get("messages")
        chat_flag = "messages" in req_data
        chat_last_index = None
        if "prompt" in req_data:
            origin_prompt = req_data["prompt"]
        elif isinstance(messages, list) and messages:
            # chat 续写要拼到最后一条 message（通常是 user），不是 messages[0]。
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

        # 透传客户端 request id，压测/抓 token 时才能和 proxy 日志对齐。
        request_id = (request.headers.get("x-request-id") or "").strip()[:200] or next_req_id()
        rt.active_requests += 1
        rt.total_requests += 1
        metrics.set_inflight(rt.active_requests)
        request_start = time.time()
        client_ip = (
            (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
            or (request.client.host if request.client else "-")
        )
        logger.info(
            "req=%s ip=%s api=%s stream=%s bytes=%d",
            request_id,
            client_ip,
            api,
            stream_flag,
            request_length,
        )

        # ---- 阶段 1: P prefill, 取 kv_transfer_params ----
        response = await send_prefill_request(api, req_data, request_id)
        response_json = response.json()
        kv_transfer_params = response_json.get("kv_transfer_params") or {}
        # 无条件清掉旧值：重算时 P 若返回空，不能把上一次的 block ids 带进 decode。
        req_data.pop("kv_transfer_params", None)
        if kv_transfer_params:
            req_data["kv_transfer_params"] = kv_transfer_params
        prefiller_cached_tokens = extract_cached_tokens(response_json)
        logger.debug(
            "req=%s kv_transfer=%s prefill_usage=%s",
            request_id,
            bool(kv_transfer_params),
            response_json.get("usage"),
        )

        # ---- 阶段 2: 预开 decode 流 (不变量 2): 失败可返回真实状态码 ----
        prefill_done = time.time()
        logger.debug("req=%s phase_prefill %.3fs", request_id, prefill_done - request_start)
        if CAPTURE_TOKEN_IDS:
            # 调试用：让 decode 回传 token id。prefill 侧已在 build_prefill_request 剥掉。
            req_data["return_token_ids"] = True
        gen = stream_decode_response(api, req_data, request_id)
        try:
            preopened_first = await gen.__anext__()
        except asyncio.CancelledError:
            release()
            raise
        except StopAsyncIteration:
            preopened_first = b""
        except httpx.HTTPStatusError as exc:
            release()
            return Response(
                content=exc.response.content,
                status_code=exc.response.status_code,
                media_type="application/json",
            )
        except httpx.RequestError as exc:
            release()
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": f"Decode backend request to {api} failed: {exc}",
                        "type": "upstream_error",
                        "code": "decode_backend_unavailable",
                    }
                },
            )

        async def generate_stream() -> AsyncIterator[bytes]:
            generated_token = ""
            continuation_text = ""
            capture = (
                _TokenCapture(request_id, req_data, stream_flag) if CAPTURE_TOKEN_IDS else None
            )
            first_chunk_at: float | None = None
            retry_count = 0
            completion_tokens = 0
            reported_cached = prefiller_cached_tokens
            status_label = "200"

            def _wrap(gen: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
                if capture is None:
                    return gen
                return _sanitize_stream(gen, capture, stream_flag)

            cur_gen = _wrap(_replay_first_chunk(preopened_first, gen))
            try:
                while True:
                    recomputed = False
                    events = iter_stream_events(cur_gen, stream_flag)
                    async for event, is_sse in events:
                        if first_chunk_at is None:
                            first_chunk_at = time.time()
                        payload = event_payload(event, is_sse)
                        if payload is None:
                            yield event + b"\n\n" if is_sse else event
                            continue
                        try:
                            chunk_json = json_loads(payload)
                        except (ValueError, TypeError):
                            yield event + b"\n\n" if is_sse else event
                            continue

                        choices = chunk_json.get("choices", [])
                        if not choices:
                            # 流式末块 (stream_options.include_usage) 等无 choices 的 chunk
                            merge_cached_tokens_in_chunk(chunk_json, reported_cached)
                            yield encode_response_chunk(chunk_json, is_sse)
                            continue
                        if not stream_flag:
                            # 非流式: 单 JSON 响应, 回填 P 侧缓存命中数
                            merge_cached_tokens_in_chunk(chunk_json, reported_cached)

                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        message = choice.get("message") or {}
                        content = (
                            delta.get("content") or message.get("content") or choice.get("text") or ""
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
                            budget = recompute_retry_budget(
                                origin_max_tokens, completion_tokens, retry_count
                            )
                            if budget is None:
                                logger.error(
                                    "req=%s recompute retry limit %d hit; terminating",
                                    request_id,
                                    MAX_RECOMPUTE_RETRIES,
                                )
                                yield encode_response_chunk(
                                    {
                                        "error": {
                                            "message": (
                                                "KV recompute retry limit "
                                                f"({MAX_RECOMPUTE_RETRIES}) exceeded"
                                            ),
                                            "type": "recompute_retry_exhausted",
                                            "code": "recompute_retry_exhausted",
                                        }
                                    },
                                    is_sse,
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
                                yield encode_response_chunk(
                                    {
                                        "error": {
                                            "message": (
                                                "Cannot recompute a request whose prompt is "
                                                "a token-id/batch list"
                                            ),
                                            "type": "recompute_unsupported",
                                            "code": "recompute_unsupported",
                                        }
                                    },
                                    is_sse,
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
                            resp = await send_prefill_request(api, req_data, request_id)
                            resp_json = resp.json()
                            kvtp = resp_json.get("kv_transfer_params") or {}
                            req_data.pop("kv_transfer_params", None)
                            if kvtp:
                                req_data["kv_transfer_params"] = kvtp
                            reported_cached = extract_cached_tokens(resp_json)
                            logger.info(
                                "req=%s recomputed: retry %d, new prefill_usage=%s",
                                request_id,
                                retry_count,
                                resp_json.get("usage"),
                            )
                            await aclose_quietly(events)
                            old_gen = cur_gen
                            cur_gen = _wrap(stream_decode_response(api, req_data, request_id))
                            await aclose_quietly(old_gen)
                            break
                        if retry_count > 0 and not stream_flag:
                            # 非流式: 客户端只应看到最终拼接全文, 覆盖中间重算的输出
                            if chat_flag:
                                choice.setdefault("message", {})["content"] = generated_token
                            else:
                                choice["text"] = generated_token
                        yield encode_response_chunk(chunk_json, is_sse)
                    if not recomputed:
                        break
            except asyncio.CancelledError:
                status_label = "499"
                logger.warning("req=%s client cancelled; releasing", request_id)
                raise
            except Exception as exc:
                status_label = "502"
                logger.exception("req=%s decode stream error", request_id)
                if stream_flag:
                    # 错误事件 + raise: 不能让客户端把截断的流当成正常结束。
                    yield encode_response_chunk(
                        {
                            "error": {
                                "message": f"Decode stream failed: {exc}",
                                "type": "upstream_error",
                                "code": "decode_stream_failed",
                            }
                        },
                        True,
                    )
                raise
            finally:
                await aclose_quietly(cur_gen)
                release()

                def _finish_observability() -> None:
                    if capture is not None:
                        capture.finish(
                            generated_token,
                            completion_tokens,
                            retry_count,
                            reported_cached,
                            time.time() - request_start,
                            stream_flag,
                        )
                    _maybe_record_repetition(
                        request_id,
                        req_data,
                        generated_token,
                        completion_tokens,
                        retry_count,
                        reported_cached,
                    )

                # 抓取/结巴检测是同步 CPU+文件 IO，放线程里，别阻塞事件循环。
                try:
                    await asyncio.shield(asyncio.to_thread(_finish_observability))
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception("req=%s observability flush failed", request_id)

                elapsed = time.time() - request_start
                ttft = (first_chunk_at - request_start) if (stream_flag and first_chunk_at) else None
                prefill_elapsed = prefill_done - request_start
                metrics.observe_request(api, stream_flag, status_label, elapsed, ttft, prefill_elapsed)
                logger.info(
                    "req=%s ip=%s api=%s done: stream=%s status=%s tokens=%d retries=%d "
                    "reported_cached=%d prefill=%.2fs ttft=%.2fs elapsed=%.2fs",
                    request_id,
                    client_ip,
                    api,
                    stream_flag,
                    status_label,
                    completion_tokens,
                    retry_count,
                    reported_cached,
                    prefill_elapsed,
                    ttft if ttft is not None else -1.0,
                    elapsed,
                )

        if not stream_flag:
            # 非流式先整包收完，返回真实 Content-Length / 状态码，而不是 chunked。
            try:
                body = b"".join([chunk async for chunk in generate_stream()])
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("req=%s non-stream generation failed", request_id)
                return JSONResponse(
                    status_code=502,
                    content={
                        "error": {
                            "message": "Decode stream failed before completion",
                            "type": "upstream_error",
                            "code": "decode_stream_failed",
                        }
                    },
                )
            if not body:
                return JSONResponse(
                    status_code=502,
                    content={
                        "error": {
                            "message": "Decode backend returned an empty response",
                            "type": "upstream_error",
                            "code": "empty_decode_response",
                        }
                    },
                )
            return Response(content=body, media_type="application/json")

        return StreamingResponse(
            generate_stream(), media_type="text/event-stream; charset=utf-8"
        )
    except httpx.HTTPStatusError as e:
        release()
        try:
            return JSONResponse(e.response.json(), status_code=e.response.status_code)
        except Exception:
            return JSONResponse(
                {"error": {"message": e.response.text or "upstream error"}},
                status_code=e.response.status_code,
            )
    except Exception:
        release()
        logger.exception("Error handling %s request", api)
        raise


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------

app = FastAPI(lifespan=lifespan)


@app.post("/v1/completions")
@with_cancellation
async def handle_completions(request: Request):
    return await handle_pd("/completions", request)


@app.post("/v1/chat/completions")
@with_cancellation
async def handle_chat_completions(request: Request):
    return await handle_pd("/chat/completions", request)


@app.get("/v1/models")
async def handle_models():
    rt = get_runtime()
    request_id = next_req_id()
    for name, client in (("prefill", rt.prefill_client), ("decode", rt.decode_client)):
        try:
            resp = await client.get("/models", headers=auth_headers(request_id), timeout=3.0)
            resp.raise_for_status()
            return Response(content=resp.content, media_type="application/json")
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            logger.warning("GET /models from %s failed: %s", name, exc)
    return JSONResponse(
        status_code=503, content={"error": "All backend instances failed to serve /v1/models"}
    )


@app.get("/healthcheck")
async def healthcheck():
    rt = get_runtime()
    ready = rt.ready_prefill and rt.ready_decode
    payload = {
        "status": "ok" if ready else "degraded",
        "prefill_instances": 1,
        "decode_instances": 1,
        "ready_prefill": rt.ready_prefill,
        "ready_decode": rt.ready_decode,
        "active_requests": rt.active_requests,
        "total_requests": rt.total_requests,
    }
    # 后端未就绪时返回 503，让 LB / compose healthcheck 不再把流量打进来拿 503。
    return JSONResponse(status_code=200 if ready else 503, content=payload)


@app.get("/metrics")
async def metrics_endpoint():
    rendered = metrics.render()
    if rendered is None:
        return JSONResponse(status_code=404, content={"error": "metrics disabled"})
    payload, content_type = rendered
    return Response(content=payload, media_type=content_type)


@app.post("/reset_prefix_cache")
async def reset_prefix_cache(request: Request):
    if RESET_TOKEN:
        if request.headers.get("authorization", "") != f"Bearer {RESET_TOKEN}":
            return JSONResponse(status_code=401, content={"error": "unauthorized"})
    rt = get_runtime()
    params = dict(request.query_params)
    failures = []
    for name, client, (host, _port) in (
        ("prefill", rt.prefill_client, rt.prefiller),
        ("decode", rt.decode_client, rt.decoder),
    ):
        try:
            url = build_server_url(host, _port) + "/reset_prefix_cache"
            resp = await client.post(url, params=params, timeout=10.0)
            resp.raise_for_status()
        except Exception as e:
            logger.error("reset_prefix_cache failed for %s: %s", host, e)
            failures.append(host)
    if failures:
        return JSONResponse(status_code=500, content={"failed": failures})
    return Response(status_code=200)


def main() -> None:
    args = get_args()
    setup_logging(args.log_level)
    # 关掉 uvicorn 的 access log：/healthcheck 每 5-15 秒一次会把日志刷满，
    # 真正的请求生命周期日志由本模块的 logger 输出（req=... prefill=... ttft=...）。
    # graceful shutdown：滚动重启时给在途请求最多 30s 收尾。
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        access_log=False,
        timeout_graceful_shutdown=30,
        timeout_keep_alive=30,
        backlog=2048,
    )


if __name__ == "__main__":
    main()
