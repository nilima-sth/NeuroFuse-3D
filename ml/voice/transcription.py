import base64
import hashlib
import hmac
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

import numpy as np

from .audio import load_wav_audio
from .config import CFG, VOICE_TARGET_SR
from .lexicon import _map_xf_wp_to_pos
from .utils import clamp, normalize_text, tokenize_text

LOGGER = logging.getLogger(__name__)
_XUNFEI_HOST_SUFFIXES = (".xf-yun.com", ".xfyun.cn")

try:
    import websocket
except Exception:  # pragma: no cover - optional dependency
    websocket = None


@dataclass
class TranscriptResult:
    text: str
    source: str
    warnings: list[str]
    tokens: list[str]
    pos_tags: list[str]
    confidence: float


def _http_date_now():
    return datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")


def _validated_vendor_url(url, allowed_schemes):
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    trusted_host = any(hostname.endswith(suffix) for suffix in _XUNFEI_HOST_SUFFIXES)
    if parsed.scheme not in allowed_schemes or not trusted_host or parsed.username or parsed.password:
        raise ValueError("The transcription provider URL is not an approved Xunfei endpoint.")
    return url


def _json_dumps_compact(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _ws_auth_url(base_ws_url):
    base_ws_url = _validated_vendor_url(base_ws_url, {"wss"})
    parsed = urlparse(base_ws_url)
    host = parsed.netloc
    date = _http_date_now()
    path = parsed.path or "/"
    sig_origin = f"host: {host}\ndate: {date}\nGET {path} HTTP/1.1"
    sig_sha = hmac.new(CFG.xf_api_secret.encode(), sig_origin.encode(), hashlib.sha256).digest()
    signature = base64.b64encode(sig_sha).decode()
    auth_origin = (
        f'api_key="{CFG.xf_api_key}", algorithm="hmac-sha256", '
        f'headers="host date request-line", signature="{signature}"'
    )
    authorization = base64.b64encode(auth_origin.encode()).decode()
    query = urlencode({"authorization": authorization, "date": date, "host": host})
    sep = "&" if parsed.query else "?"
    return f"{base_ws_url}{sep}{query}"


def _build_xf_signed_headers(url, method, body_bytes, content_type):
    parsed = urlparse(url)
    host = parsed.netloc
    date = _http_date_now()
    digest_hash = hashlib.sha256(body_bytes).digest()
    digest = f"SHA-256={base64.b64encode(digest_hash).decode()}"
    sig_origin = f"host: {host}\ndate: {date}\n{method.upper()} {parsed.path or '/'} HTTP/1.1\ndigest: {digest}"
    sig_sha = hmac.new(CFG.xf_api_secret.encode(), sig_origin.encode(), hashlib.sha256).digest()
    signature = base64.b64encode(sig_sha).decode()
    authorization = (
        f'api_key="{CFG.xf_api_key}", algorithm="hmac-sha256", '
        f'headers="host date request-line digest", signature="{signature}"'
    )
    return {"host": host, "date": date, "digest": digest, "authorization": authorization, "content-type": content_type}


def _multipart_body(fields, files, boundary):
    boundary_bytes = boundary.encode()
    chunks = []
    for key, value in fields.items():
        chunks += [
            b"--" + boundary_bytes + b"\r\n",
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode(),
            str(value).encode(),
            b"\r\n",
        ]
    for fs in files:
        chunks += [
            b"--" + boundary_bytes + b"\r\n",
            (f'Content-Disposition: form-data; name="{fs["field"]}"; filename="{fs["filename"]}"\r\n').encode(),
            f"Content-Type: {fs['content_type']}\r\n\r\n".encode(),
            fs["data"],
            b"\r\n",
        ]
    chunks.append(b"--" + boundary_bytes + b"--\r\n")
    return b"".join(chunks)


def _xf_request_json(url, payload):
    url = _validated_vendor_url(url, {"https"})
    body = _json_dumps_compact(payload)
    headers = _build_xf_signed_headers(url=url, method="POST", body_bytes=body, content_type="application/json")
    req = Request(url, data=body, headers=headers, method="POST")
    try:
        # B310 is mitigated by HTTPS and vendor-host validation above.
        with urlopen(req, timeout=60) as response:  # nosec B310
            response_bytes = response.read()
    except HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            detail = "Provider error details unavailable."
        raise RuntimeError(f"Xunfei HTTP {exc.code}. {detail}".strip()) from exc
    return json.loads(response_bytes.decode("utf-8", errors="ignore")) if response_bytes else {}


def _xf_upload_small_file(raw_bytes):
    if len(raw_bytes) > CFG.xf_max_small_upload_bytes:
        raise ValueError("Audio file is larger than 30MB; chunked Xunfei upload is not yet enabled in this build.")
    request_id = f"voice-{uuid.uuid4().hex[:20]}"
    base_upload_url = _validated_vendor_url(CFG.xf_upload_url, {"https"})
    upload_url = f"{base_upload_url}?{urlencode(CFG.xf_upload_query)}"
    boundary = f"----xfboundary{uuid.uuid4().hex}"
    multipart = _multipart_body(
        fields={"app_id": CFG.xf_app_id, "request_id": request_id},
        files=[{"field": "data", "filename": "audio.wav", "content_type": "audio/wav", "data": raw_bytes}],
        boundary=boundary,
    )
    content_type = f"multipart/form-data; boundary={boundary}"
    headers = _build_xf_signed_headers(url=upload_url, method="POST", body_bytes=multipart, content_type=content_type)
    req = Request(upload_url, data=multipart, headers=headers, method="POST")
    try:
        # B310 is mitigated by HTTPS and vendor-host validation above.
        with urlopen(req, timeout=120) as response:  # nosec B310
            response_bytes = response.read()
    except HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            detail = "Provider error details unavailable."
        raise RuntimeError(f"Xunfei upload HTTP {exc.code}. {detail}".strip()) from exc
    payload = json.loads(response_bytes.decode("utf-8", errors="ignore")) if response_bytes else {}
    if payload.get("code") != 0:
        raise RuntimeError(f"Xunfei upload failed: {payload}")
    link_path = ((payload.get("data") or {}).get("link_path") or "").strip()
    if not link_path:
        raise RuntimeError(f"Xunfei upload did not return link_path: {payload}")
    parsed_upload = urlparse(CFG.xf_upload_url)
    return f"{parsed_upload.scheme}://{parsed_upload.netloc}{link_path}"


def _parse_xf_tokens(words, token_items):
    text = normalize_text(" ".join(words))
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    cleaned = normalize_text(text)
    tokens = tokenize_text(cleaned)
    pos_tags = [_map_xf_wp_to_pos(item.get("wp"), item.get("token", "")) for item in token_items if item.get("token")]
    return {"text": cleaned, "tokens": tokens, "pos_tags": pos_tags}


def _extract_text_from_xf_result(result_payload):
    lattice = result_payload.get("lattice") or []
    words, token_items = [], []
    for segment in lattice:
        onebest = ((segment or {}).get("json_1best") or {}).get("st", {})
        for rt in onebest.get("rt") or []:
            for ws in rt.get("ws") or []:
                for cw in ws.get("cw") or []:
                    token = (cw.get("w") or "").strip()
                    if token:
                        words.append(token)
                        token_items.append({"token": token, "wp": (cw.get("wp") or "").strip()})
    return _parse_xf_tokens(words, token_items)


def _extract_text_from_iat_payload(payload):
    ws_list = (((payload or {}).get("data") or {}).get("result") or {}).get("ws") or []
    words, token_items = [], []
    for segment in ws_list:
        for cw in segment.get("cw") or []:
            token = (cw.get("w") or "").strip()
            if token:
                words.append(token)
                token_items.append({"token": token, "wp": (cw.get("wp") or "").strip()})
    if not words:
        return {"text": "", "tokens": [], "pos_tags": []}
    rendered = words[0]
    for token in words[1:]:
        prev_char = rendered[-1:] if rendered else ""
        if re.match(r"[A-Za-z0-9]", token[:1] or "") and re.match(r"[A-Za-z0-9]", prev_char):
            rendered += f" {token}"
        elif token in {".", ",", "!", "?", ";", ":"}:
            rendered += token
        else:
            rendered += token
    rendered = re.sub(r"\s+([,.;:!?])", r"\1", rendered)
    return _parse_xf_tokens(words, token_items)


def _audio_to_pcm16le_16k(raw_bytes):
    sample_rate, audio = load_wav_audio(raw_bytes)
    if sample_rate != VOICE_TARGET_SR:
        from math import gcd

        from scipy import signal

        common_divisor = gcd(sample_rate, VOICE_TARGET_SR)
        audio = signal.resample_poly(audio, VOICE_TARGET_SR // common_divisor, sample_rate // common_divisor)
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767.0).astype(np.int16).tobytes()


def transcribe_audio_with_xunfei_iat_ws(raw_bytes):
    if websocket is None:
        return None
    if not (CFG.xf_app_id and CFG.xf_api_key and CFG.xf_api_secret):
        return None

    pcm_bytes = _audio_to_pcm16le_16k(raw_bytes)
    ws_url = _ws_auth_url(CFG.xf_iat_ws_url)
    ws = websocket.create_connection(ws_url, timeout=max(10, int(CFG.xf_poll_timeout)))
    text_parts, all_tokens, all_pos_tags = [], [], []
    frame_size = 8000

    try:
        business = {
            "language": CFG.xf_iat_language,
            "domain": CFG.xf_iat_domain,
            "accent": CFG.xf_iat_accent,
            "vad_eos": 5000,
            "dwa": "wpgs",
        }
        common = {"app_id": CFG.xf_app_id}
        index, first = 0, True

        while index < len(pcm_bytes):
            chunk = pcm_bytes[index : index + frame_size]
            index += frame_size
            status = 0 if first else (2 if index >= len(pcm_bytes) else 1)
            payload = {
                "data": {
                    "status": status,
                    "format": "audio/L16;rate=16000",
                    "encoding": "raw",
                    "audio": base64.b64encode(chunk).decode(),
                }
            }
            if first:
                payload["common"] = common
                payload["business"] = business
                first = False
            ws.send(json.dumps(payload))
            if status == 2:
                break
            time.sleep(0.04)

        while True:
            message = ws.recv()
            if not message:
                break
            response = json.loads(message)
            if response.get("code", 0) != 0:
                raise RuntimeError(f"Xunfei IAT error code={response.get('code')} msg={response.get('message')}")
            parsed = _extract_text_from_iat_payload(response)
            if parsed.get("text"):
                text_parts.append(parsed["text"])
            all_tokens.extend(parsed.get("tokens", []))
            all_pos_tags.extend(parsed.get("pos_tags", []))
            if int((response.get("data") or {}).get("status", 2)) == 2:
                break
    finally:
        try:
            ws.close()
        except Exception:
            LOGGER.debug("Unable to close Xunfei websocket cleanly", exc_info=True)

    merged = normalize_text("".join(text_parts))
    if not merged:
        return None
    return {"text": merged, "tokens": all_tokens, "pos_tags": all_pos_tags}


def transcribe_audio_with_xunfei(raw_bytes, language_task_type=None):
    if not (CFG.xf_app_id and CFG.xf_api_key and CFG.xf_api_secret):
        return None

    task_type = language_task_type or CFG.xf_task_type
    audio_url = _xf_upload_small_file(raw_bytes)
    request_id = f"voice-task-{uuid.uuid4().hex[:24]}"

    create_payload = {
        "common": {"app_id": CFG.xf_app_id, "uid": "alzimer-model"},
        "business": {"request_id": request_id, "task_type": task_type, "smoothproc": True, "colloqproc": False},
        "data": {
            "audio_url": audio_url,
            "audio_src": "http",
            "format": "audio/L16;rate=16000",
            "encoding": "wav",
            "audio_size": len(raw_bytes),
        },
    }
    created = _xf_request_json(CFG.xf_create_url, create_payload)
    if created.get("code") != 0:
        raise RuntimeError(f"Xunfei create task failed: {created}")
    task_id = ((created.get("data") or {}).get("task_id") or "").strip()
    if not task_id:
        raise RuntimeError(f"Xunfei create task did not return task_id: {created}")

    deadline = time.time() + CFG.xf_poll_timeout
    while time.time() < deadline:
        query_payload = {"common": {"app_id": CFG.xf_app_id}, "business": {"task_id": task_id}}
        queried = _xf_request_json(CFG.xf_query_url, query_payload)
        if queried.get("code") != 0:
            raise RuntimeError(f"Xunfei query failed: {queried}")
        data = queried.get("data") or {}
        status = str(data.get("task_status", ""))
        if status == "4":
            parsed = _extract_text_from_xf_result(data.get("result") or {})
            return parsed if parsed.get("text") else None
        if status in {"3", "5", "-1"}:
            raise RuntimeError(f"Xunfei task ended without success (status={status}): {queried}")
        time.sleep(CFG.xf_poll_interval)

    raise TimeoutError(f"Xunfei task timed out after {CFG.xf_poll_timeout:.0f} seconds.")


def resolve_transcript(raw_bytes, metadata):
    warnings = []
    manual_transcript = normalize_text(metadata.get("transcript", "") or "")
    if manual_transcript:
        tokens = tokenize_text(manual_transcript)
        confidence = clamp(0.45 + min(len(tokens), 120) / 240, 0.45, 0.95)
        return TranscriptResult(
            text=manual_transcript,
            source="manual",
            warnings=warnings,
            tokens=tokens,
            pos_tags=[],
            confidence=confidence,
        )

    try:
        transcribed, source = None, None
        if CFG.xf_transcribe_mode in {"iat_ws", "ws", "websocket"}:
            transcribed = transcribe_audio_with_xunfei_iat_ws(raw_bytes)
            source = "xunfei-iat-ws"
        if not transcribed:
            transcribed = transcribe_audio_with_xunfei(raw_bytes)
            source = "xunfei-ost-http"
        if transcribed:
            if isinstance(transcribed, dict):
                text = normalize_text(transcribed.get("text", ""))
                tokens = transcribed.get("tokens") or tokenize_text(text)
                pos_tags = transcribed.get("pos_tags") or []
            else:
                text = normalize_text(str(transcribed))
                tokens = tokenize_text(text)
                pos_tags = []
            confidence = 0.75 if "iat" in str(source) else 0.68
            confidence = clamp(confidence + min(len(tokens), 120) / 400, 0.50, 0.98)
            return TranscriptResult(
                text=text, source=source, warnings=warnings, tokens=tokens, pos_tags=pos_tags, confidence=confidence
            )
    except Exception as exc:
        warnings.append(f"Xunfei transcription was unavailable ({exc}).")

    warnings.append(
        "No transcript was available. Paste a transcript manually if you want language-based features included."
    )
    return TranscriptResult(text="", source="unavailable", warnings=warnings, tokens=[], pos_tags=[], confidence=0.0)
