"""
app/translator.py
Dịch vụ dịch câu phản hồi Tiếng Việt -> Tiếng Anh cho UIT-VSFC Dashboard.
Sử dụng Azure Cognitive Translator v3 (cấu hình qua biến môi trường / .env / st.secrets)
và dự phòng bản dịch chuẩn cho các kịch bản mẫu khi ngoại tuyến hoặc chưa cấu hình key.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Dict, Optional, TypedDict
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

sys.dont_write_bytecode = True

DEFAULT_AZURE_ENDPOINT = "https://api.cognitive.microsofttranslator.com"
DEFAULT_AZURE_REGION = "eastasia"

PRESET_EN_TRANSLATIONS: Dict[str, str] = {
    "Thầy cô giảng dạy rất nhiệt tình, giải đáp thắc mắc chi tiết và hỗ trợ sinh viên hết mình.": (
        "The lecturers teach very enthusiastically, answer questions in detail, and support students wholeheartedly."
    ),
    "Giảng viên vào lớp trễ, giảng bài quá nhanh và không hướng dẫn sinh viên làm bài tập.": (
        "The lecturer arrives late to class, lectures too fast, and does not guide students on assignments."
    ),
    "Phòng học khang trang, máy lạnh chạy êm và máy chiếu phục vụ thuyết trình rất sắc nét.": (
        "The classroom is spacious, the air conditioner runs quietly, and the presentation projector is very sharp."
    ),
    "Phòng học quá nóng bức, máy lạnh bị hỏng và kết nối wifi liên tục bị rớt mạng.": (
        "The classroom is overly hot, the air conditioner is broken, and the Wi-Fi connection keeps dropping."
    ),
    "Nội dung môn học rất thực tế, bài tập lớn giúp nâng cao kỹ năng nghề nghiệp rõ rệt.": (
        "The course content is very practical, and the major project noticeably improves career skills."
    ),
    "Lịch thi bố trí quá dày đặc và chương trình học quá nặng về lý thuyết hàn lâm.": (
        "The exam schedule is too tightly packed, and the curriculum is overly heavy on academic theory."
    ),
    "Nhà trường đã thông báo thời hạn đóng học phí và mở cổng đăng ký môn học học kỳ mới.": (
        "The university has announced the tuition payment deadline and opened course registration for the new semester."
    ),
    "Cảm ơn nhà trường đã tạo cơ hội cho sinh viên trải nghiệm phòng học xông hơi giữa trưa nắng.": (
        "Thank you to the university for giving students the opportunity to experience a sauna classroom at sunny noon."
    ),
}


class TranslationResult(TypedDict):
    text: str
    source: str
    error: str


class AzureTranslatorConfig(TypedDict):
    key1: str
    key2: str
    region: str
    endpoint: str


def _parse_dotenv_file(env_path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not env_path.is_file():
        return values
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                values[key] = val
    except OSError:
        return values
    return values


def _read_streamlit_secret(name: str) -> str:
    try:
        import streamlit as st

        if hasattr(st, "secrets") and name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        return ""
    return ""


def load_azure_translator_config(env_file: Optional[Path] = None) -> AzureTranslatorConfig:
    target_env = env_file or (Path(__file__).resolve().parent.parent / ".env")
    dotenv_vals = _parse_dotenv_file(target_env)

    def _get(name: str, default: str = "") -> str:
        env_val = os.environ.get(name, "").strip()
        if env_val:
            return env_val
        file_val = dotenv_vals.get(name, "").strip()
        if file_val:
            return file_val
        secret_val = _read_streamlit_secret(name)
        if secret_val:
            return secret_val
        return default

    return {
        "key1": _get("AZURE_TRANSLATOR_KEY"),
        "key2": _get("AZURE_TRANSLATOR_KEY_SECONDARY"),
        "region": _get("AZURE_TRANSLATOR_REGION", DEFAULT_AZURE_REGION) or DEFAULT_AZURE_REGION,
        "endpoint": (_get("AZURE_TRANSLATOR_ENDPOINT", DEFAULT_AZURE_ENDPOINT) or DEFAULT_AZURE_ENDPOINT).rstrip("/"),
    }


def has_azure_translator_credentials(env_file: Optional[Path] = None) -> bool:
    cfg = load_azure_translator_config(env_file=env_file)
    return bool((cfg["key1"] or cfg["key2"]) and cfg["region"])


def build_azure_translate_url(endpoint: str, source: str = "vi", target: str = "en") -> str:
    query: Dict[str, str] = {"api-version": "3.0", "to": target}
    if source and source != "auto":
        query["from"] = source

    base = endpoint.strip().rstrip("/") or DEFAULT_AZURE_ENDPOINT
    if "cognitiveservices.azure.com" in base and not base.endswith("microsofttranslator.com"):
        return f"{base}/translator/text/v3.0/translate?{urllib_parse.urlencode(query)}"
    return f"{base}/translate?{urllib_parse.urlencode(query)}"


def call_azure_translate(
    text: str,
    config: AzureTranslatorConfig,
    source: str = "vi",
    target: str = "en",
    timeout: float = 5.0,
) -> str:
    url = build_azure_translate_url(config["endpoint"], source=source, target=target)
    body = json.dumps([{"text": text}], ensure_ascii=False).encode("utf-8")
    errors: list[str] = []

    for api_key in (config["key1"], config["key2"]):
        if not api_key:
            continue
        headers = {
            "Ocp-Apim-Subscription-Key": api_key,
            "Ocp-Apim-Subscription-Region": config["region"],
            "Content-Type": "application/json; charset=UTF-8",
            "X-ClientTraceId": str(uuid.uuid4()),
        }
        req = urllib_request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib_request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            translated = str(payload[0]["translations"][0]["text"] or "").strip()
            if translated:
                return translated
            errors.append("Empty translation payload")
        except urllib_error.HTTPError as exc:
            errors.append(f"HTTP {exc.code}")
        except Exception as exc:
            errors.append(type(exc).__name__)

    raise RuntimeError("; ".join(errors) if errors else "Missing Azure Translator credentials")


def translate_vi_to_en(
    text: str,
    *,
    env_file: Optional[Path] = None,
    timeout: float = 5.0,
) -> TranslationResult:
    cleaned = str(text or "").strip()
    if not cleaned:
        return {"text": "", "source": "empty", "error": ""}

    cfg = load_azure_translator_config(env_file=env_file)
    if (cfg["key1"] or cfg["key2"]) and cfg["region"]:
        try:
            translated = call_azure_translate(cleaned, cfg, source="vi", target="en", timeout=timeout)
            return {"text": translated, "source": "azure", "error": ""}
        except Exception as exc:
            if cleaned in PRESET_EN_TRANSLATIONS:
                return {"text": PRESET_EN_TRANSLATIONS[cleaned], "source": "preset", "error": ""}
            return {"text": "", "source": "unavailable", "error": str(exc)}

    if cleaned in PRESET_EN_TRANSLATIONS:
        return {"text": PRESET_EN_TRANSLATIONS[cleaned], "source": "preset", "error": ""}

    return {"text": "", "source": "unavailable", "error": "Missing Azure Translator API key"}
