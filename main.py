import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib import request

from google import genai
from gradio_client import Client, handle_file
from gtts import gTTS

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
HF_TOKEN = os.environ.get("HF_TOKEN", "")

FACE_PATH = "face.jpg"
VOICE_SAMPLE_PATH = "voice.mp3"
HISTORY_PATH = "history.txt"
PLATFORMS_PATH = "platforms.json"

BASE_AUDIO = "base_tts.mp3"
CLONED_AUDIO = "cloned_voice.wav"
LIPSYNC_VIDEO = "lipsync_raw.mp4"
FINAL_VIDEO = "final_video.mp4"


def log(msg: str) -> None:
    print(msg, flush=True)


def load_history() -> list[str]:
    if not Path(HISTORY_PATH).exists():
        return []
    return [
        line.strip()
        for line in Path(HISTORY_PATH).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_history(script_text: str) -> None:
    clean = " ".join(script_text.split())
    with open(HISTORY_PATH, "a", encoding="utf-8") as f:
        f.write(clean + "\n")


def generate_script(history: list[str]) -> str:
    client = genai.Client(api_key=GEMINI_API_KEY)
    recent = "\n".join(f"- {item}" for item in history[-15:]) or "لا يوجد"
    prompt = (
        "اكتب فقرة تحفيزية وتشجيعية قصيرة جداً (من 18 إلى 28 كلمة) باللهجة المصرية "
        "بأسلوب خطابي صادق ومباشر بدون إيموجي أو علامات تنسيق أو مقدمات، "
        "وتجنب تكرار الأفكار السابقة التالية:\n"
        f"{recent}"
    )
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    text = (response.text or "").strip().replace("*", "").replace('"', "")
    if not text:
        raise RuntimeError("لم يتم توليد نص من Gemini.")
    return text


def run_local_omnivoice(script_text: str) -> str:
    log("جاري توليد الصوت محلياً عبر محرك VoiceStudio (omnivoice)...")
    attempts = [
        [
            sys.executable,
            "-m",
            "omnivoice",
            "--text",
            script_text,
            "--ref_audio",
            VOICE_SAMPLE_PATH,
            "--output",
            CLONED_AUDIO,
            "--device",
            "cpu",
        ],
        [
            "omnivoice-infer",
            "--text",
            script_text,
            "--ref-audio",
            VOICE_SAMPLE_PATH,
            "--output",
            CLONED_AUDIO,
            "--device",
            "cpu",
        ],
    ]
    last_err: Exception | None = None
    for cmd in attempts:
        try:
            subprocess.run(cmd, check=True, timeout=600)
            if Path(CLONED_AUDIO).exists() and Path(CLONED_AUDIO).stat().st_size > 0:
                log("تم توليد الصوت عبر محرك VoiceStudio المحلي بنجاح")
                return CLONED_AUDIO
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"تعذر تشغيل omnivoice المحلي: {last_err}")


def extract_media_info(result, keys: tuple[str, ...]) -> tuple[str | None, str | None]:
    items = result if isinstance(result, (list, tuple)) else [result]
    for item in reversed(items):
        if isinstance(item, str) and item:
            if item.startswith(("http://", "https://")):
                return None, item
            return item, None
        if isinstance(item, dict):
            for key in keys:
                val = item.get(key)
                if isinstance(val, str) and val:
                    if val.startswith(("http://", "https://")):
                        return None, val
                    return val, None
                if isinstance(val, dict):
                    path = val.get("path")
                    url = val.get("url")
                    if path or url:
                        return path, url
    raise RuntimeError(f"تعذر استخراج مسار الملف الناتج من الاستجابة: {result}")


def resolve_output_file(space_src: str, result, keys: tuple[str, ...], dest: str) -> str:
    remote_path, remote_url = extract_media_info(result, keys)
    if remote_path and Path(remote_path).exists():
        shutil.copy(remote_path, dest)
        return dest

    base = space_src.rstrip("/")
    candidates: list[str] = []
    if remote_url:
        candidates.append(remote_url)
        if "/file=" in remote_url and "/gradio_api/file=" not in remote_url:
            candidates.append(remote_url.replace("/file=", "/gradio_api/file=", 1))
    if remote_path:
        clean_path = remote_path.lstrip("/")
        candidates.append(f"{base}/gradio_api/file={remote_path}")
        candidates.append(f"{base}/gradio_api/file={clean_path}")
        candidates.append(f"{base}/file={remote_path}")
        candidates.append(f"{base}/file={clean_path}")

    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
    last_err: Exception | None = None
    for url in dict.fromkeys(candidates):
        try:
            req = request.Request(url, headers=headers)
            with request.urlopen(req, timeout=120) as resp:
                data = resp.read()
                if data:
                    Path(dest).write_bytes(data)
                    return dest
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"تعذر تنزيل الملف الناتج: {last_err}")


def clone_voice(script_text: str) -> str:
    try:
        return run_local_omnivoice(script_text)
    except Exception as exc:
        log(f"التحويل إلى المساحة السحابية k2-fsa/OmniVoice بسبب: {exc}")

    try:
        omni_client = Client("k2-fsa/OmniVoice", token=HF_TOKEN or None)
        api_info = omni_client.view_api(return_format="dict")
        named = api_info.get("named_endpoints", {})
        endpoint = next(iter(named.keys()))
        params = named[endpoint].get("parameters", [])

        args = []
        for param in params:
            ptype = str(param.get("python_type", {}).get("type", "")).lower()
            pname = str(param.get("parameter_name", "")).lower()
            if "filepath" in ptype or "filedata" in ptype:
                args.append(handle_file(VOICE_SAMPLE_PATH))
            elif "text" in pname or "prompt" in pname:
                args.append(script_text)
            elif "lang" in pname:
                args.append("ar")
            elif param.get("parameter_has_default", False):
                args.append(param.get("parameter_default"))
            else:
                args.append(None)

        result = omni_client.predict(*args, api_name=endpoint)
        return resolve_output_file(
            omni_client.src, result, ("path", "value", "url"), CLONED_AUDIO
        )
    except Exception as exc:
        log(f"التحويل إلى Plachta/Seed-VC بسبب: {exc}")

    tts = gTTS(text=script_text, lang="ar")
    tts.save(BASE_AUDIO)
    vc_client = Client("Plachta/Seed-VC", token=HF_TOKEN or None)
    result = vc_client.predict(
        handle_file(BASE_AUDIO),
        handle_file(VOICE_SAMPLE_PATH),
        25,
        1.0,
        0.7,
        False,
        True,
        0,
        api_name="/predict_1",
    )
    local_path, _ = extract_media_info(result, ("path", "value", "url"))
    if not local_path:
        raise RuntimeError(f"لم يُرجع Seed-VC مساراً محلياً: {result}")
    shutil.copy(local_path, CLONED_AUDIO)
    return CLONED_AUDIO


def call_sadtalker_space(space_id: str, audio_path: str) -> str:
    client = Client(space_id, token=HF_TOKEN or None)
    api_info = client.view_api(return_format="dict")
    named = api_info.get("named_endpoints", {})
    endpoint = "/test" if "/test" in named else next(iter(named.keys()))
    params = named[endpoint].get("parameters", [])

    args = []
    file_count = 0
    for param in params:
        ptype = str(param.get("python_type", {}).get("type", "")).lower()
        pname = str(param.get("parameter_name", "")).lower()
        if "filepath" in ptype or "filedata" in ptype:
            if file_count == 0 or "image" in pname or "source" in pname or "pic" in pname:
                args.append(handle_file(FACE_PATH))
            elif file_count == 1 or "audio" in pname:
                args.append(handle_file(audio_path))
            else:
                args.append(None)
            file_count += 1
        elif param.get("parameter_has_default", False):
            args.append(param.get("parameter_default"))
        else:
            args.append(None)

    result = client.predict(*args, api_name=endpoint)
    return resolve_output_file(
        client.src, result, ("video", "path", "value", "url"), LIPSYNC_VIDEO
    )


def build_animated_portrait_fallback(audio_path: str) -> str:
    log("جاري تجهيز الفيديو المتحرك لصورتك عبر FFmpeg...")
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        FACE_PATH,
        "-i",
        audio_path,
        "-vf",
        "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
        "zoompan=z='min(zoom+0.0008,1.15)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=25",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        LIPSYNC_VIDEO,
    ]
    subprocess.run(cmd, check=True)
    return LIPSYNC_VIDEO


def generate_lipsync(audio_path: str) -> str:
    for space_id in (
        "vinthony/SadTalker",
        "John6666/SadTalker",
        "kevinwang676/SadTalker",
    ):
        try:
            log(f"جاري تجربة مساحة تحريك الوجه: {space_id}")
            return call_sadtalker_space(space_id, audio_path)
        except Exception as exc:
            log(f"تخطي {space_id} بسبب: {exc}")
    return build_animated_portrait_fallback(audio_path)


def finalize_vertical_video(raw_video: str, audio_path: str) -> str:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        raw_video,
        "-i",
        audio_path,
        "-vf",
        "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
