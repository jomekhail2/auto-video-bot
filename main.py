import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib import request

from google import genai
from gradio_client import Client, handle_file
from gtts import gTTS

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
HF_TOKEN = os.environ["HF_TOKEN"]

FACE_PATH = "face.jpg"
VOICE_SAMPLE_PATH = "voice.mp3"
HISTORY_PATH = "history.txt"
PLATFORMS_PATH = "platforms.json"

BASE_AUDIO = "base_tts.mp3"
CLONED_AUDIO = "cloned_voice.wav"
LIPSYNC_VIDEO = "lipsync_raw.mp4"
FINAL_VIDEO = "final_video.mp4"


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


def download_hf_file(space_src: str, remote_path: str | None, remote_url: str | None, dest: str) -> str:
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

    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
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
    raise RuntimeError(f"تعذر تنزيل الفيديو من جميع الروابط {candidates}: {last_err}")


def clone_voice(script_text: str) -> str:
    tts = gTTS(text=script_text, lang="ar")
    tts.save(BASE_AUDIO)

    print("جاري الاتصال بمساحة Plachta/Seed-VC...")
    vc_client = Client("Plachta/Seed-VC", token=HF_TOKEN)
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
    print("تم استنساخ الصوت بنجاح من Plachta/Seed-VC")
    return CLONED_AUDIO


def generate_lipsync(audio_path: str) -> str:
    print("جاري تحريك ملامح الشخصية...")
    lip_client = Client(
        "manavisrani07/gradio-lipsync-wav2lip",
        token=HF_TOKEN,
        download_files=False,
    )
    result = lip_client.predict(
        handle_file(FACE_PATH),
        handle_file(audio_path),
        "wav2lip_gan",
        0,
        10,
        0,
        0,
        1,
        api_name="/generate",
    )
    remote_path, remote_url = extract_media_info(result, ("video", "path", "value", "url"))
    return download_hf_file(lip_client.src, remote_path, remote_url, LIPSYNC_VIDEO)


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
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        FINAL_VIDEO,
    ]
    subprocess.run(cmd, check=True)
    return FINAL_VIDEO


def upload_multipart(
    url: str,
    headers: dict[str, str],
    fields: dict[str, str],
    file_field: str,
    file_path: str,
) -> None:
    boundary = "----AutoMotivationalBoundary7MA4YWxkTrZu0gW"
    body = bytearray()

    for key, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8")
        )
        body.extend(f"{value}\r\n".encode("utf-8"))

    filename = os.path.basename(file_path)
    body.extend(f"--{boundary}\r\n".encode("utf-8"))
    body.extend(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode(
            "utf-8"
        )
    )
    body.extend(b"Content-Type: video/mp4\r\n\r\n")
    body.extend(Path(file_path).read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    req_headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        **headers,
    }
    req = request.Request(url, data=bytes(body), headers=req_headers, method="POST")
    with request.urlopen(req, timeout=120) as resp:
        print(f"HTTP {resp.status} -> {url}")


def publish_to_platforms(video_path: str, caption: str) -> None:
    if not Path(PLATFORMS_PATH).exists():
        print("لا يوجد ملف platforms.json بعد، تم حفظ الفيديو فقط.")
        return

    platforms = json.loads(Path(PLATFORMS_PATH).read_text(encoding="utf-8"))
    for platform in platforms:
        if not platform.get("active", False):
            continue
        name = platform.get("name", "platform")
        url = platform.get("url", "").strip()
        if not url:
            continue
        token_env = platform.get("token_env", "")
        token = os.environ.get(token_env, "") if token_env else ""
        headers = {}
        if token:
            header_name = platform.get("auth_header", "Authorization")
            prefix = platform.get("auth_prefix", "Bearer ")
            headers[header_name] = f"{prefix}{token}"

        file_field = platform.get("file_field", "video")
        caption_field = platform.get("caption_field", "caption")
        extra_fields = platform.get("extra_fields", {})
        fields = {caption_field: caption, **extra_fields}

        try:
            upload_multipart(url, headers, fields, file_field, video_path)
            print(f"تم النشر بنجاح على: {name}")
        except Exception as exc:
            print(f"تعذر النشر على {name}: {exc}")


def main() -> None:
    history = load_history()
    script_text = generate_script(history)
    print(f"النص التحفيزي: {script_text}")

    audio_path = clone_voice(script_text)
    raw_video = generate_lipsync(audio_path)
    final_path = finalize_vertical_video(raw_video, audio_path)

    publish_to_platforms(final_path, script_text)
    save_history(script_text)
    print(f"اكتمل إنشاء الفيديو النهائي: {final_path}")


if __name__ == "__main__":
    main()
