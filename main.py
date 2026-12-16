import json, os, shutil, subprocess, sys
from pathlib import Path
from urllib import request
from google import genai
from gradio_client import Client, handle_file
from gtts import gTTS

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
HF_TOKEN = os.environ.get("HF_TOKEN", "")
FACE_PATH, VOICE_SAMPLE_PATH = "face.jpg", "voice.mp3"
HISTORY_PATH, PLATFORMS_PATH = "history.txt", "platforms.json"
BASE_AUDIO, CLONED_AUDIO = "base_tts.mp3", "cloned_voice.wav"
LIPSYNC_VIDEO, FINAL_VIDEO = "lipsync_raw.mp4", "final_video.mp4"

def log(msg: str) -> None:
    print(msg, flush=True)

def load_history() -> list[str]:
    return [x.strip() for x in Path(HISTORY_PATH).read_text(encoding="utf-8").splitlines() if x.strip()] if Path(HISTORY_PATH).exists() else []

def save_history(text: str) -> None:
    with open(HISTORY_PATH, "a", encoding="utf-8") as f:
        f.write(" ".join(text.split()) + "\n")

def generate_script(history: list[str]) -> str:
    client = genai.Client(api_key=GEMINI_API_KEY)
    recent = "\n".join(f"- {x}" for x in history[-15:]) or "لا يوجد"
    prompt = f"اكتب فقرة تحفيزية قصيرة (18 إلى 28 كلمة) باللهجة المصرية بدون إيموجي أو تنسيق وتجنب تكرار:\n{recent}"
    text = (client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt).text or "").strip().replace("*", "").replace('"', "")
    if not text:
        raise RuntimeError("لم يتم توليد نص من Gemini.")
    return text

def extract_media(result, keys: tuple[str, ...]) -> tuple[str | None, str | None]:
    for item in reversed(result if isinstance(result, (list, tuple)) else [result]):
        if isinstance(item, str) and item:
            return (None, item) if item.startswith(("http://", "https://")) else (item, None)
        if isinstance(item, dict):
            for k in keys:
                v = item.get(k)
                if isinstance(v, str) and v:
                    return (None, v) if v.startswith(("http://", "https://")) else (v, None)
                if isinstance(v, dict) and (v.get("path") or v.get("url")):
                    return v.get("path"), v.get("url")
    raise RuntimeError(f"تعذر استخراج الملف: {result}")

def save_output(src: str, result, keys: tuple[str, ...], dest: str) -> str:
    rpath, rurl = extract_media(result, keys)
    if rpath and Path(rpath).exists():
        shutil.copy(rpath, dest)
        return dest
    base, urls = src.rstrip("/"), []
    if rurl:
        urls += [rurl, rurl.replace("/file=", "/gradio_api/file=", 1)] if "/file=" in rurl else [rurl]
    if rpath:
        c = rpath.lstrip("/")
        urls += [f"{base}/gradio_api/file={rpath}", f"{base}/gradio_api/file={c}", f"{base}/file={rpath}", f"{base}/file={c}"]
    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
    for u in dict.fromkeys(urls):
        try:
            data = request.urlopen(request.Request(u, headers=headers), timeout=120).read()
            if data:
                Path(dest).write_bytes(data)
                return dest
        except Exception:
            pass
    raise RuntimeError("تعذر تنزيل الملف الناتج.")

def clone_voice(text: str) -> str:
    log("جاري توليد الصوت عبر VoiceStudio (omnivoice)...")
    for cmd in ([sys.executable, "-m", "omnivoice", "--text", text, "--ref_audio", VOICE_SAMPLE_PATH, "--output", CLONED_AUDIO, "--device", "cpu"], ["omnivoice-infer", "--text", text, "--ref-audio", VOICE_SAMPLE_PATH, "--output", CLONED_AUDIO, "--device", "cpu"]):
        try:
            subprocess.run(cmd, check=True, timeout=300)
            if Path(CLONED_AUDIO).exists() and Path(CLONED_AUDIO).stat().st_size > 0:
                return CLONED_AUDIO
        except Exception as exc:
            log(f"تخطي أمر محلي: {exc}")
    gTTS(text=text, lang="ar").save(BASE_AUDIO)
    vc = Client("Plachta/Seed-VC", token=HF_TOKEN or None)
    lp, _ = extract_media(vc.predict(handle_file(BASE_AUDIO), handle_file(VOICE_SAMPLE_PATH), 25, 1.0, 0.7, False, True, 0, api_name="/predict_1"), ("path", "value", "url"))
    shutil.copy(lp, CLONED_AUDIO)
    log("تم استنساخ الصوت بنجاح.")
    return CLONED_AUDIO

def generate_video(audio: str) -> str:
    log("جاري إنشاء الفيديو المتحرك لصورتك عبر FFmpeg...")
    vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,zoompan=z='min(zoom+0.0008,1.15)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=25"
    subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", FACE_PATH, "-i", audio, "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", LIPSYNC_VIDEO], check=True)
    return LIPSYNC_VIDEO

def publish_all(video_path: str, caption: str) -> None:
    if not Path(PLATFORMS_PATH).exists():
        log("تم حفظ الفيديو محلياً (لا يوجد platforms.json بعد).")
        return
    for p in json.loads(Path(PLATFORMS_PATH).read_text(encoding="utf-8")):
        if not p.get("active") or not p.get("url", "").strip():
            continue
        tok = os.environ.get(p.get("token_env", ""), "") if p.get("token_env") else ""
        hdr = {p.get("auth_header", "Authorization"): f"{p.get('auth_prefix', 'Bearer ')}{tok}"} if tok else {}
        bnd, body = "----AutoMotivationalBoundary7MA4YWxkTrZu0gW", bytearray()
        for k, v in {p.get("caption_field", "caption"): caption, **p.get("extra_fields", {})}.items():
            body.extend(f'--{bnd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
        body.extend(f'--{bnd}\r\nContent-Disposition: form-data; name="{p.get("file_field", "video")}"; filename="{os.path.basename(video_path)}"\r\nContent-Type: video/mp4\r\n\r\n'.encode("utf-8"))
        body.extend(Path(video_path).read_bytes() + f"\r\n--{bnd}--\r\n".encode("utf-8"))
        try:
            with request.urlopen(request.Request(p["url"].strip(), data=bytes(body), headers={"Content-Type": f"multipart/form-data; boundary={bnd}", **hdr}, method="POST"), timeout=120) as r:
                log(f"تم النشر على {p.get('name', 'platform')} ({r.status})")
        except Exception as exc:
            log(f"تعذر النشر على {p.get('name', 'platform')}: {exc}")

def main() -> None:
    log("بدء تشغيل نظام الفيديو التحفيزي...")
    script = generate_script(load_history())
    log(f"النص: {script}")
    audio = clone_voice(script)
    raw = generate_video(audio)
    shutil.copy(raw, FINAL_VIDEO)
    publish_all(FINAL_VIDEO, script)
    save_history(script)
    log(f"تم إنشاء الفيديو النهائي: {FINAL_VIDEO}")

if __name__ == "__main__":
    main()
