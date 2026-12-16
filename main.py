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
    if not Path(HISTORY_PATH).exists():
        return []
    return [x.strip() for x in Path(HISTORY_PATH).read_text(encoding="utf-8").splitlines() if x.strip()]

def save_history(script_text: str) -> None:
    with open(HISTORY_PATH, "a", encoding="utf-8") as f:
        f.write(" ".join(script_text.split()) + "\n")

def generate_script(history: list[str]) -> str:
    client = genai.Client(api_key=GEMINI_API_KEY)
    recent = "\n".join(f"- {item}" for item in history[-15:]) or "لا يوجد"
    prompt = f"اكتب فقرة تحفيزية وتشجيعية قصيرة جداً (من 18 إلى 28 كلمة) باللهجة المصرية بأسلوب خطابي صادق ومباشر بدون إيموجي أو علامات تنسيق أو مقدمات، وتجنب تكرار الأفكار السابقة التالية:\n{recent}"
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    text = (resp.text or "").strip().replace("*", "").replace('"', "")
    if not text:
        raise RuntimeError("لم يتم توليد نص من Gemini.")
    return text

def extract_media_info(result, keys: tuple[str, ...]) -> tuple[str | None, str | None]:
    items = result if isinstance(result, (list, tuple)) else [result]
    for item in reversed(items):
        if isinstance(item, str) and item:
            return (None, item) if item.startswith(("http://", "https://")) else (item, None)
        if isinstance(item, dict):
            for key in keys:
                val = item.get(key)
                if isinstance(val, str) and val:
                    return (None, val) if val.startswith(("http://", "https://")) else (val, None)
                if isinstance(val, dict) and (val.get("path") or val.get("url")):
                    return val.get("path"), val.get("url")
    raise RuntimeError(f"تعذر استخراج مسار الملف الناتج: {result}")

def resolve_output_file(space_src: str, result, keys: tuple[str, ...], dest: str) -> str:
    remote_path, remote_url = extract_media_info(result, keys)
    if remote_path and Path(remote_path).exists():
        shutil.copy(remote_path, dest)
        return dest
    base, candidates = space_src.rstrip("/"), []
    if remote_url:
        candidates.append(remote_url)
        if "/file=" in remote_url and "/gradio_api/file=" not in remote_url:
            candidates.append(remote_url.replace("/file=", "/gradio_api/file=", 1))
    if remote_path:
        clean = remote_path.lstrip("/")
        candidates += [f"{base}/gradio_api/file={remote_path}", f"{base}/gradio_api/file={clean}", f"{base}/file={remote_path}", f"{base}/file={clean}"]
    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
    last_err = None
    for url in dict.fromkeys(candidates):
        try:
            with request.urlopen(request.Request(url, headers=headers), timeout=120) as resp:
                data = resp.read()
                if data:
                    Path(dest).write_bytes(data)
                    return dest
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"تعذر تنزيل الملف الناتج: {last_err}")

def clone_voice(script_text: str) -> str:
    log("جاري توليد الصوت عبر محرك VoiceStudio (omnivoice)...")
    for cmd in ([sys.executable, "-m", "omnivoice", "--text", script_text, "--ref_audio", VOICE_SAMPLE_PATH, "--output", CLONED_AUDIO, "--device", "cpu"], ["omnivoice-infer", "--text", script_text, "--ref-audio", VOICE_SAMPLE_PATH, "--output", CLONED_AUDIO, "--device", "cpu"]):
        try:
            subprocess.run(cmd, check=True, timeout=600)
            if Path(CLONED_AUDIO).exists() and Path(CLONED_AUDIO).stat().st_size > 0:
                log("تم توليد الصوت عبر محرك VoiceStudio المحلي بنجاح")
                return CLONED_AUDIO
        except Exception as exc:
            log(f"تخطي أمر محلي بسبب: {exc}")
    try:
        omni = Client("k2-fsa/OmniVoice", token=HF_TOKEN or None)
        named = omni.view_api(return_format="dict").get("named_endpoints", {})
        ep = next(iter(named.keys()))
        args = []
        for p in named[ep].get("parameters", []):
            ptype = str(p.get("python_type", {}).get("type", "")).lower()
            pname = str(p.get("parameter_name", "")).lower()
            if "filepath" in ptype or "filedata" in ptype:
                args.append(handle_file(VOICE_SAMPLE_PATH))
            elif "text" in pname or "prompt" in pname:
                args.append(script_text)
            elif "lang" in pname:
                args.append("ar")
            else:
                args.append(p.get("parameter_default") if p.get("parameter_has_default") else None)
        return resolve_output_file(omni.src, omni.predict(*args, api_name=ep), ("path", "value", "url"), CLONED_AUDIO)
    except Exception as exc:
        log(f"التحويل إلى Plachta/Seed-VC بسبب: {exc}")
    gTTS(text=script_text, lang="ar").save(BASE_AUDIO)
    vc = Client("Plachta/Seed-VC", token=HF_TOKEN or None)
    res = vc.predict(handle_file(BASE_AUDIO), handle_file(VOICE_SAMPLE_PATH), 25, 1.0, 0.7, False, True, 0, api_name="/predict_1")
    local_path, _ = extract_media_info(res, ("path", "value", "url"))
    if not local_path:
        raise RuntimeError(f"لم يُرجع Seed-VC مساراً محلياً: {res}")
    shutil.copy(local_path, CLONED_AUDIO)
    return CLONED_AUDIO

def generate_lipsync(audio_path: str) -> str:
    for space_id in ("vinthony/SadTalker", "John6666/SadTalker", "kevinwang676/SadTalker"):
        try:
            log(f"جاري تجربة مساحة تحريك الوجه: {space_id}")
            client = Client(space_id, token=HF_TOKEN or None)
            named = client.view_api(return_format="dict").get("named_endpoints", {})
            ep = "/test" if "/test" in named else next(iter(named.keys()))
            args, fcount = [], 0
            for p in named[ep].get("parameters", []):
                ptype = str(p.get("python_type", {}).get("type", "")).lower()
                pname = str(p.get("parameter_name", "")).lower()
                if "filepath" in ptype or "filedata" in ptype:
                    args.append(handle_file(FACE_PATH) if (fcount == 0 or "image" in pname or "source" in pname or "pic" in pname) else (handle_file(audio_path) if (fcount == 1 or "audio" in pname) else None))
                    fcount += 1
                else:
                    args.append(p.get("parameter_default") if p.get("parameter_has_default") else None)
            return resolve_output_file(client.src, client.predict(*args, api_name=ep), ("video", "path", "value", "url"), LIPSYNC_VIDEO)
        except Exception as exc:
            log(f"تخطي {space_id} بسبب: {exc}")
    vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,zoompan=z='min(zoom+0.0008,1.15)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=25"
    subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", FACE_PATH, "-i", audio_path, "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", LIPSYNC_VIDEO], check=True)
    return LIPSYNC_VIDEO

def finalize_vertical_video(raw_video: str, audio_path: str) -> str:
    vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
    subprocess.run(["ffmpeg", "-y", "-i", raw_video, "-i", audio_path, "-vf", vf, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", FINAL_VIDEO], check=True)
    return FINAL_VIDEO

def upload_multipart(url: str, headers: dict, fields: dict, file_field: str, file_path: str) -> None:
    boundary = "----AutoMotivationalBoundary7MA4YWxkTrZu0gW"
    body = bytearray()
    for k, v in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
    fname = os.path.basename(file_path)
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{fname}"\r\nContent-Type: video/mp4\r\n\r\n'.encode("utf-8"))
    body.extend(Path(file_path).read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8"))
    req = request.Request(url, data=bytes(body), headers={"Content-Type": f"multipart/form-data; boundary={boundary}", **headers}, method="POST")
    with request.urlopen(req, timeout=120) as resp:
        log(f"HTTP {resp.status} -> {url}")

def publish_to_platforms(video_path: str, caption: str) -> None:
    if not Path(PLATFORMS_PATH).exists():
        log("لا يوجد ملف platforms.json بعد، تم حفظ الفيديو فقط.")
        return
    for p in json.loads(Path(PLATFORMS_PATH).read_text(encoding="utf-8")):
        if not p.get("active", False) or not p.get("url", "").strip():
            continue
        token = os.environ.get(p.get("token_env", ""), "") if p.get("token_env") else ""
        headers = {p.get("auth_header", "Authorization"): f"{p.get('auth_prefix', 'Bearer ')}{token}"} if token else {}
        fields = {p.get("caption_field", "caption"): caption, **p.get("extra_fields", {})}
        try:
            upload_multipart(p["url"].strip(), headers, fields, p.get("file_field", "video"), video_path)
            log(f"تم النشر بنجاح على: {p.get('name', 'platform')}")
        except Exception as exc:
            log(f"تعذر النشر على {p.get('name', 'platform')}: {exc}")

def main() -> None:
    log("بدء تشغيل نظام الفيديو التحفيزي التلقائي...")
    script_text = generate_script(load_history())
    log(f"النص التحفيزي: {script_text}")
    audio_path = clone_voice(script_text)
    raw_video = generate_lipsync(audio_path)
