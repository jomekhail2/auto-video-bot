import json, os, shutil, subprocess, sys
from pathlib import Path
from urllib import request
from google import genai
from gradio_client import Client, handle_file
from gtts import gTTS

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
HF_TOKEN = os.environ.get("HF_TOKEN", "")
VOICE_REF_TEXT = os.environ.get("VOICE_REF_TEXT", "").strip()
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
    prompt = f"اكتب جملة تحفيزية قصيرة وواضحة النطق (12 إلى 18 كلمة) باللهجة المصرية البسيطة بدون تشكيل خاطئ أو إيموجي أو علامات ترقيم معقدة وتجنب تكرار:\n{recent}"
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
            import httpx
            with httpx.Client(headers=headers, follow_redirects=True, timeout=120) as hx:
                r = hx.get(u)
                r.raise_for_status()
                data = r.content
            if data:
                Path(dest).write_bytes(data)
                return dest
        except Exception:
            pass
    raise RuntimeError("تعذر تنزيل الملف الناتج.")

def clone_voice(text: str) -> str:
    log("جاري توليد الصوت العربي عبر OmniVoice...")
    extra = ["--ref_text", VOICE_REF_TEXT] if VOICE_REF_TEXT else []
    extra_dash = ["--ref-text", VOICE_REF_TEXT] if VOICE_REF_TEXT else []
    cmds = [
        ["omnivoice-infer", "--text", text, "--ref_audio", VOICE_SAMPLE_PATH, *extra, "--output", CLONED_AUDIO, "--num_step", "16", "--device", "cpu"],
        ["omnivoice-infer", "--text", text, "--ref-audio", VOICE_SAMPLE_PATH, *extra_dash, "--output", CLONED_AUDIO, "--num_step", "16", "--device", "cpu"],
        ["omnivoice-infer", "--text", text, "--ref_audio", VOICE_SAMPLE_PATH, *extra, "--output", CLONED_AUDIO, "--num_step", "16", "--device", "cpu"],
    ]
    for cmd in cmds:
        try:
            subprocess.run(cmd, check=True, timeout=900)
            if Path(CLONED_AUDIO).exists() and Path(CLONED_AUDIO).stat().st_size > 1000:
                log("تم توليد الصوت بنجاح عبر OmniVoice.")
                return CLONED_AUDIO
        except Exception as exc:
            log(f"تخطي صيغة OmniVoice: {exc}")
    gTTS(text=text, lang="ar", slow=False).save(BASE_AUDIO)
    vc = Client("Plachta/Seed-VC", token=HF_TOKEN or None, httpx_kwargs={"timeout": 180.0})
    res = vc.predict(handle_file(BASE_AUDIO), handle_file(VOICE_SAMPLE_PATH), 30, 1.0, 0.7, False, True, 0, api_name="/predict_1")
    lp, _ = extract_media(res, ("path", "value", "url"))
    shutil.copy(lp, CLONED_AUDIO)
    log("تم توليد الصوت عبر Seed-VC.")
    return CLONED_AUDIO

def run_space_lipsync(space_id: str, audio: str) -> str:
    log(f"جاري تحريك الوجه والشفاه عبر: {space_id}")
    cl = Client(space_id, token=HF_TOKEN or None, download_files=False, httpx_kwargs={"timeout": 240.0})
    if space_id == "manavisrani07/gradio-lipsync-wav2lip":
        import httpx
        res = cl.predict(handle_file(FACE_PATH), handle_file(audio), "wav2lip_gan", 0, 10, 0, 0, 1, api_name="/generate")
        lp, rurl = extract_media(res, ("video", "path", "value", "url"))
        raw = str(lp or rurl or "")
        candidates = []
        if raw.startswith("http"):
            candidates.append(raw.replace("/file=", "/gradio_api/file="))
            candidates.append(raw)
        elif raw:
            base = cl.src.rstrip("/")
            candidates.append(f"{base}/gradio_api/file={raw}")
            candidates.append(f"{base}/file={raw}")
        headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
        with httpx.Client(headers=headers, follow_redirects=True, timeout=120) as hx:
            for u in candidates:
                r = hx.get(u)
                if r.status_code == 200 and len(r.content) > 10000:
                    Path(LIPSYNC_VIDEO).write_bytes(r.content)
                    return LIPSYNC_VIDEO
        lp, rurl = extract_media(res, ("video", "path", "value", "url"))
        if lp and Path(lp).exists() and Path(lp).stat().st_size > 10000:
            shutil.copy(lp, LIPSYNC_VIDEO)
            return LIPSYNC_VIDEO
        return save_output(cl.src, res, ("video", "path", "value", "url"), LIPSYNC_VIDEO)
    named = cl.view_api(return_format="dict").get("named_endpoints", {})
    ep = next((k for k in ("/process", "/generate", "/predict", "/test") if k in named), next(iter(named)))
    overrides = {"length": 180, "steps": 15, "width": 512, "height": 512, "fps": 24, "checkpoint": "wav2lip_gan", "device": "cuda"}
    args, fc = [], 0
    for p in named[ep].get("parameters", []):
        pt = str(p.get("python_type", {}).get("type", "")).lower()
        pn = str(p.get("parameter_name", "")).lower()
        if "filepath" in pt or "filedata" in pt:
            if fc == 0 or any(w in pn for w in ("image", "img", "face", "video", "source", "ref")):
                args.append(handle_file(FACE_PATH))
            elif fc == 1 or "audio" in pn or "voice" in pn:
                args.append(handle_file(audio))
            else:
                args.append(None)
            fc += 1
        elif pn in overrides:
            args.append(overrides[pn])
        elif p.get("parameter_has_default"):
            args.append(p.get("parameter_default"))
        else:
            args.append(None)
    return save_output(cl.src, cl.predict(*args, api_name=ep), ("video", "path", "value", "url"), LIPSYNC_VIDEO)

def generate_video(audio: str) -> str:
    for sid in ("manavisrani07/gradio-lipsync-wav2lip", "fffiloni/EchoMimic"):
        try:
            out = run_space_lipsync(sid, audio)
            if Path(out).exists() and Path(out).stat().st_size > 10000:
                log(f"نجح تحريك الوجه والشفاه عبر {sid}")
                return out
        except Exception as exc:
            log(f"تخطي {sid}: {exc}")
    print("HF spaces unavailable; running local Wav2Lip GAN on CPU...")
    try:
        w2l_dir = Path("/tmp/Wav2Lip")
        if not w2l_dir.exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github""."com/Rudrabha/Wav2Lip.git", str(w2l_dir)], check=True)
        ckpt = w2l_dir / "checkpoints" / "wav2lip_gan.pth"
        if not ckpt.exists():
            subprocess.run([
                "curl", "-L", "-f", "-o", str(ckpt),
                "https://huggingface""."co/rippertnt/wav2lip/resolve/main/checkpoints/wav2lip_gan.pth"
            ], check=True)
        s3fd = w2l_dir / "face_detection" / "detection" / "sfd" / "s3fd.pth"
        if not s3fd.exists():
            subprocess.run([
                "curl", "-L", "-f", "-o", str(s3fd),
                "https://www.adrianbulat""."com/downloads/python-fan/s3fd-619a316812.pth"
            ], check=True)
        subprocess.run([
            "pip", "install", "-q", "librosa==0.10.2.post1", "opencv-python-headless", "scipy", "tqdm", "numba"
        ], check=True)
        subprocess.run([
            "python3", str(w2l_dir / "inference.py"),
            "--checkpoint_path", str(ckpt),
            "--face", str(Path(FACE_PATH).resolve()),
            "--audio", str(Path(audio).resolve()),
            "--outfile", str(Path(LIPSYNC_VIDEO).resolve()),
            "--pads", "0", "10", "0", "0",
            "--resize_factor", "1",
            "--wav2lip_batch_size", "16",
            "--face_det_batch_size", "4"
        ], cwd=str(w2l_dir), check=True, timeout=900)
        if Path(LIPSYNC_VIDEO).exists() and Path(LIPSYNC_VIDEO).stat().st_size > 10000:
            return LIPSYNC_VIDEO
    except Exception as e:
        print(f"Local Wav2Lip error: {e}")
    print("HF spaces unavailable; building local FFmpeg video fallback...")
    subprocess.run([
        "ffmpeg", "-y",
        "-loop", "1", "-i", FACE_PATH,
        "-i", audio,
        "-filter_complex",
        "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
        "zoompan=z='min(zoom+0.0005,1.08)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=25[bg];"
        "[1:a]showwaves=s=900x160:mode=cline:colors=white@0.85[wave];"
        "[bg][wave]overlay=(W-w)/2:H-260:format=auto,format=yuv420p[v]",
        "-map", "[v]", "-map", "1:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", LIPSYNC_VIDEO
    ], check=True)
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
    subprocess.run(["ffmpeg", "-y", "-i", raw, "-i", audio, "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", FINAL_VIDEO], check=True)
    publish_all(FINAL_VIDEO, script)
    save_history(script)
    log(f"تم إنشاء الفيديو النهائي: {FINAL_VIDEO}")

if __name__ == "__main__":
    main()
