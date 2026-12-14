import os
import subprocess
from gtts import gTTS
from google import genai
from gradio_client import Client, handle_file

HF_TOKEN = os.environ.get("HF_TOKEN")

# 1. توليد نص تحفيزي مصري جديد عبر Gemini
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

history_file = "history.txt"
past_scripts = open(history_file, "r", encoding="utf-8").read() if os.path.exists(history_file) else ""

prompt = f"""
اكتب فقرة تحفيزية تشجيعية قصيرة ومؤثرة باللهجة المصرية العامية (مدة قراءتها 10 ثوانٍ فقط).
تجنب تكرار هذه الأفكار السابقة:
{past_scripts[-1000:]}
اكتب الكلام المراد نطقه فقط بدون أي مقدمات أو رموز تعبيرية.
"""
response = client.models.generate_content(model="gemini-3.1-flash-lite", contents=prompt)
script_text = response.text.strip()

with open(history_file, "a", encoding="utf-8") as f:
    f.write(script_text + "\n---\n")

print("النص التحفيزي:", script_text)

# 2. تحويل النص إلى صوت عربي واضح
tts = gTTS(text=script_text, lang="ar", slow=False)
tts.save("egyptian_base.mp3")

# 3. تحويل النبرة لصوتك الحقيقي عبر Seed-VC
vc_spaces = ["Plachta/Seed-VC", "Bajiyo/Seed-VC_test_2"]
my_voice_audio = None

for space in vc_spaces:
    try:
        print(f"جاري الاتصال بمساحة الصوت: {space}...")
        vc_client = Client(space, token=HF_TOKEN)
        vc_result = vc_client.predict(
            handle_file("egyptian_base.mp3"),
            handle_file("voice.mp3"),
            10, 1.0, 0.5, 0.5, 0.9, 1.0, 1.0, False, False,
            api_name="/predict"
        )
        my_voice_audio = vc_result[1] if isinstance(vc_result, (list, tuple)) else vc_result
        print("تم استنساخ الصوت بنجاح من:", space)
        break
    except Exception as e:
        print(f"تعذر الاتصال بـ {space}: {e}")

if not my_voice_audio:
    raise RuntimeError("تعذر استنساخ الصوت حالياً.")

# 4. تحريك صورتك الشخصية عبر مساحات Wav2Lip الشغالة من قائمتك
lip_spaces = [
    "prasu3485/Wav2Lip",
    "fatma612/Wav2Lip_GPU",
    "Princejay/Wav2Lip_Lip_Sync",
    "f4t1ma/Wav2Lip_Talking_Face",
    "monkcyLong/Wav2Lip"
]
raw_video = None

for l_space in lip_spaces:
    try:
        print(f"جاري الاتصال بمساحة تحريك الصورة: {l_space}...")
        lip_client = Client(l_space, token=HF_TOKEN)
        api_info = lip_client.view_api(return_format="dict")
        endpoints = list(api_info.get("named_endpoints", {}).keys())
        for ep in endpoints:
            try:
                res = lip_client.predict(
                    handle_file("face.jpg"),
                    handle_file(my_voice_audio),
                    api_name=ep
                )
                raw_video = res["video"] if isinstance(res, dict) and "video" in res else (res[0] if isinstance(res, (list, tuple)) else res)
                if raw_video:
                    print("تم تحريك الصورة بنجاح من:", l_space)
                    break
            except Exception:
                continue
        if raw_video:
            break
    except Exception as e:
        print(f"تعذر {l_space}: {e}")

if not raw_video:
    raise RuntimeError("يرجى التأكد من معاملات Wav2Lip.")

# 5. المونتاج النهائي وحفظ الفيديو
final_video = "final_video.mp4"
subprocess.run(["ffmpeg", "-y", "-i", raw_video, "-c", "copy", final_video], check=True)
print("تم إنتاج الفيديو النهائي بنجاح!")
