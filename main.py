import os
import subprocess
from gtts import gTTS
from google import genai
from gradio_client import Client, handle_file

# 1. توليد نص تحفيزي مصري جديد عبر Gemini
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

history_file = "history.txt"
past_scripts = open(history_file, "r", encoding="utf-8").read() if os.path.exists(history_file) else ""

prompt = f"""
اكتب فقرة تحفيزية تشجيعية قصيرة ومؤثرة باللهجة المصرية العامية (مدة قراءتها 12 ثانية فقط).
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
        vc_client = Client(space)
        vc_result = vc_client.predict(
            handle_file("egyptian_base.mp3"),
            handle_file("voice.mp3"),
            10,
            1.0,
            0.5,
            0.5,
            0.9,
            1.0,
            1.0,
            False,
            False,
            api_name="/predict"
        )
        my_voice_audio = vc_result[1] if isinstance(vc_result, (list, tuple)) else vc_result
        print("تم استنساخ الصوت بنجاح من:", space)
        break
    except Exception as e:
        print(f"تعذر الاتصال بـ {space}: {e}")

if not my_voice_audio:
    raise RuntimeError("جميع مساحات الصوت مزدحمة حالياً.")

# 4. تحريك صورتك الشخصية عبر مساحات تحريك الصور النشطة (Hallo / Echomimic / SadTalker)
talk_spaces = [
    ("fudan-generative-ai/hallo2", "/predict"),
    ("BadToBest/EchoMimic", "/predict"),
    ("Jarvis73/SadTalker", "/test")
]
raw_video = None

for t_space, endpoint in talk_spaces:
    try:
        print(f"جاري الاتصال بمساحة تحريك الصورة: {t_space}...")
        talk_client = Client(t_space)
        if "SadTalker" in t_space:
            res = talk_client.predict(
                handle_file("face.jpg"),
                handle_file(my_voice_audio),
                "crop", True, False, 1, 256, 0,
                api_name=endpoint
            )
        else:
            res = talk_client.predict(
                handle_file("face.jpg"),
                handle_file(my_voice_audio),
                api_name=endpoint
            )
        raw_video = res["video"] if isinstance(res, dict) and "video" in res else (res[0] if isinstance(res, (list, tuple)) else res)
        print("تم تحريك الصورة بنجاح من:", t_space)
        break
    except Exception as e:
        print(f"تعذر الاتصال بـ {t_space}: {e}")

if not raw_video:
    raise RuntimeError("يرجى تزويدي باسم مساحة SadTalker أو EchoMimic من متصفحك.")

# 5. المونتاج النهائي وحفظ الفيديو
final_video = "final_video.mp4"
subprocess.run(["ffmpeg", "-y", "-i", raw_video, "-c", "copy", final_video], check=True)
print("تم إنتاج الفيديو النهائي بنجاح!")
