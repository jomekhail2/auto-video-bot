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
vc_client = Client("Plachta/Seed-VC")
vc_result = vc_client.predict(
    handle_file("egyptian_base.mp3"),
    handle_file("voice.mp3"),
    10, 1.0, 0.5, 0.5, 0.9, 1.0, 1.0, False, False,
    api_name="/predict"
)
my_voice_audio = vc_result[1] if isinstance(vc_result, (list, tuple)) else vc_result
print("تم استنساخ الصوت بنجاح!")

# 4. تحريك صورتك الشخصية ضمن الحد المجاني السريع (12 خطوة فقط)
raw_video = None
try:
    print("جاري الاتصال بمساحة تحريك الصورة السريعة...")
    echo_client = Client("fffiloni/EchoMimic")
    # تمرير المعاملات المخففة لتعمل في أقل من 40 ثانية
    res = echo_client.predict(
        handle_file("face.jpg"),
        handle_file(my_voice_audio),
        256,   # width
        256,   # height
        300,   # length (12 ثانية كحد أقصى)
        420,   # seed
        0.1,   # facemask_dilation_ratio
        0.5,   # facecrop_dilation_ratio
        12,    # context_frames
        3,     # context_overlap
        2.5,   # cfg
        12,    # steps (12 خطوة سريعة جداً)
        16000, # sample_rate
        24,    # fps
        "cuda",
        api_name="/generate_video"
    )
    raw_video = res["video"] if isinstance(res, dict) and "video" in res else (res[0] if isinstance(res, (list, tuple)) else res)
    print("تم تحريك الصورة بنجاح!")
except Exception as e:
    print(f"تعذر EchoMimic ({e})، جاري استخدام بديل تحريك الصورة السريع...")
    alt_client = Client("analizardo/EchomimicV2")
    api_info = alt_client.view_api(return_format="dict")
    ep = list(api_info.get("named_endpoints", {}).keys())[0]
    res = alt_client.predict(handle_file("face.jpg"), handle_file(my_voice_audio), api_name=ep)
    raw_video = res["video"] if isinstance(res, dict) and "video" in res else (res[0] if isinstance(res, (list, tuple)) else res)

# 5. المونتاج النهائي وحفظ الفيديو
final_video = "final_video.mp4"
subprocess.run(["ffmpeg", "-y", "-i", raw_video, "-c", "copy", final_video], check=True)
print("تم إنتاج الفيديو النهائي بنجاح!")
