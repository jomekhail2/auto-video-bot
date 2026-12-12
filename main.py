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
اكتب فقرة تحفيزية تشجيعية قصيرة ومؤثرة باللهجة المصرية العامية (مدة قراءتها 15 ثانية فقط).
تجنب تكرار هذه الأفكار السابقة:
{past_scripts[-1000:]}
اكتب الكلام المراد نطقه فقط بدون أي مقدمات أو رموز تعبيرية.
"""
response = client.models.generate_content(model="gemini-3.1-flash-lite", contents=prompt)
script_text = response.text.strip()

with open(history_file, "a", encoding="utf-8") as f:
    f.write(script_text + "\n---\n")

print("النص التحفيزي:", script_text)

# 2. تحويل النص إلى صوت عربي واضح بدون حظر عبر gTTS
tts = gTTS(text=script_text, lang="ar", slow=False)
tts.save("egyptian_base.mp3")

# 3. تحويل النبرة لصوتك الحقيقي عبر Seed-VC
vc_client = Client("Bajiyo/Seed-VC_test_2")
vc_result = vc_client.predict(
    source=handle_file("egyptian_base.mp3"),
    target=handle_file("voice.mp3"),
    diffusion_steps=30,
    length_adjust=1.0,
    intelligibility_cfg_rate=0.5,
    similarity_cfg_rate=0.5,
    top_p=0.9,
    temperature=1.0,
    repetition_penalty=1.0,
    convert_style=False,
    anonymization_only=False,
    api_name="/predict"
)
my_voice_audio = vc_result[1] if isinstance(vc_result, (list, tuple)) else vc_result

# 4. تحريك صورتك الشخصية لتتحدث بصوتك عبر SadTalker
sad_client = Client("nomad0864/SadTalker")
raw_video = sad_client.predict(
    source_image=handle_file("face.jpg"),
    driven_audio=handle_file(my_voice_audio),
    preprocess="crop",
    still_mode=True,
    use_enhancer=False,
    batch_size=1,
    size_of_image=256,
    pose_style=0,
    api_name="/test"
)

# 5. المونتاج النهائي وحفظ الفيديو
final_video = "final_video.mp4"
subprocess.run(["ffmpeg", "-y", "-i", raw_video, "-c", "copy", final_video], check=True)
print("تم إنتاج الفيديو النهائي بنجاح!")
