import os, json, subprocess
from gradio_client import Client, handle_file

HF_TOKEN = os.getenv("HF_TOKEN") or None
REF_FACE = "face.jpg"  # تأكد أن اسم صورتك الأصلية في المستودع مطابق لهذا الاسم

def generate_scene_image(prompt, out_path):
    img_spaces = [
        "black-forest-labs/FLUX.1-schnell",
        "ByteDance/SDXL-Lightning",
    ]
    for space in img_spaces:
        try:
            client = Client(space, hf_token=HF_TOKEN)
            res = client.predict(
                prompt=f"Cinematic photorealistic portrait of a young Middle Eastern man, {prompt}, dramatic lighting, 9:16 vertical, 8k",
                width=768,
                height=1344,
                num_inference_steps=4,
                api_name="/infer"
            )
            src = res[0] if isinstance(res, (list, tuple)) else res
            os.replace(src, out_path)
            return True
        except Exception as e:
            print(f"تخطي {space}: {e}")
    return False

def apply_your_face(scene_path, final_img_path):
    swap_spaces = [
        "tonyassi/face-swap",
        "felixrosberg/face-swap",
    ]
    for space in swap_spaces:
        try:
            client = Client(space, hf_token=HF_TOKEN)
            res = client.predict(
                input_image=handle_file(scene_path),
                face_image=handle_file(REF_FACE),
                api_name="/predict"
            )
            src = res[0] if isinstance(res, (list, tuple)) else res
            os.replace(src, final_img_path)
            return True
        except Exception as e:
            print(f"تعذر دمج الوجه عبر {space}: {e}")
    os.replace(scene_path, final_img_path)
    return False

def build_final_video(image_paths, audio_path, output_video="final.mp4"):
    # حساب مدة الصوت وتقسيمها بالتساوي على الصور الثلاث
    dur = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path
    ]).decode().strip())
    seg = max(3.0, dur / len(image_paths))
    frames = int(seg * 30)

    clips = []
    for i, img in enumerate(image_paths):
        clip = f"clip_{i}.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", img,
            "-vf", f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,zoompan=z='min(zoom+0.0012,1.15)':d={frames}:s=1080x1920:fps=30",
            "-t", str(seg), "-c:v", "libx264", "-pix_fmt", "yuv420p", clip
        ], check=True)
        clips.append(clip)

    with open("list.txt", "w") as f:
        for c in clips:
            f.write(f"file '{c}'\n")

    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "list.txt",
        "-i", audio_path, "-c:v", "copy", "-c:a", "aac", "-shortest", output_video
    ], check=True)
