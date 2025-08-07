import torch
import cv2
import re
import time
from PIL import Image
import numpy as np
from torch.nn.functional import cosine_similarity
from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    AutoProcessor, AutoModelForImageTextToText,
    XCLIPProcessor, XCLIPModel,
    VideoMAEImageProcessor, VideoMAEForVideoClassification
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

blip_processor = blip_model = None
smol_processor = smol_model = None
smol500m_processor = smol500m_model = None
xclip_processor = xclip_model = None
videomae_processor = videomae_model = None

sentiment_labels = ["a happy scene", "a sad scene", "an angry moment", "a neutral situation"]

def load_models():
    global blip_processor, blip_model
    global smol_processor, smol_model
    global smol500m_processor, smol500m_model
    global xclip_processor, xclip_model
    global videomae_processor, videomae_model

    blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device).eval()
    if device.type == "cuda":
        blip_model = blip_model.half()

    smol_path = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    smol_processor = AutoProcessor.from_pretrained(smol_path)
    smol_model = AutoModelForImageTextToText.from_pretrained(
        smol_path, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
    ).to(device).eval()

    smol500m_path = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    smol500m_processor = AutoProcessor.from_pretrained(smol500m_path)
    smol500m_model = AutoModelForImageTextToText.from_pretrained(
        smol500m_path, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
    ).to(device).eval()

    xclip_processor = XCLIPProcessor.from_pretrained("microsoft/xclip-base-patch32")
    xclip_model = XCLIPModel.from_pretrained("microsoft/xclip-base-patch32").to(device).eval()
    if device.type == "cuda":
        xclip_model = xclip_model.half()

    videomae_path = "MCG-NJU/videomae-base-finetuned-kinetics"
    videomae_processor = VideoMAEImageProcessor.from_pretrained(videomae_path)
    videomae_model = VideoMAEForVideoClassification.from_pretrained(videomae_path).to(device).eval()

def sample_frames(video_path, count=8):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(total // count, 1)
    frames = []
    for i in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * interval)
        ret, frm = cap.read()
        if not ret:
            continue
        img = Image.fromarray(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)).resize((224, 224))
        frames.append(img)
    cap.release()
    return frames

def gen_summary(processor, model, frames, max_tokens=90):
    try:
        frames = frames[:3]
        messages = [{
            "role": "user",
            "content": [
                *[{"type": "image", "image": img} for img in frames],
                {"type": "text", "text": "These are frames from a video. Describe in detail what is happening overall. Include people, actions, setting, and emotional tone. Summarize this scene."}
            ]
        }]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(images=frames, text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.1
            )
        raw_text = processor.batch_decode(output, skip_special_tokens=True)[0]
        text = re.sub(r"(User:|Assistant:|Prompt:|These are frames.*?scene\.)", "", raw_text, flags=re.DOTALL).strip()
        if text and text[-1] not in ".!?":
            text += "."
        return text
    except Exception as e:
        return f"Error: {e}"

def generate_video_summary_blip(frames, max_frames=4):
    if not frames or len(frames) == 0:
        return "No frames available to generate summary."

    captions = []
    selected_indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)

    for i in selected_indices:
        img = frames[i]

        prompt = (
            "Describe this scene in one or two complete sentences. "
            "Include what people are doing, their body language, facial expressions, clothing, "
            "any visible electronic devices like laptops or phones, the lighting, and the environment."
        )

        try:
            inputs = blip_processor(images=img, prompt=prompt, return_tensors="pt").to(device)

            if device.type == "cuda":
                inputs = {k: (v.half() if v.dtype.is_floating_point else v) for k, v in inputs.items()}

            with torch.no_grad():
                out = blip_model.generate(
                    **inputs,
                    max_new_tokens=120,
                    do_sample=True,
                    temperature=0.9,
                    top_p=0.95,
                    repetition_penalty=1.1
                )

            caption = blip_processor.decode(out[0], skip_special_tokens=True).strip()
            caption = re.sub(r"(?i)this is a video frame.*?tone[. ]*", "", caption).strip()

            # Minimal caption filtering logic
            if caption and len(caption.split()) >= 5:
                if caption[-1] not in ".!?":
                    caption += "."
                captions.append(caption)

        except Exception as e:
            print(f"[BLIP ERROR] Frame {i}: {e}")

    full_caption = " ".join(captions).strip()

    if not full_caption:
        return "The frames are too visually ambiguous or poorly lit to generate a clear description."

    return full_caption

def detect_visual_sentiment(frames):
    try:
        inputs = xclip_processor(videos=[frames], return_tensors="pt").to(device)
        if device.type == "cuda":
            inputs = {k: (v.half() if v.dtype.is_floating_point else v) for k, v in inputs.items()}
        with torch.no_grad():
            vid_feat = xclip_model.get_video_features(**inputs)
        vid_feat = vid_feat / vid_feat.norm(p=2, dim=-1, keepdim=True)
        txt_inputs = xclip_processor(text=sentiment_labels, return_tensors="pt", padding=True).to(device)
        if device.type == "cuda":
            txt_inputs = {k: (v.half() if v.dtype.is_floating_point else v) for k, v in txt_inputs.items()}
        with torch.no_grad():
            txt_feat = xclip_model.get_text_features(**txt_inputs)
        txt_feat = txt_feat / txt_feat.norm(p=2, dim=-1, keepdim=True)
        sims = cosine_similarity(vid_feat, txt_feat.unsqueeze(0), dim=-1)
        idx = torch.argmax(sims, dim=1).item()
        return {
            "a happy scene": "The video conveys a joyful and uplifting atmosphere, suggesting positive emotions such as happiness, excitement, or warmth shared between individuals or reflected in the environment.",
            "a sad scene": "The video reflects a somber and emotionally heavy mood, indicating feelings of sorrow, loneliness, or emotional vulnerability, either through expressions, actions, or overall tone.",
            "an angry moment": "The video expresses a tense and possibly confrontational atmosphere, with cues of frustration, aggression, or heightened emotional intensity between individuals or within the scene.",
            "a neutral situation": "The video appears calm and emotionally balanced, showing no strong indicators of joy, sadness, or anger, and instead portraying a steady or observational tone."
        }[sentiment_labels[idx]]
    except Exception as e:
        return f"XCLIP error: {e}"

def detect_sentiment_videomae(video_path):
    try:
        cap = cv2.VideoCapture(video_path)
        frames = []
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = max(total // 16, 1)
        for i in range(16):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * interval)
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (224, 224))
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        if len(frames) < 16:
            return "Video too short for VideoMAE."
        inputs = videomae_processor(frames, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = videomae_model(**inputs)
        predicted_class = outputs.logits.argmax(-1).item()
        return f"VideoMAE Sentiment: {videomae_model.config.id2label[predicted_class]}"
    except Exception as e:
        return f"VideoMAE error: {e}"

def process_video_with_profiling(video_path, summary_type="both", sentiment_type="xclip"):
    timings, results = {}, {}
    frames = sample_frames(video_path)
    if summary_type == "smolvlm2" or summary_type == "both":
        start = time.time()
        results["smol_summary"] = gen_summary(smol_processor, smol_model, frames)
        timings["SmolVLM2 2.2B"] = round(time.time() - start, 2)
    if summary_type == "smol500m":
        start = time.time()
        results["smol500m_summary"] = gen_summary(smol500m_processor, smol500m_model, frames, max_tokens=80)
        timings["SmolVLM2 500M"] = round(time.time() - start, 2)
    if summary_type == "blip" or summary_type == "both":
        start = time.time()
        results["blip_summary"] = generate_video_summary_blip(frames)
        timings["BLIP"] = round(time.time() - start, 2)
    if sentiment_type == "xclip":
        start = time.time()
        results["sentiment"] = detect_visual_sentiment(frames)
        timings["Sentiment (XCLIP)"] = round(time.time() - start, 2)
    if sentiment_type == "videomae":
        start = time.time()
        results["sentiment"] = detect_sentiment_videomae(video_path)
        timings["Sentiment (VideoMAE)"] = round(time.time() - start, 2)
    timings["Total"] = round(sum(timings.values()), 2)
    print("--- timings:", timings)
    return results, timings

