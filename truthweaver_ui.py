import streamlit as st
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import soundfile as sf
import librosa
import whisper
import opensmile
import json, urllib.request, re, os
from gpt4all import GPT4All 
import subprocess

# -----------------------------
# CONFIG
# -----------------------------
WINDOW_SIZE_SEC = 1.0
CONFIDENCE_THRESHOLD = 0.1
IGNORE_LABELS = ["Human sounds", "Speech"]

# -----------------------------
# Load models (cached)
# -----------------------------
@st.cache_resource
def load_whisper_model():
    return whisper.load_model("base")  # change to "medium" if you have GPU

@st.cache_resource
def load_yamnet_model():
    return hub.load("https://tfhub.dev/google/yamnet/1")

@st.cache_resource
def load_yamnet_labels():
    labels_url = "https://raw.githubusercontent.com/audioset/ontology/master/ontology.json"
    labels_json = json.loads(urllib.request.urlopen(labels_url).read())
    return [labels_json[i]['name'] for i in range(521)]

@st.cache_resource
def load_opensmile():
    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals
    )

@st.cache_resource
def load_gpt4all():
    # Make sure you have the model in your GPT4All models folder
    return GPT4All(model_name="qwen2.5-coder-14b-instruct-q4_0.gguf", model_path="models/", allow_download=False)

# -----------------------------
# Helper: process audio
# -----------------------------
def process_audio(file_path):
    whisper_model = load_whisper_model()
    yam_model = load_yamnet_model()
    labels = load_yamnet_labels()
    smile = load_opensmile()

    # --- Whisper transcription ---
    whisper_result = whisper_model.transcribe(file_path, word_timestamps=False)
    segments = whisper_result["segments"]

    # --- Load audio for YAMNet ---
    audio, sr = sf.read(file_path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    elif np.isscalar(audio):
        audio = np.array([audio], dtype=np.float32)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sr = 16000

    # --- YAMNet detection ---
    window_size_samples = int(WINDOW_SIZE_SEC * sr)
    yam_events = []
    for i in range(0, len(audio), window_size_samples):
        chunk = audio[i:i+window_size_samples]
        if len(chunk) < window_size_samples:
            break
        scores, embeddings, spectrogram = yam_model(chunk)
        scores = np.mean(scores.numpy(), axis=0)
        top_id = np.argmax(scores)
        top_score = scores[top_id]
        top_label = labels[top_id]

        if top_score >= CONFIDENCE_THRESHOLD:
            yam_events.append({
                "start": i / sr,
                "end": (i + window_size_samples) / sr,
                "label": top_label,
                "score": float(top_score)
            })

    # --- Merge transcript + openSMILE events ---
    merged_transcript = ""
    for seg in segments:
        seg_start, seg_end = seg["start"], seg["end"]
        start_sample = int(seg_start * sr)
        end_sample = int(seg_end * sr)
        seg_audio = audio[start_sample:end_sample]

        seg_features = smile.process_signal(seg_audio, sr)
        seg_events = []

        for _, row in seg_features.iterrows():
            energy = row.get('pcm_RMSenergy_sma3', 0)
            if energy < 0.01:
                seg_events.append('pause')
            pitch = row.get('F0semitoneFrom27.5Hz_sma3nz_amean', 0)
            if pitch > 120:
                seg_events.append('happy')
            elif pitch < 70:
                seg_events.append('deep voice')
            elif 70 <= pitch <= 90:
                seg_events.append('whisper')
            loudness = row.get('pcm_loudness_sma3', 0)
            if loudness > 0.5:
                seg_events.append('stress')
            if 0.1 < loudness < 0.3 and pitch > 150:
                seg_events.append('laughter')

        # YAMNet overlap
        for y in yam_events:
            if (y['start'] >= seg_start and y['start'] <= seg_end) or \
               (y['end'] >= seg_start and y['end'] <= seg_end):
                if y['label'] not in IGNORE_LABELS:
                    seg_events.append(y['label'])

        event_str = " ".join(f"[{e}]" for e in seg_events)
        merged_transcript += f"{event_str} {seg['text']} "

    return merged_transcript, yam_events

# -----------------------------
# Helper: GPT4All analysis
# -----------------------------
def analyze_with_gpt4all(transcript, yam_events):
    model = load_gpt4all()

    # Convert events to string
    events_str = "\n".join([
        f"{e['start']:.2f}-{e['end']:.2f}s | {e['label']} | score={e['score']:.2f}"
        for e in yam_events
    ])

    prompt = f"""
You are a Truth Weaver AI. Analyze the transcript and event scores to determine how much truth the speaker's statements hold.

Transcript:
{transcript}

Detected Events:
{events_str}

Return ONLY valid JSON in this exact format:

{{
  "shadow_id": "phoenix_2024",
  "truth_score": float between 0 and 1,
  "revealed_truth": {{
    "programming_experience": "string",
    "programming_language": "string",
    "skill_mastery": "string",
    "leadership_claims": "string",
    "team_experience": "string",
    "skills_and_keywords": List[String],
    ...
  }},
  "deception_patterns": [
    {{
      "lie_type": "string",
      "contradictory_claims": List[String],
      ...
    }}
  ]
}}


Example output:
{{
    "shadow_id": "phoenix_2024",
    "revealed_truth": {{
        "programming_experience": "3-4 years",
        "programming_language": "python",
        "skill_mastery": "intermediate",
        "leadership_claims": "fabricated",
        "team_experience": "individual contributor",
        "skills and other keywords": ["Machine Learning"]
    }},
    "deception_patterns": [
    {{
        "lie_type": "experience_inflation",
        "contradictory_claims": ["6 years", "3 years"]
    }}
    ],
}}
"""

    with model.chat_session():
        response = model.generate(prompt, max_tokens=700)

    raw_response = response.strip()
    match = re.search(r"\{.*\}", raw_response, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"error": "Invalid JSON from model", "raw": raw_response}
    else:
        return {"error": "No JSON found", "raw": raw_response}

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🎤 Truth Weaver: Audio Analysis & Reality Check")

uploaded_file = st.file_uploader("Upload an audio file", type=["wav", "mp3", "flac", "ogg"])

if uploaded_file:
    temp_path = f"temp_{uploaded_file.name}"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.audio(temp_path)

    with st.spinner("Processing audio..."):
        transcript, yam_events = process_audio(temp_path)

    st.subheader("📝 Enriched Transcript")
    st.write(transcript)

    st.subheader("🔊 YAMNet Events")
    for e in yam_events:
        st.write(f"{e['start']:.2f}-{e['end']:.2f}s | {e['label']} | score={e['score']:.3f}")

    with st.spinner("Analyzing with GPT4All..."):
        analysis = analyze_with_gpt4all(transcript, yam_events)

    st.subheader("🤖 GPT4All Truth Weaver Analysis")
    st.json(analysis)

    # Show truth score visually
    if "truth_score" in analysis:
        st.subheader("📊 Truth Score")
        st.progress(min(max(float(analysis["truth_score"]), 0), 1))

    os.remove(temp_path)