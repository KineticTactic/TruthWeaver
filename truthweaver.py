import argparse
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import soundfile as sf
import librosa
import whisper
import opensmile
import json, urllib.request, re, os
from gpt4all import GPT4All 

# -----------------------------
# CONFIG
# -----------------------------
WINDOW_SIZE_SEC = 1.0
CONFIDENCE_THRESHOLD = 0.1
IGNORE_LABELS = ["Human sounds", "Speech"]

# -----------------------------
# Load models (cached globals)
# -----------------------------
_whisper_model = None
_yamnet_model = None
_yamnet_labels = None
_smile = None
_gpt4all_model = None

def load_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = whisper.load_model("base")  # change to "medium" if you have GPU
    return _whisper_model

def load_yamnet_model():
    global _yamnet_model
    if _yamnet_model is None:
        _yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")
    return _yamnet_model

def load_yamnet_labels():
    global _yamnet_labels
    if _yamnet_labels is None:
        labels_url = "https://raw.githubusercontent.com/audioset/ontology/master/ontology.json"
        labels_json = json.loads(urllib.request.urlopen(labels_url).read())
        _yamnet_labels = [labels_json[i]['name'] for i in range(521)]
    return _yamnet_labels

def load_opensmile():
    global _smile
    if _smile is None:
        _smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals
        )
    return _smile

def load_gpt4all():
    global _gpt4all_model
    if _gpt4all_model is None:
        _gpt4all_model = GPT4All(model_name="qwen2.5-coder-14b-instruct-q4_0.gguf", model_path="models/", allow_download=False)
        # _gpt4all_model = GPT4All("Qwen2.5-Coder-14B-Instruct-GGUF", allow_download=True)
    return _gpt4all_model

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
    "skills_and_keywords": List[String]
  }},
  "deception_patterns": [
    {{
      "lie_type": "string",
      "contradictory_claims": List[String]
    }}
  ]
}}
"""

    with model.chat_session():
        response = model.generate(prompt, max_tokens=700)

    raw_response = response.strip()
    match = re.search(r"\{.*\}", raw_response, re.DOTALL)
    if match:
        try:
            js = json.loads(match.group(0))
            return js
        except json.JSONDecodeError:
            return {"error": "Invalid JSON from model", "raw": raw_response}
    else:
        return {"error": "No JSON found", "raw": raw_response}

# -----------------------------
# CLI entry point
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="🎤 Truth Weaver: Audio Analysis & Reality Check (CLI version)")
    parser.add_argument("audiofile", type=str, help="Path to audio file (wav, mp3, flac, ogg)")
    args = parser.parse_args()

    file_path = args.audiofile
    if not os.path.exists(file_path):
        print(f"Error: file {file_path} not found.")
        return

    print("Processing audio...")
    transcript, yam_events = process_audio(file_path)

    print("\n---- Enriched Transcript: ----")
    print(transcript)

    print("\n---- YAMNet Events: ----")
    for e in yam_events:
        print(f"{e['start']:.2f}-{e['end']:.2f}s | {e['label']} | score={e['score']:.3f}")

    print("\n---- Analyzing with GPT4All: ----")
    analysis = analyze_with_gpt4all(transcript, yam_events)

    print("\n---- GPT4All Truth Weaver Analysis: ----")
    analysis["shadow_id"] = file_path.split("/")[-1].split(".")[0]
    print(json.dumps(analysis, indent=2))

    if "truth_score" in analysis:
        score = float(analysis["truth_score"])
        print(f"\nTruth Score: {score:.2f} (0=low, 1=high truth)")

if __name__ == "__main__":
    main()
