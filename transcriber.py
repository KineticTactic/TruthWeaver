import argparse
import numpy as np
import tensorflow_hub as hub
import soundfile as sf
import librosa
import whisper
import opensmile
import json, urllib.request, os

# -----------------------------
# CONFIG
# -----------------------------
WINDOW_SIZE_SEC = 1.0
CONFIDENCE_THRESHOLD = 0.1
IGNORE_LABELS = ["Human sounds", "Speech"]

# -----------------------------
# Load models (globals)
# -----------------------------
_whisper_model = None
_yamnet_model = None
_yamnet_labels = None
_smile = None

def load_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = whisper.load_model("base")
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

# -----------------------------
# Core transcription function
# -----------------------------
def transcribe_file(file_path, include_events=False):
    """Transcribe an audio file with Whisper and optional YAMNet events."""
    whisper_model = load_whisper_model()
    yam_model = load_yamnet_model() if include_events else None
    labels = load_yamnet_labels() if include_events else None
    smile = load_opensmile()

    # Whisper transcription
    whisper_result = whisper_model.transcribe(file_path, word_timestamps=False)
    segments = whisper_result["segments"]

    # Audio loading
    audio, sr = sf.read(file_path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sr = 16000

    yam_events = []
    if include_events:
        window_size_samples = int(WINDOW_SIZE_SEC * sr)
        for i in range(0, len(audio), window_size_samples):
            chunk = audio[i:i+window_size_samples]
            if len(chunk) < window_size_samples:
                break
            scores, _, _ = yam_model(chunk)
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

    if not include_events:
        transcript = " ".join(seg["text"] for seg in segments)
        return transcript.lower(), yam_events

    # Merge transcript + openSMILE events
    merged_transcript = ""
    for seg in segments:
        seg_start, seg_end = seg["start"], seg["end"]
        start_sample, end_sample = int(seg_start * sr), int(seg_end * sr)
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

        for y in yam_events:
            if (y['start'] >= seg_start and y['start'] <= seg_end) or \
                (y['end'] >= seg_start and y['end'] <= seg_end):
                if y['label'] not in IGNORE_LABELS:
                    seg_events.append(y['label'])

        event_str = " ".join(f"[{e}]" for e in seg_events)
        merged_transcript += f"{event_str} {seg['text']} "

    return merged_transcript, yam_events

# -----------------------------
# CLI entry
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Transcribe audio with Whisper, optional YAMNet events.")
    parser.add_argument("audiofile", type=str, help="Path to audio file")
    parser.add_argument("--events", action="store_true", help="Include YAMNet events in transcript")
    parser.add_argument("-o", "--output", type=str, default=None, help="Output .txt file")
    args = parser.parse_args()

    transcript, yam_events = transcribe_file(args.audiofile, include_events=args.events)

    output_path = args.output or ("transcription/" + args.audiofile.split("/")[-1].rsplit(".", 1)[0] + ".txt")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        f.write(transcript)

    print(f"Transcript saved to {output_path}")
    if args.events:
        print("Detected YAMNet events:")
        for e in yam_events:
            print(f"{e['start']:.2f}-{e['end']:.2f}s | {e['label']} | score={e['score']:.3f}")

if __name__ == "__main__":
    main()
