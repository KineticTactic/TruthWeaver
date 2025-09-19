import os
import re
import argparse
from collections import defaultdict
from transcriber import transcribe_file

# -----------------------------
# CONFIG
# -----------------------------
AUDIO_DIR = "audio/evalset"
OUTPUT_DIR = "transcription"
ALL_TRANS_FILE = "transcribed.txt"

def clean_text(text: str) -> str:
    """Keep only lowercase alphabet and spaces."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)   # remove non-alphabet
    text = re.sub(r"\s+", " ", text).strip()  # collapse spaces
    return text

def transcribe_all(include_events=False):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    from collections import defaultdict
    transcripts_by_character = defaultdict(list)
    all_lines = []

    # Process all audio files in AUDIO_DIR
    for fname in sorted(os.listdir(AUDIO_DIR)):
        if not fname.lower().endswith((".wav", ".mp3", ".flac")):
            continue

        filepath = os.path.join(AUDIO_DIR, fname)
        print(f"🎙️ Transcribing {filepath} ...")

        transcript, _ = transcribe_file(filepath, include_events=include_events)

        if include_events:
            cleaned = transcript.lower().strip()  # keep punctuation/symbols
        else:
            cleaned = clean_text(transcript)  # strict cleaning

        # Save per-character grouping
        character = fname.split("_")[0]
        transcripts_by_character[character].append(cleaned)

        # Save per-file line
        all_lines.append(f"{fname}: {cleaned}")

    # Save grouped transcripts (per character)
    for character, transcripts in transcripts_by_character.items():
        output_path = os.path.join(OUTPUT_DIR, f"{character}.txt")
        with open(output_path, "w") as f:
            for t in transcripts:
                f.write(t.strip() + "\n\n")
        print(f"Saved {character} transcript → {output_path}")

    # Save all transcripts in one file
    with open(ALL_TRANS_FILE, "w") as f:
        for line in all_lines:
            f.write(line + "\n")

    print(f"\nAll transcriptions saved to {ALL_TRANS_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe all audio files in a directory.")
    parser.add_argument("--events", action="store_true", help="Include YAMNet + openSMILE events in transcript")
    args = parser.parse_args()

    transcribe_all(include_events=args.events)
