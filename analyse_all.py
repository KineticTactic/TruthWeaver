import os
import json
from analyse import analyze_character_file

TRANSCRIPT_DIR = "transcription"
OUTPUT_DIR = "analysis"

def analyse_all():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_results = []

    # Loop through all .txt transcripts
    for fname in os.listdir(TRANSCRIPT_DIR):
        if not fname.endswith(".txt"):
            continue

        filepath = os.path.join(TRANSCRIPT_DIR, fname)
        print(f"Analyzing {filepath} ...")

        result = analyze_character_file(filepath, OUTPUT_DIR)
        all_results.append(result)

    # Save merged analysis.json
    merged_path = "analysis.json"
    with open(merged_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nAll analyses merged into {merged_path}")

if __name__ == "__main__":
    analyse_all()
