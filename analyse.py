import os
import re
import json
from gpt4all import GPT4All

# -----------------------------
# Load GPT4All (singleton)
# -----------------------------
_gpt4all_model = None

def load_gpt4all():
    global _gpt4all_model
    if _gpt4all_model is None:
        _gpt4all_model = GPT4All(
            model_name="qwen2.5-coder-14b-instruct-q4_0.gguf",
            model_path="models/",
            allow_download=False
        )
    return _gpt4all_model

# -----------------------------
# Core analysis function
# -----------------------------
def analyze_character_file(filepath, output_dir="analysis"):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"{filepath} not found")

    os.makedirs(output_dir, exist_ok=True)

    # Read transcript
    with open(filepath, "r") as f:
        transcript = f.read().strip()

    character = os.path.basename(filepath).split(".")[0]

    # Build GPT4All prompt
    prompt = f"""
You are a Truth Weaver AI. Analyze the transcript below and determine how much truth the speaker's statements hold.

Transcript:
{transcript}

Return ONLY valid JSON in this exact format:

{{
  "shadow_id": "{character}",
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

    # Run GPT4All model
    model = load_gpt4all()
    with model.chat_session():
        response = model.generate(prompt, max_tokens=700)

    raw_response = response.strip()

    # Extract JSON
    match = re.search(r"\{.*\}", raw_response, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group(0))
        except json.JSONDecodeError:
            result = {"error": "Invalid JSON", "raw": raw_response}
    else:
        result = {"error": "No JSON found", "raw": raw_response}

    # Save JSON
    output_path = os.path.join(output_dir, f"{character}.json")
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Analysis saved → {output_path}")
    return result

# -----------------------------
# CLI entry (optional)
# -----------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze a character transcript file with GPT4All.")
    parser.add_argument("file", type=str, help="Path to character transcript .txt file")
    parser.add_argument("-o", "--output_dir", type=str, default="analysis", help="Output directory for JSON")
    args = parser.parse_args()

    analyze_character_file(args.file, args.output_dir)
