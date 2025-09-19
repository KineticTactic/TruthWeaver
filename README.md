# 🎤 Truth Weaver: Audio Analysis & Reality Check

Truth Weaver is an **AI-powered audio analysis tool** that takes a speech recording and enriches it with:

- **Transcription** (using [Whisper](https://github.com/openai/whisper))
- **Sound event detection** (using [YAMNet](https://tfhub.dev/google/yamnet/1))
- **Prosodic & emotional features** (using [openSMILE](https://audeering.github.io/opensmile/))
- **Truth / deception analysis** (using [GPT4All](https://github.com/nomic-ai/gpt4all))

It provides two modes of use:
- 🖥️ **Web UI (Streamlit)** → upload audio, see transcript, events, and analysis in a browser.
- 💻 **CLI tool** → run from the terminal with an audio file as input.

---

## 🚀 Features

- Automatic speech transcription with **Whisper**
- Sound classification (laughter, stress, environmental sounds, etc.) with **YAMNet**
- Voice analysis (pitch, loudness, pauses) with **openSMILE**
- AI-generated **truth score** and **deception pattern detection** with **GPT4All**
- Output includes enriched transcript + event timeline + structured JSON analysis

---

## 📦 Models & Libraries Used

1. **[OpenAI Whisper](https://github.com/openai/whisper)**
	- Used for automatic speech recognition (ASR)
	- Converts spoken audio into text segments with timestamps

2. **[Google YAMNet](https://tfhub.dev/google/yamnet/1)**
	- A deep net trained on AudioSet for sound classification
	- Detects non-speech events like laughter, music, noises, etc.

3. **[openSMILE](https://audeering.github.io/opensmile/)**
	- Extracts acoustic features such as pitch, loudness, energy
	- Enables emotional cues like “stress,” “pause,” “happy”

4. **[GPT4All](https://github.com/nomic-ai/gpt4all)**
	- A local LLM used for final “Truth Analysis”
	- Takes transcript + events and produces structured JSON with:
	  - Truth score (0–1)
	  - Revealed truth (experience, skills, etc.)
	  - Deception patterns (contradictions, exaggerations, etc.)

---

## 📂 Repository Structure

```
.
├── models                # GPT4All model file
├── audio                 # audio files
├── truthweaver_ui.py     # Streamlit web app version
├── truthweaver.py        # CLI tool version
├── requirements.txt      # Python dependencies
└── README.md             # Documentation
```

---

## ⚙️ Installation

1. Clone the repo:
	```bash
	git clone https://github.com/KineticTactic/TruthWeaver.git
	cd truth-weaver
	```
2. Create a virtual environment (recommended):
	```bash
	python -m venv venv
	source venv/bin/activate   # Linux/Mac
	venv\Scripts\activate      # Windows
	```
3. Install dependencies:
	```bash
	pip install -r requirements.txt
	```
4. Download GPT4All model file:
    ```bash
    # wget
    wget -O models/qwen2.5-coder-14b-instruct-q4_0.gguf "https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-GGUF/resolve/main/qwen2.5-coder-14b-instruct-q4_0.gguf?download=true"
    # or curl
    curl -L -o models/qwen2.5-coder-14b-instruct-q4_0.gguf "https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-GGUF/resolve/main/qwen2.5-coder-14b-instruct-q4_0.gguf?download=true"
    ```

---

## 🖥️ Running the Streamlit Web App

Start the app:
```bash
streamlit run truthweaver_ui.py
```

Upload an audio file (`.wav`, `.mp3`, `.flac`, `.ogg`)

See transcription + detected events

Get structured AI analysis with a truth score bar

---

## 💻 Running the CLI Tool

Process an audio file directly in the terminal:
```bash
python truthweaver.py audio/buried_confession.mp3
```

### Example Output

```
Processing audio...

{
  "shadow_id": "buried_confession",
  "truth_score": 0.75,
  "revealed_truth": {
    "programming_experience": "moderate",
    "programming_language": "not specified",
    "skill_mastery": "intermediate",
    "leadership_claims": "none mentioned",
    "team_experience": "some, as they reused scripts and modules from others",
    "skills_and_keywords": [
      "architecture",
      "patterns",
      "scripts",
      "modules",
      "stitching"
    ]
  },
  "deception_patterns": [
    {
      "lie_type": "misrepresentation of effort",
      "contradictory_claims": [
        "I usually say I draw the architecture because it's what people expect.",
        "But behind the applause, I mostly copied patterns, reused scripts, and assembled other people's modules."
      ]
    }
  ]
}

📊 Truth Score: 0.68 (0=low, 1=high truth)
```

## Team

DeltaDirac - From IIT Guwahati

- Rudrajeet Pal
- Raj Ratan Gidra
- Shivam