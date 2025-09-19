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
├── truth_weaver_app.py   # Streamlit web app version
├── truth_weaver_cli.py   # CLI tool version
├── requirements.txt      # Python dependencies
└── README.md             # Documentation
```

---

## ⚙️ Installation

1. Clone the repo:
	```bash
	git clone https://github.com/your-username/truth-weaver.git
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
4. Download and place your GPT4All model file (e.g.,
	`qwen2.5-coder-14b-instruct-q4_0.gguf`) into your GPT4All models directory (usually `~/.gpt4all/`).

---

## 🖥️ Running the Streamlit Web App

Start the app:
```bash
streamlit run truth_weaver_app.py
```

Upload an audio file (`.wav`, `.mp3`, `.flac`, `.ogg`)

See transcription + detected events

Get structured AI analysis with a truth score bar

---

## 💻 Running the CLI Tool

Process an audio file directly in the terminal:
```bash
python truth_weaver_cli.py path/to/audio.wav
```

### Example Output

```
Processing audio...

📝 Enriched Transcript:
[pause] I have worked in [stress] Python for [happy] three years.

🔊 YAMNet Events:
1.00-2.00s | Laughter | score=0.812
3.00-4.00s | Keyboard typing | score=0.645

Analyzing with GPT4All...

🤖 GPT4All Truth Weaver Analysis:
{
  "shadow_id": "phoenix_2024",
  "truth_score": 0.68,
  "revealed_truth": {
	 "programming_experience": "3 years",
	 "programming_language": "Python",
	 "skill_mastery": "intermediate",
	 "leadership_claims": "fabricated",
	 "team_experience": "individual contributor",
	 "skills_and_keywords": ["machine learning"]
  },
  "deception_patterns": [
	 {
		"lie_type": "experience_inflation",
		"contradictory_claims": ["6 years", "3 years"]
	 }
  ]
}

📊 Truth Score: 0.68 (0=low, 1=high truth)
```

---

## 📝 Notes

- Whisper works best with `.wav` or `.flac`
- Large models (Whisper “medium” or “large”) give better results if you have a GPU
- GPT4All must have access to a valid model file
- OpenSMILE feature extraction may be CPU-heavy on long files

---

## 📜 License

MIT License © 2025 Your Name
