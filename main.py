import subprocess
import argparse

def run_command(command):
    print(f"\nRunning: {' '.join(command)}")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error running {' '.join(command)}")
        print(result.stderr)
    else:
        print(result.stdout)

def main():
    parser = argparse.ArgumentParser(description="Pipeline: transcribe + analyse all audio files.")
    parser.add_argument("--events", action="store_true", help="Enable events mode for transcription")
    args = parser.parse_args()

    # Step 1: Run transcription
    transcribe_cmd = ["python", "transcribe_all.py"]
    if args.events:
        transcribe_cmd.append("--events")
    run_command(transcribe_cmd)

    # Step 2: Run analysis
    run_command(["python", "analyse_all.py"])

    print("\nPipeline complete: transcriptions + analyses generated.")

if __name__ == "__main__":
    main()
