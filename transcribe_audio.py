import json
import os
import sys

import torch
import whisper

# Settings: change these for other lectures (e.g. "en" and "transcribe")
MODEL_NAME = "medium"
LANGUAGE = "hi"
TASK = "translate"

# Folders are located next to this script, wherever you run it from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(BASE_DIR, "audios")
JSON_DIR = os.path.join(BASE_DIR, "jsons")

SETTINGS = {"model": MODEL_NAME, "language": LANGUAGE, "task": TASK}


def already_done(json_path):
    """True only if a readable JSON made with the current settings exists."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f).get("settings") == SETTINGS
    except (OSError, ValueError, AttributeError):
        return False


def transcribe(model, audio, json_path, device):
    number, title = audio.split("_", 1)
    title = os.path.splitext(title)[0]

    result = model.transcribe(
        os.path.join(AUDIO_DIR, audio),
        language=LANGUAGE,
        task=TASK,
        fp16=(device == "cuda"),
    )

    chunks = [
        {"number": number, "title": title, "start": s["start"],
         "end": s["end"], "text": s["text"]}
        for s in result["segments"]
    ]

    # Temp file stays outside jsons/, so read_chunks.py never sees it
    tmp_path = os.path.join(BASE_DIR, "transcript.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(
            {"settings": SETTINGS, "chunks": chunks, "text": result["text"]},
            f, ensure_ascii=False, indent=2,
        )
    os.replace(tmp_path, json_path)


def main():
    if not os.path.isdir(AUDIO_DIR):
        sys.exit(f"Audio folder not found: {AUDIO_DIR}")
    os.makedirs(JSON_DIR, exist_ok=True)

    pending = []
    for audio in sorted(os.listdir(AUDIO_DIR)):
        if "_" not in audio or not audio.lower().endswith(".mp3"):
            continue
        json_path = os.path.join(JSON_DIR, f"{audio}.json")
        if already_done(json_path):
            print(f"Skipping (already done): {audio}")
        else:
            pending.append((audio, json_path))

    if not pending:
        print("Nothing to transcribe.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = whisper.load_model(MODEL_NAME, device=device)

    failed = []
    for audio, json_path in pending:
        print(f"Transcribing: {audio}")
        try:
            transcribe(model, audio, json_path, device)
            print(f"Saved: {json_path}")
        except Exception as e:
            print(f"FAILED: {audio}: {e}")
            failed.append(audio)

    print(f"\nDone: {len(pending) - len(failed)} saved, {len(failed)} failed.")
    if failed:
        sys.exit("Failed files: " + ", ".join(failed))


if __name__ == "__main__":
    main()
