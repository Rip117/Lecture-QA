[readme.md](https://github.com/user-attachments/files/36293983/readme.md)
# Lecture-QA: RAG Teaching Assistant

A Retrieval-Augmented Generation (RAG) system that answers student questions over video lectures and points to the exact video and timestamp where a topic is taught. Everything runs locally with open-source models, so no paid API is needed.

**Pipeline:** lecture video → audio (FFmpeg) → timestamped transcript (Whisper) → embeddings (BGE-M3) → cosine-similarity retrieval → answer (Llama 3.2 via Ollama)

## Prerequisites

- Python 3.9+
- [FFmpeg](https://ffmpeg.org/) available on your `PATH`
- [Ollama](https://ollama.com/) installed, with the two models pulled:

```bash
ollama pull bge-m3
ollama pull llama3.2
```

- Python packages:

```bash
pip install openai-whisper torch pandas scikit-learn numpy joblib requests
```

An NVIDIA GPU (CUDA) is optional. Whisper uses it automatically if available and falls back to CPU otherwise, which is much slower.

## Project structure

```
.
├── video_to_mp3.py       # Step 2: videos/  -> audios/
├── create_chunks.py      # Step 3: audios/  -> jsons/
├── mergeChunks.py        # Step 4 (optional): jsons/ -> new_jsons/
├── read_chunks.py        # Step 5: jsons/   -> embeddings.joblib
├── process_incoming.py   # Step 6: ask questions
└── .gitignore
```

These folders and files are created locally and are git-ignored: `videos/`, `audios/`, `jsons/`, `embeddings.joblib`, `prompt.txt`, `response.txt`.

## Usage

Run every script from the repository root, because the scripts use relative paths.

### Step 1 - Collect your videos

Create a `videos/` folder and put your lecture videos in it. Name each file as:

```
<prefix>-<lecture number>_<title>.<extension>
```

For example: `Lecture-01_Introduction.mp4`. The lecture number is taken from the part after the `-`, and the title from the part after the first `_`, so avoid extra underscores in titles.

### Step 2 - Convert videos to mp3

```bash
mkdir audios
python video_to_mp3.py
```

This runs FFmpeg on every file in `videos/` and writes `<number>_<title>.mp3` files into `audios/`.

### Step 3 - Transcribe audio to timestamped JSON

```bash
python create_chunks.py
```

This transcribes every mp3 in `audios/` with the Whisper `medium` model and saves one JSON file per lecture in `jsons/`. Each segment keeps its lecture number, title, start time, end time and text.

By default the script assumes Hindi audio and translates it to English (`language="hi"`, `task="translate"`). For English lectures, change these options in `create_chunks.py`.

### Step 4 - (Optional) Merge short segments

```bash
python mergeChunks.py
```

Whisper segments are short. This script merges every 5 consecutive segments into one longer chunk and writes the result to `new_jsons/`. `read_chunks.py` reads from `jsons/` by default, so to use the merged chunks, change the folder name in `read_chunks.py` from `jsons` to `new_jsons`.

### Step 5 - Create embeddings

Make sure Ollama is running (`ollama serve`), then:

```bash
python read_chunks.py
```

This embeds every chunk with BGE-M3 through Ollama and saves everything as a DataFrame in `embeddings.joblib`.

### Step 6 - Ask questions

```bash
python process_incoming.py
```

Enter a question when prompted. The script embeds the question, finds the 7 most similar chunks by cosine similarity, and sends them to Llama 3.2 along with your question. The answer names the relevant video(s) and timestamps. It is printed on screen and also saved to `response.txt`, and the full prompt is saved to `prompt.txt`.

The prompt in `process_incoming.py` currently says the course is *Compiler Designing*. Edit that line to match your own course.

## Troubleshooting

- **"Ollama is not reachable at http://localhost:11434"**: start it with `ollama serve`.
- **FFmpeg errors in Step 2**: check that `ffmpeg` runs in your terminal and that the `audios/` folder exists.
- **Slow answers**: generation with Llama 3.2 is slow on a laptop GPU or CPU. Reducing `top_results` in `process_incoming.py` shortens the prompt.

## Planned work

Better chunking and re-ranking, multi-video upload, a React chat interface that jumps the player to the cited timestamp, and a REST API with Docker packaging.
