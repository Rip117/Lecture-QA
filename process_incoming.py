import os

import joblib
import numpy as np
import requests
from sklearn.metrics.pairwise import cosine_similarity

# ----- Settings -----
OLLAMA = "http://localhost:11434/api"
EMBED_MODEL = "bge-m3"      # must be the same model used in read_chunks.py
LLM_MODEL = "llama3.2"
COURSE = "Compiler Design"
TOP_RESULTS = 5             # number of chunks sent to the model
MIN_SCORE = 0.0             # questions scoring below this are rejected (0 = off)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def call_ollama(endpoint, payload, timeout):
    """Send a request to Ollama and return the JSON reply."""
    try:
        r = requests.post(f"{OLLAMA}/{endpoint}", json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError("Ollama is not reachable. Start it with: ollama serve") from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError("Ollama took too long to reply.") from exc
    if not r.ok:
        raise RuntimeError(f"Ollama request failed ({r.status_code}): {r.text}")
    return r.json()


def to_time(seconds):
    """Convert seconds to m:ss, or h:mm:ss for long lectures."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def retrieve(df, matrix, query):
    """Return the chunks closest to the question and the best score."""
    embedding = call_ollama("embed", {"model": EMBED_MODEL, "input": [query]}, 180)["embeddings"][0]
    scores = cosine_similarity(matrix, [embedding]).flatten()
    top = scores.argsort()[::-1][:TOP_RESULTS]  # best match first
    return df.iloc[top], scores[top[0]]


def build_prompt(query, chunks):
    # Times are converted here, so the model does not have to do the maths
    context = "\n".join(
        f"[Video {c['number']}: {c['title']} | {to_time(c['start'])} to {to_time(c['end'])}]\n{c['text'].strip()}"
        for _, c in chunks.iterrows()
    )
    return f"""You are a teaching assistant for the course {COURSE}.
Answer the student's question using ONLY the lecture excerpts below.
Explain briefly, then say which video and time to watch.
Copy video numbers and times exactly as written.
If the excerpts do not answer the question, say it was not found in the lectures.

Lecture excerpts:
{context}

Student's question: {query}
Answer:"""


def main():
    path = os.path.join(BASE_DIR, "embeddings.joblib")
    if not os.path.exists(path):
        raise SystemExit("embeddings.joblib not found. Run read_chunks.py first.")

    df = joblib.load(path)                  # loaded only once
    matrix = np.vstack(df["embedding"])     # one row per chunk

    while True:
        query = input("\nEnter your query (or 'exit'): ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue

        try:
            chunks, best = retrieve(df, matrix, query)
            print(f"(best match score: {best:.2f})")  # use this to choose MIN_SCORE
            if best < MIN_SCORE:
                print("I could not find this in the course lectures.")
                continue

            prompt = build_prompt(query, chunks)
            with open(os.path.join(BASE_DIR, "prompt.txt"), "w", encoding="utf-8") as f:
                f.write(prompt)

            print("Thinking...")
            answer = call_ollama("generate", {
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.2},  # less random answers
            }, 600)["response"]
        except RuntimeError as e:
            print(f"Error: {e}")
            continue

        print("\n" + answer)

        # Sources come straight from the data, so these times are reliable
        sources = "\n".join(
            f"  Video {c['number']} - {c['title']} at {to_time(c['start'])}"
            for _, c in chunks.iterrows()
        )
        print("\nSources:\n" + sources)

        with open(os.path.join(BASE_DIR, "response.txt"), "w", encoding="utf-8") as f:
            f.write(f"{answer}\n\nSources:\n{sources}\n")


if __name__ == "__main__":
    main()
