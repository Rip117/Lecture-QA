# converts the videos to mp3
import os
import subprocess

os.makedirs("audios", exist_ok=True)

for file in os.listdir("videos"):
    name = os.path.splitext(file)[0]          # "Lecture-01_Introduction"
    prefix, title = name.split("_", 1)        # split at the first "_" only
    tutorial_number = prefix.split("-")[1]    # "01"
    print(tutorial_number, title)
    subprocess.run(["ffmpeg", "-i", f"videos/{file}",
                    f"audios/{tutorial_number}_{title}.mp3"])
