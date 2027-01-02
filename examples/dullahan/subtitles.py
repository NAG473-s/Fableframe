# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""English dialogue cues in seconds on the untrimmed soundtrack."""

from pathlib import Path

# Gold type is the rider. The other lines belong to Nora.
CUES = (
    (1.75, 2.95, "In Ireland,", False),
    (3.02, 5.25, "we call him the Dullahan.", False),
    (6, 7.77, "He rides at night,", False),
    (7.87, 9.96, "carrying his own head.", False),
    (10.31, 12.88, "If that black horse stops,", False),
    (13.08, 14.31, "and the rider calls", False),
    (14.31, 15.77, "your full name…", False),
    (16.2, 17.42, "you die.", False),
    (17.55, 18.86, "The first time,", False),
    (18.92, 21.25, "I had one gold coin.", False),
    (21.5, 23.08, "Nora…", True),
    (23.31, 24.96, "Gold!", True),
    (25.31, 26.98, "My mother always said", False),
    (27.16, 29.24, "he was afraid of gold.", False),
    (30.29, 31.9, "The second night,", False),
    (32, 34.38, "he caught me on the bridge.", False),
    (34.86, 36.29, "Nora Fl—", True),
    (36.61, 38.17, "Looking for this?", False),
    (39, 40.86, "It worked again.", False),
    (41.18, 43.53, "Then my fingers slipped.", False),
    (44.37, 46.21, "I should've run.", False),
    (46.65, 48.98, "But he looked so lonely,", False),
    (48.99, 50.35, "I asked him…", False),
    (50.71, 52.46, "What's your name?", False),
    (52.89, 54.24, "My name?", True),
    (54.73, 56.59, "On the third night,", False),
    (56.83, 59.13, "the river took the bridge.", False),
    (59.25, 60.51, "This time,", False),
    (60.57, 62.12, "I had nothing.", False),
    (62.28, 63.68, "Help!", False),
    (63.97, 65.02, "Please!", False),
    (65.07, 66.94, "Take my hand!", True),
    (68.13, 70.28, "You could've let me drown.", False),
    (70.49, 72.23, "Why save me?", False),
    (72.41, 74.18, "You asked my name.", True),
    (74.39, 75.81, "Nobody had", True),
    (75.81, 77.99, "in a hundred years.", True),
    (78.14, 80.39, "It's Éamon.", True),
    (80.53, 81.95, "Or it was…", True),
    (81.99, 83.68, "once.", True),
    (84.13, 85.94, "Thank you, Éamon.", False),
    (86.29, 89.48, "He never did finish mine.", False),
)


def timecode(t):
    minutes, ms = divmod(round(t * 1000), 60000)
    seconds, ms = divmod(ms, 1000)
    return f"00:{minutes:02}:{seconds:02},{ms:03}"


def srt():
    return "\n".join(
        f"{i}\n{timecode(start)} --> {timecode(stop)}\n{line}\n"
        for i, (start, stop, line, _) in enumerate(CUES, start=1)
    )


if __name__ == "__main__":
    Path(__file__).with_name("The-Dullahan.en.srt").write_text(srt(), encoding="utf-8")
