# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Dialogue poses. Nora's offscreen narration never drives her lips."""

from fableframe import Mouth, VisemeTrack


def dialogue(*lines):
    keys = []
    for line in lines:
        for syllable in line.split():
            stamp, pose = syllable.split("/")
            keys.append((float(stamp), pose))
    return VisemeTrack(*keys)


NORA = dialogue(
    # Looking for this?
    "36.57/rest 36.68/L 36.76/OO 36.84/KG 36.93/EE 37.02/TDN 37.09/FV 37.18/OH 37.25/R 37.29/TH 37.37/EE 37.56/SZ 37.88/rest",
    # What's your name?
    "50.68/rest 50.79/OO 50.91/AA 51.01/SZ 51.12/SH 51.25/OH 51.33/R 51.38/TDN 51.54/EH 51.76/EE 51.92/MBP 52.13/rest",
    # Help! Please!
    "62.26/rest 62.5/EH 62.67/AA 62.98/AA 63.18/EH 63.27/L 63.37/MBP 63.53/rest",
    "63.91/MBP 64.07/L 64.23/EH 64.38/EE 64.53/EE 64.74/SZ 64.94/rest",
    # You could have let me drown.
    "68.31/rest 68.44/OO 68.61/KG 68.71/OO 68.81/FV 68.89/L 69.06/EH 69.13/TDN 69.22/MBP 69.29/EE 69.4/TDN 69.47/R 69.65/AA 69.79/OH 69.99/TDN 70.16/rest",
    # Why save me?
    "70.52/rest 70.61/OO 70.78/AA 70.94/EE 71.06/SZ 71.21/EH 71.36/EE 71.5/FV 71.58/MBP 71.78/EE 71.94/EE 72.16/rest",
    # Thank you, Éamon.
    "84.08/rest 84.17/TH 84.32/EH 84.47/TDN 84.54/KG 84.71/OO 84.86/OO 85.02/rest 85.24/EH 85.34/EE 85.46/MBP 85.58/EH 85.74/TDN 85.94/rest",
)
EAMON = dialogue(
    # Attempts I and II.
    "21.46/rest 21.64/TDN 21.82/OH 22.14/OH 22.27/R 22.51/AA 22.7/EH 22.89/FV 23.03/rest",
    "23.23/rest 23.35/KG 23.56/OH 23.94/OH 24.15/L 24.34/TDN 24.72/rest",
    "34.79/rest 34.93/TDN 35.17/OH 35.29/OH 35.42/R 35.56/AA 35.79/EH 35.96/FV 36.09/L 36.25/rest",
    # My name?
    "52.86/rest 53.03/MBP 53.22/AA 53.34/EE 53.42/TDN 53.56/EH 53.67/EE 53.79/MBP 54.07/rest",
    # Take my hand!
    "65.02/rest 65.09/TDN 65.21/EH 65.32/EE 65.41/KG 65.52/MBP 65.63/AA 65.74/EE 65.86/EH 66.07/AA 66.34/EH 66.46/TDN 66.72/rest",
    # You asked my name.
    "72.35/rest 72.53/OO 72.72/AA 72.89/SZ 73.04/KG 73.1/TDN 73.25/MBP 73.4/AA 73.5/EE 73.58/TDN 73.69/EH 73.82/EE 73.98/MBP 74.12/rest",
    # Nobody had in a hundred years.
    "74.43/rest 74.52/TDN 74.65/OH 74.79/MBP 74.91/AA 75/TDN 75.1/EE 75.23/EH 75.33/AA 75.5/TDN 75.72/rest",
    "76.21/EH 76.34/TDN 76.42/EH 76.6/AA 76.73/TDN 76.83/R 76.94/EH 77.04/TDN 77.19/EE 77.33/EH 77.46/R 77.6/SZ 77.93/rest",
    # It's Éamon. Or it was … once.
    "78.17/rest 78.29/EE 78.38/TDN 78.56/SZ 78.88/rest 79.51/rest 79.68/EH 79.83/EE 79.93/MBP 80.04/EH 80.23/TDN 80.37/rest",
    "80.54/rest 80.66/OH 80.76/R 80.87/EE 80.93/TDN 81/OO 81.14/AA 81.31/OH 81.52/SZ 81.82/rest",
    "82.24/rest 82.4/OO 82.58/AA 82.72/TDN 82.93/SZ 83.29/rest",
)


def breath(voice, t, parted):
    m = voice.at(t)
    return Mouth(max(m.opening, parted * (1 - m.seal)), m.roundness, m.spread, m.seal, m.tongue)
