#!/usr/bin/env python3
#
# Creates the input files that are not provided with the assignment:
#   inputs/aad_image.ppm   a P6 PPM image (a Julia set); its dimensions are chosen so that the last 40 bytes of the file
#                          are in the last SHA1 chunk (file size modulo 64 between 40 and 55): one chunk per attempt
#   inputs/aad_image.jpg   the same image as a JPEG file (the "extra" file type)
#
import numpy as np
from PIL import Image

def header_len(w, h):
    return len("P6\n%d %d\n255\n" % (w, h))

# find dimensions close to 640x480 for which the file size mod 64 is in [44, 52]
best = None
for h in range(470, 491):
    for w in range(630, 651):
        n = header_len(w, h) + 3 * w * h
        if 44 <= n % 64 <= 52:
            d = abs(w - 640) + abs(h - 480)
            if best is None or d < best[0]:
                best = (d, w, h, n)
_, w, h, n = best
print("image size: %dx%d, file size %d, file size mod 64 = %d" % (w, h, n, n % 64))

# Julia set
y, x = np.mgrid[-1.2:1.2:h*1j, -1.8:1.8:w*1j]
z = x + 1j * y
c = complex(-0.8, 0.156)
it = np.zeros(z.shape, dtype=np.float64)
alive = np.ones(z.shape, dtype=bool)
for i in range(200):
    z[alive] = z[alive] ** 2 + c
    esc = alive & (np.abs(z) > 4)
    it[esc] = i + 1 - np.log2(np.log2(np.abs(z[esc])))
    alive &= ~esc
t = np.clip(it / it.max(), 0.0, 1.0)
r = (255 * np.clip(1.5 * np.sin(3.0 * t + 0.5) ** 2 + 0.1, 0, 1)).astype(np.uint8)
g = (255 * np.clip(np.sin(5.0 * t + 1.5) ** 2, 0, 1)).astype(np.uint8)
b = (255 * np.clip(0.3 + 0.7 * np.sqrt(t), 0, 1)).astype(np.uint8)
img = np.dstack([r, g, b])
img[alive] = (8, 8, 24)
im = Image.fromarray(img, "RGB")

with open("inputs/aad_image.ppm", "wb") as f:
    f.write(b"P6\n%d %d\n255\n" % (w, h))
    f.write(img.tobytes())
im.save("inputs/aad_image.jpg", quality=90, optimize=True)
