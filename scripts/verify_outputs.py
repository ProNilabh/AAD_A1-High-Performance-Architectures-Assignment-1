#!/usr/bin/env python3
#
# Independent verification of the modified files (python hashlib, PIL, pypdf/pdftotext, ...)
#
import hashlib, subprocess, sys, zlib
import numpy as np
from PIL import Image

ok = True
def report(name, cond, text):
    global ok
    ok &= bool(cond)
    print("%-4s %-34s %s" % ("OK" if cond else "FAIL", name, text))

def sha1(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()

# the hashes
for f in ["deti_4_2_37_aad.pdf", "example_frame_001_aad.png", "aad_image_aad.ppm", "aad_image_aad.jpg"]:
    h = sha1("outputs/" + f)
    report(f, h.endswith("0" * 8), h)

# PDF: the same pages / text as the original, comment just before startxref
a = open("inputs/deti_4_2_37_original.pdf", "rb").read()
b = open("outputs/deti_4_2_37_aad.pdf", "rb").read()
i = b.rindex(b"startxref")
j = b.rindex(b"\n%", 0, i)
print("     PDF comment:", b[j + 1:i - 1].decode())
report("pdf: only a comment was added", b[:j + 1] + b[i:] == a and b.rindex(b"startxref") > j, "%d -> %d bytes" % (len(a), len(b)))
t1 = subprocess.run(["pdftotext", "inputs/deti_4_2_37_original.pdf", "-"], capture_output=True).stdout
t2 = subprocess.run(["pdftotext", "outputs/deti_4_2_37_aad.pdf", "-"], capture_output=True).stdout
report("pdf: pdftotext output identical", t1 == t2 and len(t1) > 0, "%d bytes of text" % len(t1))
r = subprocess.run(["pdfinfo", "outputs/deti_4_2_37_aad.pdf"], capture_output=True, text=True)
report("pdf: pdfinfo", r.returncode == 0 and "Pages" in r.stdout, r.stdout.split("Pages:")[1].split("\n")[0].strip() + " page(s), no errors" if r.returncode == 0 else r.stderr)
try:
    import pypdf
    rd = pypdf.PdfReader("outputs/deti_4_2_37_aad.pdf")
    report("pdf: pypdf", len(rd.pages) >= 1, "%d page(s)" % len(rd.pages))
except ImportError:
    pass

# PNG: all chunk CRCs are good, same pixels, tEXt chunk present
png = open("outputs/example_frame_001_aad.png", "rb").read()
idx = 8; chunks = []
while idx < len(png):
    ln = int.from_bytes(png[idx:idx + 4], "big"); typ = png[idx + 4:idx + 8]
    crc = int.from_bytes(png[idx + 8 + ln:idx + 12 + ln], "big")
    chunks.append((typ.decode(), ln, zlib.crc32(png[idx + 4:idx + 8 + ln]) == crc, png[idx + 8:idx + 8 + ln]))
    idx += 12 + ln
report("png: chunks", all(c[2] for c in chunks) and [c[0] for c in chunks][-2:] == ["tEXt", "IEND"], " ".join("%s%s" % (c[0], "" if c[2] else "(BAD CRC)") for c in chunks))
print("     tEXt:", chunks[-2][3].replace(b"\0", b"|").decode("latin1"))
p1 = np.array(Image.open("inputs/example_frame_001_original.png").convert("RGB"))
p2i = Image.open("outputs/example_frame_001_aad.png"); p2 = np.array(p2i.convert("RGB"))
report("png: same pixels (PIL)", (p1 == p2).all(), "%s, text=%s" % (p2i.size, dict(p2i.text)))
r = subprocess.run(["convert", "outputs/example_frame_001_aad.png", "-format", "%#", "info:"], capture_output=True, text=True)
report("png: ImageMagick can read it", r.returncode == 0, r.stdout.strip() or r.stderr.strip())

# PPM: the same image, only the least significant bit of the last 40 bytes may differ
a = open("inputs/aad_image.ppm", "rb").read()
b = open("outputs/aad_image_aad.ppm", "rb").read()
d = [k for k in range(len(a)) if a[k] != b[k]]
report("ppm: same size and header", len(a) == len(b) and a[:15] == b[:15], "%d bytes" % len(b))
report("ppm: only the LSB of the last 40 bytes", all(k >= len(a) - 40 and (a[k] ^ b[k]) == 1 for k in d), "%d bytes differ (offsets %s...)" % (len(d), d[:3]))
im = Image.open("outputs/aad_image_aad.ppm"); im.load()
report("ppm: PIL can read it", im.size == (639, 480), str(im.size))

# JPEG: decodes to exactly the same image, with a comment
a = Image.open("inputs/aad_image.jpg"); b = Image.open("outputs/aad_image_aad.jpg")
pa = np.array(a.convert("RGB")); pb = np.array(b.convert("RGB"))
report("jpg: same decoded pixels", (pa == pb).all(), "%s" % (b.size,))
jb = open("outputs/aad_image_aad.jpg", "rb").read()
k = jb.rindex(b"\xff\xfe")
seg_len = int.from_bytes(jb[k + 2:k + 4], "big")
report("jpg: COM segment just before EOI", k + 2 + seg_len == len(jb) - 2 and jb[-2:] == b"\xff\xd9", "comment=%r" % jb[k + 4:k + 2 + seg_len].decode("latin1"))
r = subprocess.run(["ffmpeg", "-v", "error", "-i", "outputs/aad_image_aad.jpg", "-f", "null", "-"], capture_output=True, text=True)
report("jpg: ffmpeg decodes without errors", r.returncode == 0 and r.stderr.strip() == "", r.stderr.strip() or "no errors")
r = subprocess.run(["convert", "outputs/aad_image_aad.jpg", "-format", "%#", "info:"], capture_output=True, text=True)
report("jpg: ImageMagick can read it", r.returncode == 0, r.stdout.strip() or r.stderr.strip())

print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
