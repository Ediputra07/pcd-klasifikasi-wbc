"""Ekstrak arsip dataset dari Drive ke /content/data (sekali per sesi Colab)."""
import os
import subprocess

ARSIP_DEFAULT = ["Train.rar", "TestA.rar", "TestB.zip", "GrTh.zip"]


def siapkan(drive_dir, arsip=ARSIP_DEFAULT, data="/content/data"):
    os.makedirs(data, exist_ok=True)
    for f in arsip:
        src = os.path.join(drive_dir, f)
        out = os.path.join(data, os.path.splitext(f)[0])
        if os.path.exists(out):
            print("sudah ada:", out)
            continue
        if not os.path.exists(src):
            print("TIDAK ADA di Drive:", src)
            continue
        os.makedirs(out)
        if f.endswith(".rar"):
            subprocess.run(["unrar", "x", "-idq", "-o+", src, out + "/"], check=True)
        else:
            subprocess.run(["unzip", "-q", "-o", src, "-d", out], check=True)
        print("diekstrak:", f)
    return data
