"""Monta o pacote para treinar no RunPod (Linux) com o core ja compilado.

Uso: python scripts/make_runpod_package.py [--with-rom] [--out ../dist/snesrl-runpod.tar.gz]

Conteudo (dentro de snesAgent/):
  rl/snesrl, rl/scripts, rl/games (estados), rl/docs, rl/bin/linux-x64/snes9x_libretro.so,
  rl/requirements-runpod.txt, rl/setup_runpod.sh, rl/README.md
  roms/<ROM>.sfc  (so com --with-rom)
Fora: .venv, runs, __pycache__, a DLL do Windows.
"""

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

RL = Path(__file__).resolve().parents[1]
REPO = RL.parent
INCLUDE = ["snesrl", "scripts", "games", "docs", "bin/linux-x64", "requirements-runpod.txt",
           "setup_runpod.sh", "run_runpod.sh", "run_service.sh", "README.md"]
SKIP_PARTS = {"__pycache__", ".venv", "runs"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-rom", action="store_true")
    ap.add_argument("--out", default=str(REPO / "dist" / "snesrl-runpod.tar.gz"))
    a = ap.parse_args()

    so = RL / "bin" / "linux-x64" / "snes9x_libretro.so"
    if not so.exists():
        sys.exit(f"falta {so}: compile o core para Linux antes")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def filt(ti: tarfile.TarInfo):
        if SKIP_PARTS & set(Path(ti.name).parts):
            return None
        if ti.name.endswith(".sh") or ti.name.endswith(".so"):
            ti.mode = 0o755
        else:
            ti.mode = 0o755 if ti.isdir() else 0o644
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = "root"
        return ti

    with tarfile.open(out, "w:gz") as tar:
        for item in INCLUDE:
            tar.add(RL / item, arcname=f"snesAgent/rl/{item}", filter=filt)
        if a.with_rom:
            for rom in sorted((REPO / "roms").glob("*.sfc")):
                tar.add(rom, arcname=f"snesAgent/roms/{rom.name}", filter=filt)
    with tarfile.open(out) as tar:
        names = tar.getnames()
    sha = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
    print(f"{out}  {out.stat().st_size / 1e6:.1f} MB  {len(names)} arquivos  sha256 {sha}")
    print("ROM incluida" if any(n.endswith(".sfc") for n in names) else "ROM NAO incluida (envie separado para snesAgent/roms/)")


if __name__ == "__main__":
    main()
