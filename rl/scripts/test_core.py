"""Teste da fase 1: o core roda sem janela, desenha, e save/load e deterministico.

Uso: python scripts/test_core.py <rom.sfc> [pasta_saida]
"""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl import SnesCore, buttons_mask  # noqa: E402


def digest(core: SnesCore) -> str:
    h = hashlib.sha256(core.ram.tobytes())
    h.update(core.frame_rgb().tobytes())
    return h.hexdigest()[:16]


def random_inputs(n: int, seed: int) -> list[int]:
    """Sequencia de botoes aleatorios, mudando a cada 8 quadros, sem SELECT."""
    rng = np.random.default_rng(seed)
    allowed = [b for b in range(12) if b != 2]
    seq = []
    for _ in range(n // 8):
        mask = 0
        for b in rng.choice(allowed, size=rng.integers(0, 3), replace=False):
            mask |= 1 << int(b)
        seq += [mask] * 8
    return seq


def play(core: SnesCore, seq: list[int], every: int = 60) -> list[str]:
    hashes = []
    for i, m in enumerate(seq):
        core.step(m, 1, render=True)
        if (i + 1) % every == 0:
            hashes.append(digest(core))
    return hashes


def main():
    rom = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out_test_core")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    core = SnesCore(rom)
    print(f"core carregado em {time.perf_counter() - t0:.2f}s  fps={core.fps:.3f}  "
          f"tela={core.width}x{core.height}  ram={core.ram.size} bytes")

    # 1) Imagens do boot (sem botoes)
    marks = {120: "f0120", 360: "f0360", 600: "f0600"}
    for f in range(1, 601):
        core.step(0, 1, render=f in marks)
        if f in marks:
            Image.fromarray(core.frame_rgb()).save(out / f"{marks[f]}.png")
    print("PNGs salvos:", ", ".join(f"{v}.png" for v in marks.values()))

    # 2) Velocidade
    n = 1800
    t0 = time.perf_counter()
    core.step(0, n, render=False)
    t_norender = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(n // 4):
        core.step(0, 4, render=True)  # 1 quadro desenhado a cada 4 (ritmo do agente)
    t_skip4 = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(n):
        core.step(0, 1, render=True)
        core.frame_rgb()
    t_all = time.perf_counter() - t0
    print(f"velocidade: sem desenhar {n / t_norender:.0f} q/s | desenhando 1 de 4 {n / t_skip4:.0f} q/s | "
          f"desenhando todos + RGB {n / t_all:.0f} q/s   (tempo real = {core.fps:.0f} q/s)")

    # 3) Determinismo de save/load
    t0 = time.perf_counter()
    state = core.save_state()
    t_save = time.perf_counter() - t0
    seq = random_inputs(1200, seed=42)
    run_a = play(core, seq)
    t0 = time.perf_counter()
    core.load_state(state)
    t_load = time.perf_counter() - t0
    run_b = play(core, seq)
    same = run_a == run_b
    print(f"save state: {len(state)} bytes, salvar {t_save * 1000:.1f} ms, carregar {t_load * 1000:.1f} ms")
    print(f"determinismo save/load: {'OK' if same else 'FALHOU'}  ({len(run_a)} pontos comparados)")
    if not same:
        first = next(i for i, (a, b) in enumerate(zip(run_a, run_b)) if a != b)
        print(f"  primeira divergencia no ponto {first}: {run_a[first]} != {run_b[first]}")
    Image.fromarray(core.frame_rgb()).save(out / "after_random.png")

    # 4) Hash final para comparar entre processos (mesma ROM + mesmas entradas desde o boot)
    print("hash final:", run_b[-1])
    core.close()
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
