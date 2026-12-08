#!/usr/bin/env bash
# Prepara o pod do RunPod para treinar. Rode de dentro da pasta rl/:  bash setup_runpod.sh
# Esperado: /workspace/snesAgent/rl (este pacote) e /workspace/snesAgent/roms/<ROM>.sfc
set -e
cd "$(dirname "$0")"

# CPUs de verdade do pod: a cota do cgroup (nproc mostra todas as CPUs da maquina fisica)
cpus() {
  if { read -r q p < /sys/fs/cgroup/cpu.max; } 2>/dev/null && [ "$q" != "max" ]; then echo $(( q / p )); else nproc; fi
}

echo "== dependencias"
# mantem o torch com CUDA que ja vem na imagem (um torch mais novo pode nao bater com o driver da maquina)
TORCH_VER=$(python -c 'import torch; print(torch.__version__.split("+")[0])')
echo "torch==$TORCH_VER" > /tmp/constraints.txt
pip install -q -r requirements-runpod.txt -c /tmp/constraints.txt
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sem GPU")
PY
echo "vCPUs do pod (cota): $(cpus)   (nproc da maquina: $(nproc))"

echo "== core (snes9x_libretro.so)"
ls -la bin/linux-x64/snes9x_libretro.so

echo "== ROM"
if ! ls ../roms/*.sfc >/dev/null 2>&1; then
  echo "ROM nao encontrada: envie para $(cd .. && pwd)/roms/"
  exit 1
fi
ls ../roms/

echo "== teste rapido (core + estados identicos aos do Windows)"
python scripts/crossplat_hash.py bra_kickoff 3600 2>&1 | grep -v Map_
echo "esperado:   bra_kickoff ... 3600:63421ac8a605"

echo "== teste do ambiente"
python scripts/test_env.py --episodes 1 --workers "$(( $(cpus) - 1 ))" --out /tmp/test_env 2>&1 | grep -v Map_
echo
echo "Pronto. Para treinar em segundo plano (com TensorBoard, pagina de status e limite de tempo):"
echo "  nohup bash run_runpod.sh ppo_runpod 3h > run_runpod.out 2>&1 &"
