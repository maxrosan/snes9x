#!/usr/bin/env bash
# Espera o treino no RunPod terminar ("treino encerrado" no train.log) e baixa na hora os resultados
# finais (o run_runpod.sh espera 60 s antes de parar o pod). Le id e senha de ~/.snesrl_runpod.json.
#
# Uso: bash scripts/wait_runpod_end.sh ppo_runpod
set -u
NAME="${1:-ppo_runpod}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
CFG="$HOME/.snesrl_runpod.json"
command -v cygpath >/dev/null && CFG=$(cygpath -w "$CFG")   # Git Bash: o Python do Windows precisa de C:\...
PY="$HERE/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY=python3
ID=$("$PY" -c "import json;print(json.load(open(r'$CFG'))['id'])")
TOKEN=$("$PY" -c "import json;print(json.load(open(r'$CFG'))['token'])")
if [ -z "$ID" ] || [ -z "$TOKEN" ]; then echo "nao consegui ler $CFG"; exit 3; fi
echo "$(date '+%F %T') vigiando o pod $ID (treino $NAME)"
LOG_URL="https://$ID-7000.proxy.runpod.net/files/train.log"
TAR_URL="https://$ID-7001.proxy.runpod.net/tar?path=snesAgent/rl/runs/$NAME"

fails=0
while true; do
  if log=$(curl -sf --max-time 20 "$LOG_URL"); then
    fails=0
    if grep -q "treino encerrado" <<<"$log"; then
      echo "$(date '+%F %T') treino encerrado no pod; baixando resultados finais"
      for try in 1 2 3; do
        if curl -sf --max-time 50 -H "X-Token: $TOKEN" "$TAR_URL" -o "/tmp/$NAME.final.tgz"; then
          tar -xzf "/tmp/$NAME.final.tgz" -C "$HERE/runs" && echo "resultados finais copiados para runs/$NAME" && break
        fi
        sleep 3
      done
      grep -E "rodada|encerrado|ATENCAO" <<<"$log" | tail -n 4
      exit 0
    fi
  else
    fails=$((fails + 1))
    # 10 minutos sem resposta: o pod ja parou (fica valendo a ultima copia do sync_runpod.ps1)
    if [ "$fails" -ge 40 ]; then echo "$(date '+%F %T') pod sem resposta ha 10 min; usando a ultima copia"; exit 2; fi
  fi
  sleep 15
done
