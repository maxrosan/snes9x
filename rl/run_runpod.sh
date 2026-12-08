#!/usr/bin/env bash
# Roda o treino no pod com limite de tempo, TensorBoard (porta TB_PORT, padrao 7006) e pagina de status
# (porta STATUS_PORT, padrao 7000). As portas 6006/8000/8001 podem estar ocupadas pelo nginx da imagem.
# No fim (tempo esgotado ou treino concluido) salva o modelo e PARA o pod (para de cobrar a GPU).
#
# Uso (dentro de rl/):  nohup bash run_runpod.sh ppo_runpod 3h > run_runpod.out 2>&1 &
# Variavel STOP_POD=0 desliga a parada automatica; TRAIN_ARGS passa argumentos extras ao train.py
# (ex.: TRAIN_ARGS="--obs pixels+ram --obs-size 128x112"). Retoma do last.zip se o treino ja existir.
# TRAIN_SCRIPT=scripts/pbt.py roda o Population Based Training no lugar do train.py.
set -u
cd "$(dirname "$0")"
NAME="${1:-ppo_runpod}"
LIMIT="${2:-3h}"
RUN="runs/$NAME"
mkdir -p "$RUN"
# partidas em paralelo: cota de CPU do pod menos 1 (o nproc mostra todas as CPUs da maquina fisica)
if [ -z "${ENVS:-}" ]; then
  if { read -r q p < /sys/fs/cgroup/cpu.max; } 2>/dev/null && [ "$q" != "max" ]; then ENVS=$(( q / p - 1 )); else ENVS=$(( $(nproc) - 1 )); fi
fi

pkill -f "tensorboard --logdir" 2>/dev/null
pkill -f "status_server.py" 2>/dev/null
nohup tensorboard --logdir "$RUN/tb" --bind_all --port "${TB_PORT:-7006}" > "$RUN/tensorboard.log" 2>&1 &
nohup python -u scripts/status_server.py --name "$NAME" --port "${STATUS_PORT:-7000}" > "$RUN/status.log" 2>&1 &

echo "$(date -u +%FT%TZ) inicio do treino $NAME, limite $LIMIT, $ENVS partidas em paralelo" | tee -a "$RUN/train.log"
# SIGINT no fim do prazo: o train.py salva o modelo (last.zip) antes de sair.
timeout -s INT -k 5m "$LIMIT" python -u "${TRAIN_SCRIPT:-scripts/train.py}" --name "$NAME" --resume --envs "$ENVS" --rounds 100000 \
    ${TRAIN_ARGS:-} --save-every 10 --video-every 25 >> "$RUN/train.log" 2>&1
echo "$(date -u +%FT%TZ) treino encerrado (codigo $?)" | tee -a "$RUN/train.log"

if [ "${STOP_POD:-1}" = "1" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  sleep 60   # da tempo para a copia final dos resultados
  echo "$(date -u +%FT%TZ) parando o pod $RUNPOD_POD_ID" | tee -a "$RUN/train.log"
  runpodctl stop pod "$RUNPOD_POD_ID"
fi
