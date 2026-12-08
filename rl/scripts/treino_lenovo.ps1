# Treino do DQN no Lenovo, sem janela e com prioridade baixa; grava em runs\dqn\treino.log (retoma do checkpoint).
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\treino_lenovo.ps1
$rl = Split-Path $PSScriptRoot -Parent
Set-Location $rl
$env:PYTHONUNBUFFERED = '1'
$p = Start-Process -FilePath "$rl\.venv\Scripts\python.exe" -ArgumentList 'snesrl\run_dqn.py', '--treinar', '-1' `
    -WorkingDirectory $rl -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput "$rl\runs\dqn\treino_atual.log" -RedirectStandardError "$rl\runs\dqn\treino_erros.log"
$p.PriorityClass = 'BelowNormal'
"treino iniciado: pid $($p.Id)"
