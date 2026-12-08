# Mostra o fim do log do treino do DQN no pod do RunPod (dados do pod em ~/.snesrl_runpod.json).
#   pod_log.ps1              ultimas 20 partidas
#   pod_log.ps1 -Linhas 50   ultimas 50
#   pod_log.ps1 -Resumo      resumo em blocos de 25 partidas
#   pod_log.ps1 -Seguir      fica aberto e escreve cada partida nova (confere a cada 5 s) ate Ctrl+C
param([int]$Linhas = 20, [switch]$Resumo, [switch]$Seguir)
$cfg = Get-Content "$env:USERPROFILE\.snesrl_runpod.json" -Raw | ConvertFrom-Json
$agent = "https://$($cfg.id)-7001.proxy.runpod.net"
$hdr = @{ 'X-Token' = $cfg.token }

function Rodar([string]$cmd) {
    $job = (Invoke-RestMethod -Uri "$agent/run" -Method Post -Headers $hdr -Body $cmd -TimeoutSec 60).job
    do { Start-Sleep -Milliseconds 700; $j = Invoke-RestMethod -Uri "$agent/job/$job" -Headers $hdr -TimeoutSec 30 } until ($j.done)
    @($j.output -split "`n" | Where-Object { $_.Trim() })
}

$log = '/workspace/snesAgent/rl/runs/dqn/treino.log'
if ($Resumo) {
    Rodar "cd /workspace/snesAgent/rl && python scripts/resumo_dqn.py runs/dqn/treino.log 25 | tail -$Linhas" | ForEach-Object { Write-Host $_ }
    return
}
$vistas = Rodar "tail -$Linhas $log"
$vistas | ForEach-Object { Write-Host $_ }
if (-not $Seguir) { return }
$ultima = $vistas[-1]
while ($true) {
    Start-Sleep 5
    try { $vistas = Rodar "tail -60 $log" } catch { Write-Host "(pod sem resposta, tentando de novo)" -ForegroundColor DarkGray; continue }
    $i = [Array]::LastIndexOf($vistas, $ultima)
    $novas = if ($i -ge 0) { $vistas | Select-Object -Skip ($i + 1) } else { $vistas }
    $novas | ForEach-Object { Write-Host $_ }
    if ($vistas.Count) { $ultima = $vistas[-1] }
}
