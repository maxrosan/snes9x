# Copia periodicamente os resultados de um treino no RunPod para este PC (rl/runs/<nome>).
# Usa o agente HTTP do pod (porta 7001; id e senha em ~/.snesrl_runpod.json). Os modelos intermediarios
# (round_*.zip) ficam so no pod; vem last.zip, progress.csv, train.log, videos e TensorBoard.
# Para sozinho quando o pod deixa de responder por 30 minutos seguidos (pod parado).
#
# Uso: pwsh -File scripts\sync_runpod.ps1 -Name ppo_runpod [-Minutes 10]
param([string]$Name = 'ppo_runpod', [int]$Minutes = 10)
$cfg = Get-Content "$env:USERPROFILE\.snesrl_runpod.json" -Raw | ConvertFrom-Json
$url = "https://$($cfg.id)-7001.proxy.runpod.net/tar?path=snesAgent/rl/runs/$Name"
$dest = Join-Path $PSScriptRoot '..\runs'
$log = Join-Path $dest "$Name.sync.log"
New-Item -ItemType Directory -Force $dest | Out-Null
$fails = 0
while ($true) {
    $tmp = Join-Path $env:TEMP "snesrl_$Name.tgz"
    try {
        Invoke-WebRequest -Uri $url -Headers @{ 'X-Token' = $cfg.token } -OutFile $tmp -TimeoutSec 600
        tar -xzf $tmp -C $dest
        $fails = 0
        "$(Get-Date -Format s) copiado ($([int]((Get-Item $tmp).Length / 1MB)) MB)" | Add-Content $log
    } catch {
        $fails++
        "$(Get-Date -Format s) falhou ($fails): $($_.Exception.Message)" | Add-Content $log
        if ($fails * $Minutes -ge 30) { "$(Get-Date -Format s) pod sem resposta; encerrando" | Add-Content $log; break }
    }
    Start-Sleep -Seconds ($Minutes * 60)
}
