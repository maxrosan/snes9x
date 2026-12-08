# Utilitarios para o pod do RunPod (dados em ~/.snesrl_runpod.json).
#   pod.ps1 status                 estado do pod
#   pod.ps1 wait                   espera o agente HTTP responder
#   pod.ps1 upload <arquivo>       envia para /workspace/<nome>
#   pod.ps1 run <script.sh>        roda o script no pod e mostra a saida ao terminar
param([string]$Cmd, [string]$Arg)
$cfg = Get-Content "$env:USERPROFILE\.snesrl_runpod.json" -Raw | ConvertFrom-Json
$key = [Environment]::GetEnvironmentVariable('RUNPOD_API_KEY', 'User')
$agent = "https://$($cfg.id)-7001.proxy.runpod.net"
$hdr = @{ 'X-Token' = $cfg.token }

switch ($Cmd) {
    'status' {
        $q = 'query { pod(input:{podId:"' + $cfg.id + '"}) { id desiredStatus costPerHr vcpuCount memoryInGb lastStatusChange runtime { uptimeInSeconds gpus { gpuUtilPercent memoryUtilPercent } } } }'
        $r = Invoke-RestMethod -Uri 'https://api.runpod.io/graphql' -Method Post -Headers @{ Authorization = "Bearer $key" } -ContentType 'application/json' -Body (@{ query = $q } | ConvertTo-Json)
        $r.data.pod | ConvertTo-Json -Depth 5
    }
    'wait' {
        for ($i = 0; $i -lt 60; $i++) {
            try { $r = Invoke-RestMethod -Uri "$agent/" -Headers $hdr -TimeoutSec 10; if ($r.rotas) { "agente ok apos $($i * 10)s"; break } } catch { }
            Start-Sleep 10
        }
    }
    'upload' {
        $name = Split-Path $Arg -Leaf
        $r = Invoke-RestMethod -Uri "$agent/upload/$([uri]::EscapeDataString($name))" -Method Put -Headers $hdr -InFile $Arg -TimeoutSec 300
        "enviado: $($r.arquivo) ($($r.bytes) bytes)"
    }
    'run' {
        $job = (Invoke-RestMethod -Uri "$agent/run" -Method Post -Headers $hdr -InFile $Arg -TimeoutSec 60).job
        do { Start-Sleep 5; $j = Invoke-RestMethod -Uri "$agent/job/$job" -Headers $hdr -TimeoutSec 30 } until ($j.done)
        $j.output
        "codigo de saida: $($j.code)"
    }
}
