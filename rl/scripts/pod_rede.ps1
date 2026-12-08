# Baixa a rede atual do treino no pod do RunPod para runs/dqn/rede.pt (usada por run_dqn.py --tela).
# Copia no pod antes de baixar, para nao pegar o arquivo no meio de uma gravacao.
#   pod_rede.ps1
$cfg = Get-Content "$env:USERPROFILE\.snesrl_runpod.json" -Raw | ConvertFrom-Json
$agent = "https://$($cfg.id)-7001.proxy.runpod.net"
$hdr = @{ 'X-Token' = $cfg.token }
$job = (Invoke-RestMethod -Uri "$agent/run" -Method Post -Headers $hdr -TimeoutSec 60 `
    -Body 'mkdir -p /workspace/copia && cp /workspace/snesAgent/rl/runs/dqn/rede.pt /workspace/copia/rede.pt && md5sum /workspace/copia/rede.pt').job
do { Start-Sleep 1; $j = Invoke-RestMethod -Uri "$agent/job/$job" -Headers $hdr -TimeoutSec 30 } until ($j.done)
$md5pod = ($j.output -split ' ')[0]
$tmp = Join-Path $env:TEMP "snesrl_rede"
Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory $tmp | Out-Null
Invoke-WebRequest -Uri "$agent/tar?path=copia" -Headers $hdr -OutFile "$tmp\r.tgz" -TimeoutSec 300 -UseBasicParsing
& "$env:SystemRoot\System32\tar.exe" -xzf "$tmp\r.tgz" -C $tmp copia/rede.pt
$md5 = (Get-FileHash "$tmp\copia\rede.pt" -Algorithm MD5).Hash.ToLower()
if ($md5 -ne $md5pod) { "ERRO: download incompleto ($md5 <> $md5pod)"; exit 1 }
Copy-Item "$tmp\copia\rede.pt" "$PSScriptRoot\..\runs\dqn\rede.pt" -Force
"rede baixada do pod (MD5 conferido)"
