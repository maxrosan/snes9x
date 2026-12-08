# Acompanha um treino que roda no Pichau (contêiner snesrl-<nome> no WSL), como as páginas do RunPod:
#   - abre um túnel SSH: página de status em http://localhost:7011 e TensorBoard em http://localhost:7016
#     (são as portas 7000 e 7006 do contêiner, publicadas no Pichau como 7011 e 7016);
#   - a cada -Minutes copia runs/<nome> (sem os modelos intermediários round_*.zip) para rl/runs/<nome>.
# Fecha sozinho com Ctrl+C ou ao fechar a janela.
#
# Uso: pwsh -File scripts\pichau_view.ps1 [-Name ppo17] [-Minutes 10] [-NoCopy]
param([string]$Name = 'ppo17', [int]$Minutes = 10, [switch]$NoCopy)
$dest = Join-Path $PSScriptRoot '..\runs'
function Open-Tunnel {
    Start-Process ssh -ArgumentList '-N', '-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes',
        '-o', 'ServerAliveInterval=30', '-L', '7011:localhost:7011', '-L', '7016:localhost:7016', 'pichau' `
        -NoNewWindow -PassThru
}
$tunnel = Open-Tunnel
Start-Sleep 4
if ($tunnel.HasExited) { Write-Host 'túnel não abriu: o Pichau responde? (ssh pichau hostname)'; exit 1 }
Write-Host "status:      http://localhost:7011/"
Write-Host "TensorBoard: http://localhost:7016/"
Start-Process 'http://localhost:7011/'
$nextCopy = Get-Date
try {
    # o túnel cai quando a rede pisca (ou o PC dorme); religa sozinho a cada 30 s até voltar
    while ($true) {
        if ($tunnel.HasExited) {
            Write-Host "$(Get-Date -Format HH:mm) túnel caiu; religando"
            Start-Sleep 30
            $tunnel = Open-Tunnel
            Start-Sleep 4
            continue
        }
        if (-not $NoCopy -and (Get-Date) -ge $nextCopy) {
            $nextCopy = (Get-Date).AddMinutes($Minutes)
            $tmp = Join-Path $env:TEMP "snesrl_$Name.pichau.tgz"
            # cmd faz o redirecionamento: o pipe do PowerShell estraga dados binarios
            cmd /c "ssh -o BatchMode=yes pichau `"wsl -e tar -czf - -C /home/max/snesrl/snesAgent/rl/runs --exclude=round_*.zip $Name`" > `"$tmp`" 2>NUL"
            & "$env:SystemRoot\System32\tar.exe" -xzf $tmp -C $dest
            Write-Host "$(Get-Date -Format HH:mm) copiado runs\$Name ($([int]((Get-Item $tmp).Length / 1MB)) MB)"
        }
        Start-Sleep 15
    }
} finally {
    if (-not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -Force }
}
