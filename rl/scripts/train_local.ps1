# Retoma um treino neste PC (Windows), com os mesmos argumentos do contêiner do Pichau.
#   - página de status em http://localhost:7011 e TensorBoard em http://localhost:7016 (as mesmas portas do túnel)
#   - treina sem parar a partir de runs/<nome>/ckpt/last.zip; se o train.py cair, recomeça em 60 s
# Ctrl+C para parar (o checkpoint é gravado a cada 5 rodadas).
#
# Uso: pwsh -File scripts\train_local.ps1 [-Name ppo17] [-Envs 4]
param([string]$Name = 'ppo17', [int]$Envs = 4)
Set-Location (Join-Path $PSScriptRoot '..')
$py = '.venv\Scripts\python.exe'
$run = "runs\$Name"
$env:OMP_NUM_THREADS = "$Envs"; $env:MKL_NUM_THREADS = "$Envs"
$trainArgs = @('--obs', 'pixels+ram', '--obs-size', '128x112', '--action', 'single', '--algo', 'recurrent', '--lstm', '512',
    '--memory', '--demos', 'demos', '--bc-by-level', '--bc-pretrain', '0', '--reward', 'ppo16', '--arch', 'big',
    '--ent', '0.001', '--lr', '1e-4', '--target-kl', '0.03', '--bc-coef', '0.15', '--bc-min', '0.15',
    '--opponents', 'all', '--level', '1,3,5', '--level-weights', '1,1,1')

$status = Start-Process $py -ArgumentList '-u', 'scripts\status_server.py', '--name', $Name, '--port', '7011' `
    -RedirectStandardOutput "$run\status.log" -RedirectStandardError "$run\status.err.log" -WindowStyle Hidden -PassThru
$tb = Start-Process $py -ArgumentList '-m', 'tensorboard.main', '--logdir', "$run\tb", '--port', '7016' `
    -RedirectStandardOutput "$run\tensorboard.log" -RedirectStandardError "$run\tensorboard.err.log" -WindowStyle Hidden -PassThru
Write-Host "status:      http://localhost:7011/"
Write-Host "TensorBoard: http://localhost:7016/"
try {
    while ($true) {
        "$(Get-Date -Format s) inicio do treino $Name no $env:COMPUTERNAME, $Envs partidas em paralelo" | Tee-Object -FilePath "$run\train.log" -Append
        & $py -u scripts\train.py --name $Name --resume --envs $Envs --rounds 100000 @trainArgs --save-every 5 --video-every 50 2>&1 |
            Where-Object { "$_" -notmatch 'Map_LoROMMap' } | Tee-Object -FilePath "$run\train.log" -Append
        "$(Get-Date -Format s) treino parou; recomeca em 60 s" | Tee-Object -FilePath "$run\train.log" -Append
        Start-Sleep 60
    }
} finally {
    foreach ($p in $status, $tb) { if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force } }
}
