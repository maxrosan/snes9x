# Ponte para ver a página de status do Pichau no celular, na rede local deste PC:
# túnel SSH escutando em 0.0.0.0:8011 -> porta 7011 do Pichau. Abra http://<IP deste PC>:8011 no celular.
# Exige a regra de firewall "snesrl status 8011 (rede local)" (entrada TCP 8011, só rede local).
# Religa sozinho quando o túnel cai. Fecha com Ctrl+C ou ao fechar a janela.
#
# Uso: pwsh -File scripts\pichau_lan.ps1 [-Port 8011]
param([int]$Port = 8011)
$ip = (Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias 'Wi-Fi', 'Ethernet' -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike '169.254*' } | Select-Object -First 1).IPAddress
Write-Host "no celular (mesma rede): http://${ip}:$Port/"
while ($true) {
    ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "0.0.0.0:${Port}:localhost:7011" pichau
    Write-Host "$(Get-Date -Format HH:mm) túnel caiu; religando em 15 s"
    Start-Sleep 15
}
