param([string]$Gpu, [int]$MinVcpu = 8, [int]$MinMem = 16, [switch]$PublicIp, [string]$Cloud = 'COMMUNITY')
$key = [Environment]::GetEnvironmentVariable('RUNPOD_API_KEY', 'User')
$pub = (Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub" -Raw).Trim()
$agent = [Convert]::ToBase64String([IO.File]::ReadAllBytes('D:\snesAgent\rl\scripts\pod_agent.py'))
$token = -join ((1..32) | ForEach-Object { '{0:x}' -f (Get-Random -Maximum 16) })
# o container grava o agente a partir da variavel AGENT_B64, sobe ele na porta 8001 e segue com o /start.sh da imagem
$docker = "bash -c 'echo `$AGENT_B64 | base64 -d > /pod_agent.py; nohup python3 /pod_agent.py > /pod_agent.log 2>&1 & exec /start.sh'"
$q = 'mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) { id name costPerHr machineId machine { podHostId gpuDisplayName } } }'
$vars = @{ input = @{
    cloudType = $Cloud; gpuCount = 1; gpuTypeId = $Gpu; name = 'snesrl-iss'
    imageName = 'runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04'
    volumeInGb = 10; containerDiskInGb = 20; volumeMountPath = '/workspace'
    minVcpuCount = $MinVcpu; minMemoryInGb = $MinMem; supportPublicIp = [bool]$PublicIp; startSsh = $true
    ports = '22/tcp,7000/http,7001/http,7006/http'; dockerArgs = $docker
    env = @(@{ key = 'PUBLIC_KEY'; value = $pub }, @{ key = 'UPLOAD_TOKEN'; value = $token }, @{ key = 'AGENT_B64'; value = $agent },
            @{ key = 'AGENT_PORT'; value = '7001' })
} }
$r = Invoke-RestMethod -Uri 'https://api.runpod.io/graphql' -Method Post -Headers @{ Authorization = "Bearer $key" } `
    -ContentType 'application/json' -Body (@{ query = $q; variables = $vars } | ConvertTo-Json -Depth 6)
if ($r.errors) { "ERRO ($Gpu, vCPU>=$MinVcpu): " + $r.errors[0].message; exit 1 }
$pod = $r.data.podFindAndDeployOnDemand
# guarda id e token localmente (fora do repositorio) para os proximos passos
@{ id = $pod.id; token = $token; gpu = $pod.machine.gpuDisplayName; costPerHr = $pod.costPerHr } | ConvertTo-Json |
    Set-Content "$env:USERPROFILE\.snesrl_runpod.json"
"pod criado: id=$($pod.id) gpu=$($pod.machine.gpuDisplayName) custo/h=$($pod.costPerHr)"
