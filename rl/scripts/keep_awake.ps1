# Impede a suspensao automatica do Windows enquanto o processo -ProcessId estiver vivo.
# Nao muda configuracoes de energia: so avisa o Windows (SetThreadExecutionState) e libera ao sair.
# Fechar a tampa ou mandar suspender ainda suspende.
param([Parameter(Mandatory = $true)][int]$ProcessId)
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class Power { [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f); }
"@
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
[Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
try {
    while (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 60 }
} finally {
    [Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
}
