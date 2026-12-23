# ==============================================================================
# 分层 env 加载器（PowerShell）
#
#   .\scripts\env.ps1                     打印合并后的环境（密钥已脱敏）
#   .\scripts\env.ps1 <cmd> [args...]     在合并后的环境里执行命令
#
# 加载顺序： env\0*.env（编号序）→ env\90-local.env（本机覆盖，最后）
# ==============================================================================
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Command)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot

function Import-EnvFile([string]$Path) {
    foreach ($line in Get-Content -LiteralPath $Path -Encoding UTF8) {
        $t = $line.Trim()
        if ($t -eq '' -or $t.StartsWith('#')) { continue }
        if ($t -notmatch '^([A-Za-z_][A-Za-z0-9_]*)=(.*)$') { continue }
        $name = $Matches[1]; $value = $Matches[2]
        $value = $value.Trim()
        # 去掉行尾注释（值里没有 # 时才安全）
        if ($value -notmatch '#') { $value = ($value -split '\s+#')[0].Trim() }
        $value = $value.Trim('"').Trim("'")
        # 展开 ${VAR}
        $value = [regex]::Replace($value, '\$\{([A-Za-z_][A-Za-z0-9_]*)\}', {
            param($m)
            $v = [Environment]::GetEnvironmentVariable($m.Groups[1].Value)
            if ($null -eq $v) { '' } else { $v }
        })
        [Environment]::SetEnvironmentVariable($name, $value, 'Process')
    }
}

Get-ChildItem -Path (Join-Path $Root 'env') -Filter '*.env' |
    Where-Object { $_.Name -match '^[0-8]' } |
    Sort-Object Name | ForEach-Object { Import-EnvFile $_.FullName }

$local = Join-Path $Root 'env\90-local.env'
if (Test-Path -LiteralPath $local) { Import-EnvFile $local }

if (-not $Command) {
    Get-ChildItem Env: | Where-Object { $_.Name -notmatch '(_KEY|_SECRET|_TOKEN|_PASSWORD|_PASSPHRASE|PRIVATE_KEY)$' } |
        Sort-Object Name | ForEach-Object { "{0}={1}" -f $_.Name, $_.Value }
    exit 0
}

& $Command[0] @($Command[1..($Command.Count - 1)])
exit $LASTEXITCODE
