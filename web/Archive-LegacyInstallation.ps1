[CmdletBinding(SupportsShouldProcess)]
param(
    [ValidateRange(1, 65535)][int]$Port = 18765,
    [switch]$Restore
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'IisPaths.ps1')
$paths = Get-AssistantIisPaths
$root = Split-Path $PSScriptRoot -Parent
$legacy = Split-Path $paths.LegacyPublish -Parent
$archive = Join-Path $root 'data\legacy-iis-installation'

function Assert-OrdinaryDirectoryPath([string]$Path) {
    while ($Path) {
        $item = Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
        if ($item -and (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint))) {
            throw "封存路徑必須是實體資料夾：$Path"
        }
        $Path = Split-Path $Path -Parent
    }
}

function Test-InLegacyInstallation([string]$Path) {
    $expanded = [Environment]::ExpandEnvironmentVariables($Path.Trim())
    $full = [IO.Path]::GetFullPath($expanded).TrimEnd('\', '/')
    return $full.Equals($legacy, [StringComparison]::OrdinalIgnoreCase) -or
        $full.StartsWith($legacy + '\', [StringComparison]::OrdinalIgnoreCase)
}

$source, $destination = if ($Restore) { $archive, $legacy } else { $legacy, $archive }
Assert-OrdinaryDirectoryPath $source
Assert-OrdinaryDirectoryPath $destination
if ([IO.Path]::GetPathRoot($source) -ne [IO.Path]::GetPathRoot($destination)) {
    throw '舊站台與封存位置必須位於同一個磁碟。'
}
if (-not (Test-Path -LiteralPath $source -PathType Container)) { throw "找不到待移動的資料夾：$source" }
if (Test-Path -LiteralPath $destination) { throw "目的地已存在，請先核對兩份資料：$destination" }

if (-not $Restore) {
    if (-not $paths.RuntimeConfigured -or (Test-InLegacyInstallation $paths.Runtime)) {
        throw '請先完成 IIS 和桌面橋接的正式遷移。'
    }

    $site = 'PersonalAiAssistantWeb'
    $appcmd = Join-Path $env:windir 'System32\inetsrv\appcmd.exe'
    $currentRoot = & $appcmd list vdir "$site/" /text:physicalPath 2>&1
    if ($LASTEXITCODE -or @($currentRoot).Count -ne 1 -or
        [IO.Path]::GetFullPath([Environment]::ExpandEnvironmentVariables($currentRoot)).TrimEnd('\', '/') -ne $paths.Publish) {
        throw '無法確認正式 IIS 已指向主專案。請用系統管理員的 PowerShell 執行。'
    }
    $virtualDirectories = & $appcmd list vdir /text:physicalPath 2>&1
    if ($LASTEXITCODE -or ($virtualDirectories | Where-Object { Test-InLegacyInstallation $_ })) {
        throw 'IIS 仍使用舊資料夾，或目前無法核對所有 IIS 路徑。'
    }
    $binding = & $appcmd list site $site /text:bindings 2>&1
    if ($LASTEXITCODE -or $binding -ne ('http/127.0.0.1:{0}:' -f $Port)) {
        throw '正式 IIS 繫結和指定的本機連接埠不符。'
    }

    $usingLegacy = Get-CimInstance Win32_Process | Where-Object {
        $_.ProcessId -ne $PID -and $_.CommandLine -like "*$legacy*"
    } | Select-Object -First 1
    if ($usingLegacy) { throw '有程序仍在使用舊站台資料夾。' }

    $origin = "http://127.0.0.1:$Port"
    try {
        $siteKey = [IO.File]::ReadAllText((Join-Path $paths.Runtime 'site.key')).Trim()
        if ($siteKey -notmatch '^[a-zA-Z0-9_-]{40,}$') { throw '桌面連線金鑰格式無效。' }
        $status = Invoke-RestMethod -Uri "$origin/api/status?power=1" -TimeoutSec 5 -MaximumRedirection 0 `
            -Headers @{ Authorization = "Bearer $siteKey"; Origin = $origin }
    } catch {
        throw '無法透過主專案的連線設定查到正式 SQL 開關。'
    }
    if ($status.mode -ne 'off' -or ($null -ne $status.running -and $status.running -ne $false)) {
        throw '封存前需確認正式聊天與訓練皆已關閉，且無作業執行。'
    }
}

if ($PSCmdlet.ShouldProcess($source, "移至 $destination")) {
    [IO.Directory]::Move($source, $destination)
    Write-Output $destination
}
