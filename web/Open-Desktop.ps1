param(
    [ValidateRange(1, 65535)][int]$Port = 18765,
    [string]$RuntimePath,
    [switch]$FallbackToStandalone,
    [switch]$BridgeOnly
)
$ErrorActionPreference = 'Stop'
$assistantRoot = Split-Path $PSScriptRoot -Parent
. (Join-Path $PSScriptRoot 'IisPaths.ps1')

function Test-Bridge {
    try {
        if (-not (Test-Path -LiteralPath $descriptor)) { return $false }
        $bridge = Get-Content -LiteralPath $descriptor -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($bridge.address -notmatch '^http://127\.0\.0\.1:[0-9]{1,5}$' -or $bridge.key -notmatch '^[a-zA-Z0-9_-]{32,}$') { return $false }
        $result = Invoke-RestMethod -Uri ($bridge.address + '/api/status') -Headers @{Authorization="Bearer $($bridge.key)"} -TimeoutSec 2
        return $result.mode -in @('off','chat','training','stopping')
    } catch { return $false }
}

try {
    $paths = Get-AssistantIisPaths -RuntimePath $RuntimePath
    $runtime = $paths.Runtime
    $descriptor = Join-Path $runtime 'bridge.json'
    $keyFile = Join-Path $runtime 'site.key'
    if (-not (Test-Path -LiteralPath $keyFile -PathType Leaf)) {
        if ($paths.RuntimeConfigured) {
            throw '找不到 IIS 已指定的桌面連線金鑰。請核對部署的連線資料夾。'
        }
        if (Test-Path -LiteralPath (Join-Path $paths.LegacyRuntime 'site.key') -PathType Leaf) {
            throw '這台電腦仍有舊站台的連線資料。請先部署主專案的 IIS 網頁，再開啟桌面捷徑。'
        }
        if ($FallbackToStandalone -and -not $BridgeOnly) {
            & (Join-Path $assistantRoot '.venv\Scripts\python.exe') -m assistant.html_chat
            exit $LASTEXITCODE
        }
        throw '找不到 IIS 桌面連線設定。請先部署主專案的 IIS 網頁。'
    }
    $siteKey = (Get-Content -LiteralPath $keyFile -Raw -Encoding UTF8).Trim()
    if ($siteKey -notmatch '^[a-zA-Z0-9_-]{40,}$') { throw '找不到有效的 IIS 桌面連線設定。' }
    if (-not (Test-Bridge)) {
        $python = Join-Path $assistantRoot '.venv\Scripts\pythonw.exe'
        if (-not (Test-Path -LiteralPath $python)) { throw '找不到 F 槽個人助理的本機環境。' }
        $bridgeArgs = '-m assistant.iis_bridge --runtime "' + $runtime + '"'
        Start-Process -FilePath $python -ArgumentList $bridgeArgs -WorkingDirectory $assistantRoot -WindowStyle Hidden
        $deadline = (Get-Date).AddSeconds(20)
        do {
            if (Test-Bridge) { break }
            Start-Sleep -Milliseconds 350
        } while ((Get-Date) -lt $deadline)
        if (-not (Test-Bridge)) { throw '本機助理尚未啟動，請檢查 F 槽執行環境。' }
    }
    if ($BridgeOnly) { return }
    $url = "http://127.0.0.1:$Port/#key=$siteKey"
    Start-Process $url
}
catch {
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show($_.Exception.Message,'個人 AI 助理') | Out-Null
    exit 1
}
