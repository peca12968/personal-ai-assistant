function Get-AssistantIisPaths {
    param([string]$RuntimePath, [string]$PublishPath, [switch]$UseLegacyRuntime)

    $defaultRuntime = Join-Path $PSScriptRoot 'runtime'
    $defaultPublish = Join-Path $PSScriptRoot 'deploy'
    $legacy = Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'personal-ai-assistant-web'
    $legacyRuntime = Join-Path $legacy 'runtime'
    if (-not $PublishPath) { $PublishPath = $defaultPublish }
    $PublishPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PublishPath)
    if (-not $RuntimePath) {
        $settingsFile = Join-Path $PublishPath 'appsettings.Local.json'
        if (Test-Path -LiteralPath $settingsFile -PathType Leaf) {
            $settings = Get-Content -LiteralPath $settingsFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($settings.RuntimePath) {
                $RuntimePath = $settings.RuntimePath
                if (-not [IO.Path]::IsPathRooted($RuntimePath)) {
                    $RuntimePath = Join-Path $PublishPath $RuntimePath
                }
            }
        }
    }
    $configuredRuntime = [bool]$RuntimePath
    if (-not $configuredRuntime) {
        $RuntimePath = $defaultRuntime
        if ($UseLegacyRuntime -and
            -not (Test-Path -LiteralPath (Join-Path $defaultRuntime 'site.key') -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $legacyRuntime 'site.key') -PathType Leaf)) {
            $RuntimePath = $legacyRuntime
        }
    }
    [pscustomobject]@{
        Runtime = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RuntimePath)
        RuntimeConfigured = $configuredRuntime
        Publish = $PublishPath
        ProjectRuntime = $defaultRuntime
        LegacyRuntime = $legacyRuntime
        LegacyPublish = Join-Path $legacy 'deploy'
    }
}

function Assert-AssistantRuntimeAcl([string]$Path, [string[]]$AllowedSids, [switch]$Directory) {
    $acl = Get-Acl -LiteralPath $Path
    $allow = $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]) |
        Where-Object AccessControlType -eq 'Allow' | ForEach-Object { $_.IdentityReference.Value }
    if (($Directory -and -not $acl.AreAccessRulesProtected) -or
        ($allow | Where-Object { $_ -notin $AllowedSids }) -or
        ($AllowedSids | Where-Object { $_ -notin $allow })) {
        throw '桌面連線目的地未保存預期的 Windows 存取限制。請指定 Windows NTFS 上的專用資料夾。'
    }
}

function Lock-AssistantDesktopRuntime([string]$Directory) {
    $lock = [IO.File]::Open((Join-Path $Directory 'bridge.lock'), 'OpenOrCreate', 'ReadWrite', 'ReadWrite')
    try {
        $lock.Lock(0, 1)
        return $lock
    } catch {
        $lock.Dispose()
        throw '桌面橋接仍在使用連線資料。請在重新登入 Windows 後、開啟桌面捷徑前再合併。'
    }
}

function Copy-AssistantDesktopKey([string]$Source, [string]$Destination) {
    $savedKey = [IO.File]::ReadAllText($Source).Trim()
    if ($savedKey -notmatch '^[a-zA-Z0-9_-]{40,}$') { throw '原桌面連線金鑰無效。' }
    if (Test-Path -LiteralPath $Destination) {
        if ([IO.File]::ReadAllText($Destination).Trim() -cne $savedKey) {
            throw '主專案已有不同的桌面連線金鑰。請保留兩份設定以供核對。'
        }
    } else {
        $keyBytes = [IO.File]::ReadAllBytes($Source)
        $keyFile = [IO.File]::Open($Destination, 'CreateNew', 'Write', 'None')
        try { $keyFile.Write($keyBytes, 0, $keyBytes.Length) } finally { $keyFile.Dispose() }
    }
    return $savedKey
}
