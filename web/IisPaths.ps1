function Get-AssistantIisPaths {
    param([string]$RuntimePath, [string]$PublishPath)

    $defaultRuntime = Join-Path $PSScriptRoot 'runtime'
    $defaultPublish = Join-Path $PSScriptRoot 'deploy'
    $legacy = Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'personal-ai-assistant-web'
    $legacyRuntime = Join-Path $legacy 'runtime'
    if (-not $RuntimePath) {
        $RuntimePath = $defaultRuntime
        if (-not (Test-Path -LiteralPath (Join-Path $defaultRuntime 'site.key') -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $legacyRuntime 'site.key') -PathType Leaf)) {
            $RuntimePath = $legacyRuntime
        }
    }
    $RuntimePath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RuntimePath)
    if (-not $PublishPath) {
        $PublishPath = $defaultPublish
        if ($RuntimePath -eq $legacyRuntime) {
            $PublishPath = Join-Path $legacy 'deploy'
        }
    }
    [pscustomobject]@{
        Runtime = $RuntimePath
        Publish = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PublishPath)
    }
}
