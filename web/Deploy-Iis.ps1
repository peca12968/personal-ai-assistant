param(
    [string]$OwnerAccount = [Security.Principal.WindowsIdentity]::GetCurrent().Name,
    [ValidateRange(1, 65535)][int]$Port = 18765,
    [string]$RuntimePath,
    [string]$PublishPath,
    [switch]$ConsolidateRuntime
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'IisPaths.ps1')
$paths = Get-AssistantIisPaths -RuntimePath $RuntimePath -PublishPath $PublishPath -UseLegacyRuntime
if ($ConsolidateRuntime -and $PublishPath) {
    throw '請先將 IIS 站台切換到主專案的預設發佈資料夾，再合併桌面連線。'
}
$runtime = if ($ConsolidateRuntime -and -not $RuntimePath) { $paths.ProjectRuntime } else { $paths.Runtime }
if ($ConsolidateRuntime -and $runtime -eq $paths.LegacyRuntime) {
    throw '桌面連線的目的地必須與舊站台的連線資料夾不同。'
}
$deploy = $paths.Publish
$site = 'PersonalAiAssistantWeb'
$appcmd = Join-Path $env:windir 'System32/inetsrv/appcmd.exe'
$binding = 'http/127.0.0.1:{0}:' -f $Port
$url = "http://127.0.0.1:$Port"
$key = Join-Path $runtime 'site.key'
$owner = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()

function Invoke-AppCmd([string[]]$Arguments) {
    $result = & $appcmd @Arguments 2>&1
    if ($LASTEXITCODE) { throw ('IIS {0} 結束碼 {1}。{2}' -f ($Arguments -join ' '), $LASTEXITCODE, ($result -join [Environment]::NewLine)) }
    $result
}

function Test-DesktopConnection {
    try {
        $siteKey = (Get-Content -LiteralPath $key -Raw -Encoding UTF8).Trim()
        if ($siteKey -notmatch '^[a-zA-Z0-9_-]{40,}$') { return $false }
        $status = Invoke-RestMethod -Uri "$url/api/status?power=1" -Headers @{Authorization="Bearer $siteKey"} -TimeoutSec 5
        return $status.mode -in @('off','chat','training','stopping')
    } catch { return $false }
}

function Invoke-DeploymentRequest([string]$Uri) {
    $startup = [Diagnostics.Stopwatch]::StartNew()
    while ($true) {
        try {
            return Invoke-WebRequest -Uri $Uri -UseBasicParsing -TimeoutSec 5
        } catch {
            # In-process ASP.NET Core can return 503 while IIS recycles the old worker.
            if ([int]$_.Exception.Response.StatusCode -ne 503 -or $startup.Elapsed.TotalSeconds -ge 25) {
                throw
            }
            Start-Sleep -Milliseconds 500
        }
    }
}

if (-not $owner.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw '設定 IIS 站台需要使用 Windows 系統管理員執行。'
}
$moved = $false
$desktopWasConnected = $false
$movingRuntime = $false
$runtimeSettingsWritten = $false
$runtimePoolStopped = $false
$locks = @()
try {
    if (-not (Test-Path -LiteralPath (Join-Path $deploy 'PersonalAssistant.Web.dll'))) {
        throw "請先把 ASP.NET Core 專案發佈到 $deploy。"
    }
    if (-not (Test-Path -LiteralPath $appcmd)) { throw '找不到 IIS 的 appcmd。' }
    if ((Invoke-AppCmd @('list','module','/text:name')) -notcontains 'AspNetCoreModuleV2') {
        throw 'IIS 尚未註冊 ASP.NET Core Hosting Bundle 模組。'
    }
    $known = (Invoke-AppCmd @('list','site','/text:name')) -contains $site
    if ($known) {
        $currentRoot = Invoke-AppCmd @('list','vdir',"$site/",'/text:physicalPath')
        $currentPath = [IO.Path]::GetFullPath([Environment]::ExpandEnvironmentVariables($currentRoot))
        $changeRoot = $currentPath.TrimEnd('\','/') -ne $deploy.TrimEnd('\','/')
        $legacyRoot = $currentPath.TrimEnd('\','/') -eq $paths.LegacyPublish
        $currentBindings = Invoke-AppCmd @('list','site',$site,'/text:bindings')
        if ($currentBindings -ne $binding -or ($changeRoot -and -not $PublishPath -and -not $legacyRoot)) {
            throw '已有同名 IIS 站台，繫結不同或尚未指定新版發佈路徑。'
        }
        $currentSettingsFile = Join-Path $currentPath 'appsettings.Local.json'
        $currentRuntime = if (Test-Path -LiteralPath $currentSettingsFile -PathType Leaf) {
            (Get-Content -LiteralPath $currentSettingsFile -Raw -Encoding UTF8 | ConvertFrom-Json).RuntimePath
        }
        if (-not $currentRuntime) {
            $currentSettingsFile = Join-Path $currentPath 'appsettings.json'
            $currentRuntime = (Get-Content -LiteralPath $currentSettingsFile -Raw -Encoding UTF8 | ConvertFrom-Json).RuntimePath
        }
        if (-not $currentRuntime) { $currentRuntime = 'runtime' }
        if (-not [IO.Path]::IsPathRooted($currentRuntime)) {
            $currentRuntime = Join-Path $currentPath $currentRuntime
        }
        $currentRuntime = [IO.Path]::GetFullPath($currentRuntime)
        $movingRuntime = $ConsolidateRuntime -and $currentRuntime -eq $paths.LegacyRuntime
        if ($movingRuntime -and $changeRoot) {
            throw '請先將 IIS 站台切換到主專案，再合併桌面連線資料。'
        }
        if ($currentRuntime -ne $runtime -and -not $movingRuntime) {
            throw '指定的連線資料夾和既有站台不同。請沿用原先的 RuntimePath。'
        }
        if ($changeRoot -and (Test-Path -LiteralPath $key -PathType Leaf)) {
            $desktopWasConnected = Test-DesktopConnection
        }
    }
    $used = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($used -and -not $known) { throw "連接埠 $Port 已被其他服務使用。" }

    if ($movingRuntime) {
        $locks += Lock-AssistantDesktopRuntime $currentRuntime
        New-Item -ItemType Directory -Path $runtime -Force | Out-Null
        $locks += Lock-AssistantDesktopRuntime $runtime
    }

    if ((Invoke-AppCmd @('list','apppool','/text:name')) -notcontains $site) {
        Invoke-AppCmd @('add','apppool',"/name:$site",'/managedRuntimeVersion:','/enable32BitAppOnWin64:false') | Out-Null
    }
    $principal = "IIS AppPool\$site"
    & icacls.exe $deploy /grant ('{0}:(OI)(CI)RX' -f $principal) | Out-Null
    if ($LASTEXITCODE) { throw '無法設定 IIS 站台權限。' }

    New-Item -ItemType Directory -Path $runtime -Force | Out-Null
    & icacls.exe $runtime /inheritance:r /grant:r ('{0}:(OI)(CI)F' -f $OwnerAccount) ('{0}:(OI)(CI)RX' -f $principal) '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' | Out-Null
    if ($LASTEXITCODE) { throw '無法設定本機連線資料的讀取權限。' }
    if ($movingRuntime) {
        $allowedSids = @($OwnerAccount, $principal) | ForEach-Object {
            ([Security.Principal.NTAccount]$_).Translate([Security.Principal.SecurityIdentifier]).Value
        }
        $allowedSids += 'S-1-5-18', 'S-1-5-32-544'
        Assert-AssistantRuntimeAcl $runtime $allowedSids -Directory
        if (Test-Path -LiteralPath $key -PathType Leaf) {
            Assert-AssistantRuntimeAcl $key $allowedSids
        }
        $savedKey = Copy-AssistantDesktopKey (Join-Path $currentRuntime 'site.key') $key
        Assert-AssistantRuntimeAcl $key $allowedSids
    } elseif (-not (Test-Path -LiteralPath $key)) {
        $bytes = New-Object byte[] 36
        $random = [Security.Cryptography.RandomNumberGenerator]::Create()
        try { $random.GetBytes($bytes) } finally { $random.Dispose() }
        [IO.File]::WriteAllText($key,[Convert]::ToBase64String($bytes).Replace('/','_').Replace('+','-'))
    }
    $settingsFile = Join-Path $deploy 'appsettings.Local.json'
    $settings = if (Test-Path -LiteralPath $settingsFile -PathType Leaf) {
        Get-Content -LiteralPath $settingsFile -Raw -Encoding UTF8 | ConvertFrom-Json
    } else { [pscustomobject]@{} }
    if (-not $settings.PSObject.Properties['RuntimePath']) {
        $settings | Add-Member -MemberType NoteProperty -Name RuntimePath -Value $runtime
    }
    $settings.RuntimePath = $runtime
    if ($movingRuntime) {
        $previousSettings = if (Test-Path -LiteralPath $settingsFile -PathType Leaf) {
            [IO.File]::ReadAllBytes($settingsFile)
        }
        $runtimePoolWasStarted = (Invoke-AppCmd @('list','apppool',$site,'/text:state')) -ne 'Stopped'
        if ($runtimePoolWasStarted) {
            Invoke-AppCmd @('stop','apppool',"/apppool.name:$site") | Out-Null
        }
        $runtimePoolStopped = $true
        $runtimeSettingsWritten = $true
    }
    $settings | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $settingsFile -Encoding UTF8
    if (-not $known) {
        Invoke-AppCmd @('add','site',"/name:$site","/bindings:$binding","/physicalPath:$deploy") | Out-Null
    } elseif ($changeRoot) {
        Invoke-AppCmd @('set','vdir',"$site/","/physicalPath:$deploy") | Out-Null
        $moved = $true
    }
    Invoke-AppCmd @('set','app',"$site/","/applicationPool:$site") | Out-Null
    if ($runtimePoolStopped) {
        Invoke-AppCmd @('start','apppool',"/apppool.name:$site") | Out-Null
        $runtimePoolStopped = $false
    }
    if ((Invoke-AppCmd @('list','site',$site,'/text:state')) -ne 'Started') {
        Invoke-AppCmd @('start','site',$site) | Out-Null
    }

    $page = Invoke-DeploymentRequest $url
    if ($page.StatusCode -ne 200 -or $page.Content -notmatch 'id="chat-power"' -or
        $page.Content -notmatch 'id="training-power"') {
        throw 'IIS 站台回覆與預期介面不符。'
    }
    $assets = [ordered]@{
        'index.html' = $page
        'chat.js' = Invoke-DeploymentRequest "$url/chat.js"
        'chat.css' = Invoke-DeploymentRequest "$url/chat.css"
    }
    foreach ($asset in $assets.GetEnumerator()) {
        $localFile = Join-Path (Join-Path $deploy 'wwwroot') $asset.Key
        $expected = (Get-FileHash -LiteralPath $localFile -Algorithm SHA256).Hash
        $stream = $asset.Value.RawContentStream
        $stream.Position = 0
        $actual = (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash
        if ($asset.Value.StatusCode -ne 200 -or $actual -ne $expected) {
            throw "IIS 回傳的 $($asset.Key) 與本次發佈包不一致。"
        }
    }
    if ($desktopWasConnected -and -not (Test-DesktopConnection)) {
        throw '新版站台無法讀取原桌面連線的 SQLite 運算狀態。'
    }
    if ($movingRuntime) {
        $connection = Invoke-RestMethod -Uri "$url/api/connect" -Method Post -ContentType 'application/json' `
            -Headers @{Authorization="Bearer $savedKey";Origin=$url} -Body '{}' -TimeoutSec 5
        if ($connection.connected -ne $true) { throw '新版站台無法使用原本的桌面連線授權。' }
    }
    @{status='ready';url=$url;site=$site;verified=$page.StatusCode} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runtime 'iis-deploy.json') -Encoding UTF8
}
catch {
    $failure = $_
    if ($moved) {
        Invoke-AppCmd @('set','vdir',"$site/","/physicalPath:$currentRoot") | Out-Null
    }
    if ($runtimeSettingsWritten) {
        if (-not $runtimePoolStopped) {
            Invoke-AppCmd @('stop','apppool',"/apppool.name:$site") | Out-Null
        }
        if ($null -ne $previousSettings) {
            [IO.File]::WriteAllBytes($settingsFile, [byte[]]$previousSettings)
        } elseif (Test-Path -LiteralPath $settingsFile -PathType Leaf) {
            Remove-Item -LiteralPath $settingsFile
        }
        if ($runtimePoolWasStarted) {
            Invoke-AppCmd @('start','apppool',"/apppool.name:$site") | Out-Null
        }
    }
    if (Test-Path -LiteralPath $runtime -PathType Container) {
        @{status='failed';error=$failure.Exception.Message} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runtime 'iis-deploy.json') -Encoding UTF8
    }
    throw $failure
}
finally {
    foreach ($lock in $locks) { $lock.Dispose() }
}
