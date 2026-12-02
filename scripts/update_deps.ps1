# ============================================================
# Install / update KreuzbergParser dependencies on Windows
# without mixing incompatible stacks (paddlepaddle, leftover PyTorch,
# multiple OpenCV providers, Linux-only nvidia-* wheels).
#
# Resolves a Windows lockfile in a temp directory from requirements.in
# via `uv pip compile` + `uv pip sync` so all direct, transitive, and
# CUDA 13 / cuDNN 9 (`nvidia-*`) dependencies are upgraded cleanly and
# stale/orphan wheels are removed.
#
# Do NOT use `uv pip sync requirements.txt` on Windows — requirements.txt
# is generated for Linux and includes Linux-only wheels (e.g. nvidia-cufile).
#
# Usage:
#   .\scripts\update_deps.ps1                 # compile + sync/upgrade .venv
#   .\scripts\update_deps.ps1 -Sync           # same (explicit alias)
#   .\scripts\update_deps.ps1 -Check          # conflict + update check (read-only)
#   .\scripts\update_deps.ps1 -DryRun         # show planned changes without editing .venv
#   .\scripts\update_deps.ps1 -NoUpgrade      # preserve compatible installed versions
#   .\scripts\update_deps.ps1 -UpdateLock     # also regenerate Linux requirements.txt
#   .\scripts\update_deps.ps1 -IncludeBuild   # ensure pynsist is installed & upgraded
#   .\scripts\update_deps.ps1 -Python 3.12
#
# Exit codes (-Check):
#   0 = OK (no conflicts; environment up to date)
#   1 = dependency conflicts or error
#   2 = updates available
#
# See docs/DEPENDENCY_CONFLICTS.md
# ============================================================

param(
    [string]$Python = "3.12",

    [switch]$Sync,
    [switch]$Check,
    [switch]$DryRun,
    [switch]$NoUpgrade,
    [switch]$UpdateLock,
    [switch]$IncludeBuild,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

# Hardlinks from uv cache fail in cloud-synced folders on Windows (os error 396).
if (-not $env:UV_LINK_MODE) {
    $env:UV_LINK_MODE = "copy"
}

if ($Help) {
    Get-Help $MyInvocation.MyCommand.Path -Full
    exit 0
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $ScriptDir
Set-Location $Root

$InFile = Join-Path $Root "requirements.in"
$LinuxLockFile = Join-Path $Root "requirements.txt"
$PythonExe = Join-Path $Root ".venv\Scripts\python.exe"

$ForbiddenPackages = @(
    "paddleocr",
    "paddlex",
    "paddlepaddle",
    "paddlepaddle-gpu",
    "easyocr",
    # TrOCR was removed: the PyTorch stack would bloat the installer (~3.5 GB).
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
    "transformers",
    "tokenizers",
    "safetensors",
    "huggingface-hub",
    "nvidia-cufile",
    "nvidia-cufile-cu12",
    "nvidia-cufile-cu13"
)

$BaseCompanionTools = @("pynsist", "pytest", "pip", "setuptools", "wheel")

function Write-Step([string]$Message) {
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Die([string]$Message) {
    Write-Host "error: $Message" -ForegroundColor Red
    exit 1
}

function Require-Uv {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Die "uv not found. Install: https://docs.astral.sh/uv/"
    }
}

function Write-Utf8NoBom([string]$Path, [string[]]$Lines) {
    $enc = New-Object System.Text.UTF8Encoding($false)
    if ($null -eq $Lines) {
        $Lines = @()
    }
    [System.IO.File]::WriteAllLines($Path, $Lines, $enc)
}

function Invoke-UvCapture([string[]]$Arguments) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $raw = & uv @Arguments 2>&1
        $rc = $LASTEXITCODE
        $lines = @()
        if ($null -ne $raw) {
            $lines = @($raw | ForEach-Object { $_.ToString() })
        }
        return @{
            ExitCode = $rc
            Output   = $lines
        }
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Ensure-Venv {
    if (Test-Path $PythonExe) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $ver = & $PythonExe -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
            $rc = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($rc -ne 0) {
            Die "failed to query .venv Python version"
        }
        $ver = $ver.Trim()
        if ($ver -ne $Python) {
            Write-Host "WARN: .venv is Python $ver; preferred is $Python" -ForegroundColor Yellow
            Write-Host "      Recreate with: uv venv .venv --python $Python" -ForegroundColor Yellow
        } else {
            Write-Step "Using interpreter $PythonExe ($ver)"
        }
        return
    }

    Write-Step "Creating .venv with Python $Python"
    $res = Invoke-UvCapture @("venv", ".venv", "--python", $Python)
    if ($res.ExitCode -ne 0 -or -not (Test-Path $PythonExe)) {
        if ($res.Output.Count -gt 0) {
            $res.Output | ForEach-Object { Write-Host $_ }
        }
        Die "failed to create .venv with Python $Python"
    }
}

function Invoke-ConflictCheck {
    <#
    .SYNOPSIS
      Runs the conflict checker on the host; returns only an int exit code.
    #>
    Write-Step "Checking dependency conflicts"
    $checker = Join-Path $ScriptDir "check_dep_conflicts.py"
    if (-not (Test-Path $checker)) {
        Die "missing conflict checker: $checker"
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        # Start-Process avoids mixing native stdout with PowerShell's output stream.
        $p = Start-Process -FilePath $PythonExe `
            -ArgumentList @($checker, $PythonExe) `
            -WorkingDirectory $Root `
            -Wait -PassThru -NoNewWindow
        return ,[int]$p.ExitCode
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Get-PackageKey([string]$Name) {
    return ($Name.ToLower() -replace '[-_.]+', '-')
}

function Get-InstalledPackages([string]$PyExe) {
    $pkgs = @{}
    if (-not (Test-Path $PyExe)) {
        return $pkgs
    }
    $res = Invoke-UvCapture @("pip", "freeze", "--python", $PyExe)
    if ($res.ExitCode -ne 0) {
        $res.Output | ForEach-Object { Write-Host $_ }
        Die "failed to query installed packages via uv pip freeze"
    }
    foreach ($line in $res.Output) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#")) {
            continue
        }
        if ($trimmed -match '^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)') {
            $pkgs[(Get-PackageKey $Matches[1])] = $Matches[2].Trim()
        } elseif ($trimmed -match '^([A-Za-z0-9][A-Za-z0-9._-]*)\s*@\s*(.+)$') {
            $pkgs[(Get-PackageKey $Matches[1])] = "@ " + $Matches[2].Trim()
        }
    }
    return $pkgs
}

function Get-CompiledPackages([string]$LockFile) {
    $pkgs = @{}
    if (-not (Test-Path $LockFile)) {
        return $pkgs
    }
    foreach ($raw in (Get-Content -Path $LockFile -Encoding UTF8)) {
        $line = $raw.Trim()
        if (-not $line -or $line.StartsWith("#") -or $line.StartsWith("--")) {
            continue
        }
        if ($line -match '^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^\s;]+)') {
            $pkgs[(Get-PackageKey $Matches[1])] = $Matches[2].Trim()
        } elseif ($line -match '^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*@\s*([^\s;]+)') {
            $pkgs[(Get-PackageKey $Matches[1])] = "@ " + $Matches[2].Trim()
        }
    }
    return $pkgs
}

function Show-PackageDiff(
    [hashtable]$Before,
    [hashtable]$After,
    [string]$Heading,
    [string[]]$IgnoreRemoved = @()
) {
    $ignoreSet = @{}
    foreach ($item in $IgnoreRemoved) {
        $ignoreSet[(Get-PackageKey $item)] = $true
    }

    $changed = New-Object System.Collections.Generic.List[string]
    $added = New-Object System.Collections.Generic.List[string]
    $removed = New-Object System.Collections.Generic.List[string]

    foreach ($k in ($After.Keys | Sort-Object)) {
        if ($Before.ContainsKey($k)) {
            if ($Before[$k] -ne $After[$k]) {
                $changed.Add($k)
            }
        } else {
            $added.Add($k)
        }
    }
    foreach ($k in ($Before.Keys | Sort-Object)) {
        if (-not $After.ContainsKey($k) -and -not $ignoreSet.ContainsKey($k)) {
            $removed.Add($k)
        }
    }

    Write-Step $Heading
    if ($changed.Count -eq 0 -and $added.Count -eq 0 -and $removed.Count -eq 0) {
        Write-Host "  No package changes" -ForegroundColor Gray
        return $false
    }

    foreach ($k in $changed) {
        Write-Host ("  ~ {0}: {1} -> {2}" -f $k, $Before[$k], $After[$k]) -ForegroundColor Cyan
    }
    foreach ($k in $added) {
        Write-Host ("  + {0}=={1}" -f $k, $After[$k]) -ForegroundColor Green
    }
    foreach ($k in $removed) {
        Write-Host ("  - {0}=={1}" -f $k, $Before[$k]) -ForegroundColor Yellow
    }
    return $true
}

function Write-ExcludesFile([string]$Path) {
    # RapidOCR declares opencv-python; requirements.in selects opencv-python-headless
    # as the sole cv2 provider, so GUI/contrib wheels must be excluded from resolution.
    Write-Utf8NoBom -Path $Path -Lines @(
        "opencv-python",
        "opencv-contrib-python",
        "opencv-contrib-python-headless"
    )
}

function Invoke-CompileLock(
    [string]$OutLock,
    [string]$ExcludesPath,
    [string[]]$TargetArgs,
    [switch]$NoUp,
    [hashtable]$SeedPins = @{},
    [string]$CustomCmd = ""
) {
    $excludeKeys = @{
        "opencv-python"                  = $true
        "opencv-contrib-python"          = $true
        "opencv-contrib-python-headless" = $true
    }
    $forbiddenSet = @{}
    foreach ($f in $ForbiddenPackages) {
        $forbiddenSet[(Get-PackageKey $f)] = $true
    }

    if ($NoUp -and $SeedPins.Count -gt 0) {
        $seedLines = New-Object System.Collections.Generic.List[string]
        foreach ($k in ($SeedPins.Keys | Sort-Object)) {
            $v = [string]$SeedPins[$k]
            if ($forbiddenSet.ContainsKey($k) -or $excludeKeys.ContainsKey($k)) {
                continue
            }
            if (-not $v -or $v.StartsWith("@ ")) {
                continue
            }
            $seedLines.Add(("{0}=={1}" -f $k, $v))
        }
        Write-Utf8NoBom -Path $OutLock -Lines $seedLines.ToArray()
    } elseif (Test-Path $OutLock) {
        Remove-Item -LiteralPath $OutLock -Force -ErrorAction SilentlyContinue
    }

    $uvArgs = @(
        "pip", "compile", $InFile,
        "--output-file", $OutLock,
        "--excludes", $ExcludesPath,
        "--no-strip-extras",
        "--annotation-style", "split",
        "--quiet"
    ) + $TargetArgs

    if ($CustomCmd) {
        $uvArgs += @("--custom-compile-command", $CustomCmd)
    }
    if (-not $NoUp) {
        $uvArgs += @("--upgrade", "--refresh")
    }

    $res = Invoke-UvCapture $uvArgs
    if ($res.ExitCode -ne 0) {
        if ($res.Output.Count -gt 0) {
            $res.Output | ForEach-Object { Write-Host $_ }
        }
        Die "failed to resolve dependencies from requirements.in"
    }
}

function Get-ToolingClosure([string]$PyExe, [string[]]$Tools) {
    $closure = @{}
    foreach ($t in $Tools) {
        $closure[(Get-PackageKey $t)] = $true
    }
    if ($Tools.Count -eq 0 -or -not (Test-Path $PyExe)) {
        return @($closure.Keys)
    }
    $treeArgs = @("pip", "tree", "--python", $PyExe)
    foreach ($t in $Tools) {
        $treeArgs += @("--package", $t)
    }
    $res = Invoke-UvCapture $treeArgs
    if ($res.ExitCode -eq 0) {
        foreach ($line in $res.Output) {
            if ($line -match '([A-Za-z0-9][A-Za-z0-9._-]*)\s+v\d') {
                $closure[(Get-PackageKey $Matches[1])] = $true
            }
        }
    }
    return @($closure.Keys)
}

function Get-OutdatedPackages([string]$PyExe) {
    if (-not (Test-Path $PyExe)) {
        return $null
    }
    $res = Invoke-UvCapture @("pip", "list", "--outdated", "--python", $PyExe, "--format", "json")
    if ($res.ExitCode -ne 0) {
        return $null
    }
    $jsonText = ($res.Output -join "`n").Trim()
    if (-not $jsonText) {
        return ,@()
    }
    try {
        $parsed = $jsonText | ConvertFrom-Json
        if ($null -eq $parsed) {
            return ,@()
        }
        return ,@($parsed)
    } catch {
        return $null
    }
}

function Show-OutdatedSummary([string]$PyExe) {
    Write-Step "Checking remaining outdated packages"
    $outdated = Get-OutdatedPackages $PyExe
    if ($null -eq $outdated) {
        Write-Host "  Skipped (offline or index unavailable)" -ForegroundColor Gray
        return
    }
    if ($outdated.Count -eq 0) {
        Write-Host "  All installed packages are at latest PyPI versions" -ForegroundColor Gray
        return
    }
    $cappedNotes = @()
    foreach ($pkg in $outdated) {
        $name = [string]$pkg.name
        $key = Get-PackageKey $name
        Write-Host ("  ! {0}: {1} (latest {2})" -f $name, $pkg.version, $pkg.latest_version) -ForegroundColor Yellow
        if ($key -eq "opencv-python-headless") {
            $cappedNotes += "opencv-python-headless is capped at <5 in requirements.in"
        } elseif ($key -eq "flet" -or $key -eq "flet-desktop") {
            $cappedNotes += "$key is capped at <2 in requirements.in"
        }
    }
    foreach ($note in ($cappedNotes | Sort-Object -Unique)) {
        Write-Host "    note: $note" -ForegroundColor Gray
    }
}

function Get-CompanionTools([hashtable]$Installed) {
    $tools = New-Object System.Collections.Generic.List[string]
    foreach ($name in $BaseCompanionTools) {
        $key = Get-PackageKey $name
        if ($Installed.ContainsKey($key) -or ($IncludeBuild -and $key -eq "pynsist")) {
            if (-not $tools.Contains($name)) {
                $tools.Add($name)
            }
        }
    }
    if ($Installed.ContainsKey("uv")) {
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
        $venvRoot = (Join-Path $Root ".venv").ToLower()
        $uvSource = if ($uvCmd -and $uvCmd.Source) { $uvCmd.Source.ToLower() } else { "" }
        if ($uvSource -and -not $uvSource.StartsWith($venvRoot)) {
            $tools.Add("uv")
        }
    }
    return ,$tools.ToArray()
}

function Remove-ForbiddenPackages([hashtable]$Installed) {
    $present = @($ForbiddenPackages | Where-Object { $Installed.ContainsKey((Get-PackageKey $_)) })
    if ($present.Count -eq 0) {
        return
    }
    Write-Step "Removing forbidden / Linux-only packages"
    Write-Host ("  Uninstalling: {0}" -f ($present -join " ")) -ForegroundColor Yellow
    $res = Invoke-UvCapture (@("pip", "uninstall") + $present + @("--python", $PythonExe))
    if ($res.ExitCode -ne 0) {
        $res.Output | ForEach-Object { Write-Host $_ }
        Die "failed to uninstall forbidden packages"
    }
}

function Repair-OpenCvIfNeeded([string]$PinVersion) {
    $cv2Dir = Join-Path $Root ".venv\Lib\site-packages\cv2"
    $hasInit = Test-Path (Join-Path $cv2Dir "__init__.py")

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $probeOut = & $PythonExe -c "import cv2; assert hasattr(cv2, 'imread'), 'cv2 is broken'; print('OpenCV', cv2.__version__)" 2>&1
        $probeRc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }

    if ($hasInit -and $probeRc -eq 0) {
        Write-Step ("OpenCV OK: {0}" -f (($probeOut | Select-Object -Last 1).ToString().Trim()))
        return
    }

    Write-Step "Repairing OpenCV (opencv-python-headless)"
    $opencvExtras = @(
        "opencv-python",
        "opencv-contrib-python",
        "opencv-contrib-python-headless"
    )
    Invoke-UvCapture (@("pip", "uninstall") + $opencvExtras + @("--python", $PythonExe)) | Out-Null

    if ((Test-Path $cv2Dir) -and -not (Test-Path (Join-Path $cv2Dir "__init__.py"))) {
        Write-Host "  Removing broken leftover cv2/ (namespace stubs)" -ForegroundColor Yellow
        Remove-Item -Recurse -Force $cv2Dir
    }

    if ($PinVersion) {
        $spec = "opencv-python-headless==$PinVersion"
        $installArgs = @("pip", "install", "--reinstall", "--no-deps", $spec, "--python", $PythonExe)
    } else {
        $spec = "opencv-python-headless>=4.8,<5"
        $installArgs = @("pip", "install", "--reinstall", $spec, "--python", $PythonExe)
        if (-not $NoUpgrade) {
            $installArgs += "--upgrade"
        }
    }
    $res = Invoke-UvCapture $installArgs
    if ($res.ExitCode -ne 0) {
        $res.Output | ForEach-Object { Write-Host $_ }
        Die "failed to reinstall $spec"
    }

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $probeOut = & $PythonExe -c "import cv2; assert hasattr(cv2, 'imread'), 'cv2 is broken'; print('OpenCV', cv2.__version__)" 2>&1
        $probeRc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($probeRc -ne 0) {
        $probeOut | ForEach-Object { Write-Host $_ }
        Die "opencv-python-headless installed but import cv2 is unusable"
    }
    Write-Step ("OpenCV repaired: {0}" -f (($probeOut | Select-Object -Last 1).ToString().Trim()))
}

# --- main ----------------------------------------------------------------
Require-Uv

if (-not (Test-Path $InFile)) {
    Die "missing input file: $InFile"
}

if ($Check -and $DryRun) {
    Die "-Check and -DryRun are mutually exclusive"
}

Ensure-Venv

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("update_deps_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ExcludesFile = Join-Path $TmpDir "excludes.txt"
    $WinLock = Join-Path $TmpDir "requirements.win.txt"
    Write-ExcludesFile $ExcludesFile

    $Before = Get-InstalledPackages $PythonExe
    $ToolingToKeep = Get-CompanionTools $Before
    $ToolingKeys = @{}
    foreach ($t in $ToolingToKeep) {
        $ToolingKeys[(Get-PackageKey $t)] = $true
    }

    if ($Check) {
        $conflictRc = Invoke-ConflictCheck

        Write-Step "Resolving latest Windows dependencies from requirements.in"
        Invoke-CompileLock `
            -OutLock $WinLock `
            -ExcludesPath $ExcludesFile `
            -TargetArgs @("--python", $PythonExe)

        $Resolved = Get-CompiledPackages $WinLock
        $ToolingClosure = Get-ToolingClosure $PythonExe $ToolingToKeep

        $hasDrift = Show-PackageDiff `
            -Before $Before `
            -After $Resolved `
            -Heading "Runtime dependency drift vs latest Windows resolution" `
            -IgnoreRemoved $ToolingClosure

        $outdated = Get-OutdatedPackages $PythonExe
        $toolOutdated = @()
        if ($null -ne $outdated) {
            $closureSet = @{}
            foreach ($tk in $ToolingClosure) {
                $closureSet[$tk] = $true
            }
            $toolOutdated = @($outdated | Where-Object {
                $k = Get-PackageKey $_.name
                $closureSet.ContainsKey($k) -and -not $Resolved.ContainsKey($k)
            })
        }
        if ($toolOutdated.Count -gt 0) {
            Write-Step "Outdated companion/tooling packages"
            foreach ($pkg in $toolOutdated) {
                Write-Host ("  ~ {0}: {1} -> {2}" -f $pkg.name, $pkg.version, $pkg.latest_version) -ForegroundColor Cyan
            }
            $hasDrift = $true
        }

        if ($conflictRc -ne 0) {
            Write-Host "==> Check FAILED (dependency conflicts)" -ForegroundColor Red
            Write-Host "    See docs/DEPENDENCY_CONFLICTS.md" -ForegroundColor Yellow
            exit 1
        }
        if ($hasDrift) {
            Write-Host "==> Check: updates available (run .\scripts\update_deps.ps1 -Sync to update)" -ForegroundColor Yellow
            exit 2
        }
        Write-Host "==> Check OK (no conflicts; environment up to date)" -ForegroundColor Green
        exit 0
    }

    if ($DryRun) {
        Write-Step "Resolving Windows dependencies (dry run)"
        Invoke-CompileLock `
            -OutLock $WinLock `
            -ExcludesPath $ExcludesFile `
            -TargetArgs @("--python", $PythonExe) `
            -NoUp:$NoUpgrade `
            -SeedPins $Before

        $Resolved = Get-CompiledPackages $WinLock
        $ToolingClosure = Get-ToolingClosure $PythonExe $ToolingToKeep

        Show-PackageDiff `
            -Before $Before `
            -After $Resolved `
            -Heading "Planned runtime package changes (.venv untouched)" `
            -IgnoreRemoved $ToolingClosure | Out-Null

        if ($ToolingToKeep.Count -gt 0) {
            $modeLabel = if ($NoUpgrade) { "preserve" } else { "preserve & upgrade" }
            Write-Host ("  Companion tools ({0}): {1}" -f $modeLabel, ($ToolingToKeep -join ", ")) -ForegroundColor Gray
        }

        if ($UpdateLock) {
            $LinuxTemp = Join-Path $TmpDir "requirements.linux.txt"
            $CurrentLinux = Get-CompiledPackages $LinuxLockFile
            Write-Step "Resolving Linux lockfile preview (requirements.txt)"
            Invoke-CompileLock `
                -OutLock $LinuxTemp `
                -ExcludesPath $ExcludesFile `
                -TargetArgs @("--python-version", $Python, "--python-platform", "x86_64-unknown-linux-gnu") `
                -NoUp:$NoUpgrade `
                -SeedPins $CurrentLinux `
                -CustomCmd "./scripts/update_deps.sh"
            $ResolvedLinux = Get-CompiledPackages $LinuxTemp
            Show-PackageDiff `
                -Before $CurrentLinux `
                -After $ResolvedLinux `
                -Heading "Planned requirements.txt changes (dry run)" | Out-Null
        }

        Show-OutdatedSummary $PythonExe
        Write-Host "==> Dry run complete (no changes written)" -ForegroundColor Green
        exit 0
    }

    # --- Sync / Upgrade mode ---------------------------------------------
    $UpgradeArgs = @()
    if (-not $NoUpgrade) {
        $UpgradeArgs += @("--upgrade", "--refresh")
    }

    Write-Step "Resolving Windows dependencies from requirements.in"
    Invoke-CompileLock `
        -OutLock $WinLock `
        -ExcludesPath $ExcludesFile `
        -TargetArgs @("--python", $PythonExe) `
        -NoUp:$NoUpgrade `
        -SeedPins $Before

    $Resolved = Get-CompiledPackages $WinLock

    Write-Step "Syncing .venv with resolved Windows dependencies"
    $syncArgs = @("pip", "sync", $WinLock, "--python", $PythonExe)
    if (-not $NoUpgrade) {
        $syncArgs += "--refresh"
    }
    $syncRes = Invoke-UvCapture $syncArgs
    if ($syncRes.ExitCode -ne 0) {
        if ($syncRes.Output.Count -gt 0) {
            $syncRes.Output | ForEach-Object { Write-Host $_ }
        }
        Die "failed to sync .venv from compiled Windows lockfile"
    }

    $PostSync = Get-InstalledPackages $PythonExe
    Remove-ForbiddenPackages $PostSync

    $cv2Pin = if ($Resolved.ContainsKey("opencv-python-headless")) { $Resolved["opencv-python-headless"] } else { "" }
    Repair-OpenCvIfNeeded $cv2Pin

    if ($ToolingToKeep.Count -gt 0) {
        Write-Step ("Restoring / updating companion tools: {0}" -f ($ToolingToKeep -join " "))
        $toolArgs = @("pip", "install", "--python", $PythonExe, "-c", $WinLock) + $UpgradeArgs + $ToolingToKeep
        $toolRes = Invoke-UvCapture $toolArgs
        if ($toolRes.ExitCode -ne 0) {
            Write-Host "  Batch companion install hit a constraint; retrying individually..." -ForegroundColor Yellow
            foreach ($tool in $ToolingToKeep) {
                $oneArgs = @("pip", "install", "--python", $PythonExe, "-c", $WinLock) + $UpgradeArgs + @($tool)
                $oneRes = Invoke-UvCapture $oneArgs
                if ($oneRes.ExitCode -ne 0) {
                    Write-Host ("  WARN: could not install/upgrade '{0}' under current app constraints" -f $tool) -ForegroundColor Yellow
                }
            }
        }
    }

    $After = Get-InstalledPackages $PythonExe

    # Invalidate cached Flet client zip if flet-desktop changed or lacks a matching version stamp.
    $oldFlet = if ($Before.ContainsKey("flet-desktop")) { $Before["flet-desktop"] } else { "" }
    $newFlet = if ($After.ContainsKey("flet-desktop")) { $After["flet-desktop"] } else { "" }
    $fletAppDir = Join-Path $Root ".venv\Lib\site-packages\flet_desktop\app"
    $fletZip = Join-Path $fletAppDir "flet-windows.zip"
    $fletZipStamp = Join-Path $fletAppDir "flet-windows.zip.version"
    if (Test-Path $fletZip) {
        $stampVal = if (Test-Path $fletZipStamp) { (Get-Content -Raw -Path $fletZipStamp).Trim() } else { "" }
        if (($oldFlet -ne $newFlet) -or ($stampVal -ne $newFlet)) {
            Write-Step "Clearing stale cached flet-windows.zip (flet-desktop $oldFlet -> $newFlet)"
            Remove-Item -LiteralPath $fletZip -Force -ErrorAction SilentlyContinue
            if (Test-Path $fletZipStamp) {
                Remove-Item -LiteralPath $fletZipStamp -Force -ErrorAction SilentlyContinue
            }
        }
    }

    if ($UpdateLock) {
        Write-Step "Updating Linux lockfile (requirements.txt)"
        $CurrentLinux = Get-CompiledPackages $LinuxLockFile
        $LinuxTemp = Join-Path $TmpDir "requirements.linux.txt"
        Invoke-CompileLock `
            -OutLock $LinuxTemp `
            -ExcludesPath $ExcludesFile `
            -TargetArgs @("--python-version", $Python, "--python-platform", "x86_64-unknown-linux-gnu") `
            -NoUp:$NoUpgrade `
            -SeedPins $CurrentLinux `
            -CustomCmd "./scripts/update_deps.sh"
        $ResolvedLinux = Get-CompiledPackages $LinuxTemp
        Show-PackageDiff `
            -Before $CurrentLinux `
            -After $ResolvedLinux `
            -Heading "requirements.txt changes" | Out-Null
        Copy-Item -LiteralPath $LinuxTemp -Destination $LinuxLockFile -Force
    }

    $rc = Invoke-ConflictCheck
    if ($rc -ne 0) {
        Write-Host "==> Install finished but conflict check FAILED" -ForegroundColor Red
        Write-Host "    See docs/DEPENDENCY_CONFLICTS.md" -ForegroundColor Yellow
        exit 1
    }

    Show-PackageDiff -Before $Before -After $After -Heading "Installed package changes" | Out-Null
    Show-OutdatedSummary $PythonExe

    Write-Step "Done"
    Write-Host "    Source: $InFile"
    Write-Host "    Python: $PythonExe"
    Write-Host "    Run:    .\.venv\Scripts\python.exe main.py"
    if ($Sync) {
        Write-Host "    (-Sync acknowledged; Windows resolves and syncs from requirements.in)" -ForegroundColor Gray
    }
} finally {
    if ($TmpDir -and (Test-Path $TmpDir)) {
        Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
