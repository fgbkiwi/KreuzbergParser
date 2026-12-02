# ============================================================
# Build script: KreuzbergParser (Pynsist + NSIS) com version bump
# e publicacao da Release no GitHub.
#
# Prerequisitos:
#   uv / venv .venv (Python 3.12) com dependencias instaladas
#   .\scripts\update_deps.ps1 -Sync
#   uv pip install pynsist  (instalado automaticamente abaixo)
#   NSIS instalado (https://nsis.sourceforge.io)
#   GitHub CLI (gh) autenticado — so necessario se for publicar
#
# Uso:
#   .\build_kreuzberg_parser_pynsist.ps1                 # patch + publica Release
#   .\build_kreuzberg_parser_pynsist.ps1 minor           # minor + publica Release
#   .\build_kreuzberg_parser_pynsist.ps1 major           # major + publica Release
#   .\build_kreuzberg_parser_pynsist.ps1 -NoPublish      # so gera o .exe (sem Release)
#   .\build_kreuzberg_parser_pynsist.ps1 -NoBump         # build com versao atual (sem bump)
#   .\build_kreuzberg_parser_pynsist.ps1 -NoBump -NoPublish
#   .\build_kreuzberg_parser_pynsist.ps1 minor -NoPublish
#   .\build_kreuzberg_parser_pynsist.ps1 ... -AllowDirty   # permite working tree sujo
#
# Ao publicar, o script exige working tree limpo e em dia com o remoto,
# faz commit do bump (main.py, pyproject.toml, .cfg), cria a tag vX.Y.Z,
# faz push de branch + tag e cria a Release (ou anexa o .exe se a Release
# da mesma versao ja existir - p.ex. criada pelo build do Linux).
# Para anexar o .exe a uma versao ja publicada: -NoBump (a partir do commit da tag).
# ============================================================

param(
    [ValidateSet("patch", "minor", "major")]
    [string]$Bump = "patch",

    # Escape hatch: builds de teste sem criar Release no GitHub
    [switch]$NoPublish,

    # Reutiliza APP_VERSION atual sem incrementar
    [switch]$NoBump,

    # Permite publicar com alteracoes nao commitadas (o .exe nao correspondera a tag)
    [switch]$AllowDirty
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$ICON_SOURCE  = "assets\KiwiDown.ico"
$CONFIG_FILE  = "kreuzberg_parser_pynsist.cfg"
$BUMP_SCRIPT  = "bump_version.py"
$PYTHON_EXE   = ".venv\Scripts\python.exe"
$GITHUB_REPO  = "fgbkiwi/KreuzbergParser"
$VERSION_FILES = @("main.py", "pyproject.toml", "kreuzberg_parser_pynsist.cfg")

# Roda git sem que stderr vire erro terminante sob ErrorActionPreference=Stop.
function Invoke-Git {
    $ErrorActionPreference = "Continue"
    $out = & git @args 2>$null
    return $out
}

if (-not (Test-Path $CONFIG_FILE)) {
    Write-Error "Config Pynsist nao encontrado: '$CONFIG_FILE'."
    exit 1
}

# Nome do app vem do [Application] name= no cfg (Pynsist troca espacos por _).
$configText = Get-Content -Raw -Path (Join-Path $ScriptDir $CONFIG_FILE)
if ($configText -notmatch '(?m)^name\s*=\s*(.+?)\s*$') {
    Write-Error "Nao foi possivel ler 'name=' de $CONFIG_FILE."
    exit 1
}
$APP_NAME = $Matches[1].Trim()
$INSTALLER_STEM = ($APP_NAME -replace '\s+', '_')

Write-Host "========================================" -ForegroundColor Cyan
Write-Host " Building $APP_NAME Windows Installer" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

if (-not (Test-Path $PYTHON_EXE)) {
    Write-Error "Python do venv nao encontrado em '$PYTHON_EXE'. Rode .\scripts\update_deps.ps1 -Sync"
    exit 1
}

if (-not $NoBump -and -not (Test-Path $BUMP_SCRIPT)) {
    Write-Error "Script de bump nao encontrado: '$BUMP_SCRIPT'."
    exit 1
}

if (-not (Test-Path $ICON_SOURCE)) {
    Write-Error "Icone nao encontrado: '$ICON_SOURCE'."
    exit 1
}

if (-not $NoPublish) {
    if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
        Write-Error "GitHub CLI (gh) nao encontrado. Instale-o ou use -NoPublish para gerar so o instalador."
        exit 1
    }
    gh auth status 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Error "GitHub CLI nao autenticado. Rode 'gh auth login' ou use -NoPublish."
        exit 1
    }

    # --- Git preflight (antes do build, para nao desperdicar um build longo) ---
    Invoke-Git fetch --quiet --tags origin | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Error "git fetch falhou."
        exit 1
    }
    if (-not $AllowDirty) {
        $dirty = Invoke-Git status --porcelain
        if ($dirty) {
            $dirty | ForEach-Object { Write-Host "  $_" -ForegroundColor Yellow }
            Write-Host "Se so os arquivos de versao aparecem, um build anterior deixou o bump para tras:" -ForegroundColor Gray
            Write-Host "  git checkout -- $($VERSION_FILES -join ' ')" -ForegroundColor Gray
            Write-Error "Working tree com alteracoes nao commitadas. Faca commit antes, ou use -AllowDirty."
            exit 1
        }
    }
    # HEAD destacado = build a partir de "git checkout vX.Y.Z"
    Invoke-Git symbolic-ref -q HEAD | Out-Null
    $DETACHED = ($LASTEXITCODE -ne 0)
    if ($DETACHED) {
        if (-not $NoBump) {
            Write-Error "Nao da para fazer bump com HEAD destacado; faca checkout de um branch (ou use -NoBump)."
            exit 1
        }
    } else {
        Invoke-Git rev-parse --abbrev-ref --symbolic-full-name '@{u}' | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Error "O branch atual nao tem upstream; faca push antes (git push -u origin HEAD)."
            exit 1
        }
        $behind = Invoke-Git rev-list --count 'HEAD..@{u}'
        if ([int]$behind -ne 0) {
            Write-Error "O branch local esta atras do remoto. Rode 'git pull' antes."
            exit 1
        }
    }
}

# Reverte os arquivos de versao se o script falhar depois do bump e antes do commit.
# (Todo 'Write-Error' aqui e terminante por causa do ErrorActionPreference=Stop.)
$script:BumpPending = $false
trap {
    if ($script:BumpPending) {
        Write-Host "Build falhou - revertendo bump em: $($VERSION_FILES -join ', ')" -ForegroundColor Yellow
        Invoke-Git checkout HEAD @VERSION_FILES | Out-Null
    }
    break
}

# --- Versao (fonte unica: APP_VERSION em main.py) ------------------------
if ($NoBump) {
    Write-Host "`n[0/4] Mantendo versao atual (-NoBump)..." -ForegroundColor Cyan
    $mainSource = Get-Content -Raw -Path (Join-Path $ScriptDir "main.py")
    if ($mainSource -notmatch 'APP_VERSION\s*=\s*["''](\d+\.\d+\.\d+)["'']') {
        Write-Error "Nao foi possivel ler APP_VERSION de main.py."
        exit 1
    }
    $VERSION = $Matches[1]
    Write-Host "Versao (sem bump): $VERSION" -ForegroundColor Green
} else {
    Write-Host "`n[0/4] Incrementando versao ($Bump)..." -ForegroundColor Cyan
    $bumpOutput = & $PYTHON_EXE $BUMP_SCRIPT $Bump 2>&1
    $bumpExit = $LASTEXITCODE
    $bumpOutput | ForEach-Object { Write-Host $_ }
    if ($bumpExit -ne 0) {
        Write-Error "Falha ao incrementar a versao (exit code $bumpExit)."
        exit 1
    }
    $VERSION = ($bumpOutput | Where-Object { $_ -match '^\d+\.\d+\.\d+$' } | Select-Object -Last 1)
    if (-not $VERSION) {
        Write-Error "bump_version.py nao retornou a nova versao em stdout."
        exit 1
    }
    $VERSION = $VERSION.ToString().Trim()
    Write-Host "Nova versao: $VERSION" -ForegroundColor Green
    if (-not $NoPublish -and -not $AllowDirty) {
        $script:BumpPending = $true
    }
}

$INSTALLER = Join-Path $ScriptDir "build\nsis\${INSTALLER_STEM}_${VERSION}.exe"
$TAG = "v$VERSION"

if (-not $NoPublish) {
    $tagCommit = Invoke-Git rev-list -n 1 $TAG
    if ($LASTEXITCODE -eq 0 -and $tagCommit) {
        if (-not $NoBump) {
            Write-Error "A tag $TAG ja existe; nao da para publicar um bump para uma versao existente."
            exit 1
        }
        $headCommit = Invoke-Git rev-parse HEAD
        if ($tagCommit -ne $headCommit) {
            Write-Error "A tag $TAG existe mas aponta para outro commit que nao o HEAD. Faca 'git checkout $TAG' ou publique uma nova versao (sem -NoBump)."
            exit 1
        }
    }
}

# --- Garantir pynsist instalado -----------------------------------------
Write-Host "`n[1/4] Instalando pynsist..." -ForegroundColor Cyan
uv pip install --quiet pynsist --python $PYTHON_EXE
if ($LASTEXITCODE -ne 0) {
    Write-Error "Falha ao instalar pynsist."
    exit 1
}
Write-Host "  pynsist OK" -ForegroundColor Gray

Write-Host "  Icone: $ICON_SOURCE" -ForegroundColor Gray

# Limpar saida anterior para validar que o .exe atual veio deste build
if (Test-Path "build\nsis") {
    Remove-Item -Recurse -Force "build\nsis"
}

# --- Compilar com Pynsist ------------------------------------------------
Write-Host "`n[2/4] Gerando instalador com Pynsist + NSIS..." -ForegroundColor Cyan
Write-Host "  (o stack CUDA torna este passo lento e o .exe grande)" -ForegroundColor Yellow

$venvSp  = Join-Path $ScriptDir ".venv\Lib\site-packages"

# Pre-seed do cliente Flet no venv para o pynsist copiar dentro do pacote
# (File /r pkgs\*.* so inclui o que existir ANTES/durante o prepare).
Write-Host "  Preparando flet_desktop/app/flet-windows.zip no venv..." -ForegroundColor Gray
$fletAppInVenv = Join-Path $venvSp "flet_desktop\app"
New-Item -ItemType Directory -Force -Path $fletAppInVenv | Out-Null
$fletVer = & $PYTHON_EXE -c "import flet_desktop.version as v; print(v.version)"
if ($LASTEXITCODE -ne 0 -or -not $fletVer) {
    Write-Error "Nao foi possivel ler flet_desktop.version no venv."
    exit 1
}
$fletVer = $fletVer.ToString().Trim()
$fletZipVenv = Join-Path $fletAppInVenv "flet-windows.zip"
$fletZipVerFile = Join-Path $fletAppInVenv "flet-windows.zip.version"
if (Test-Path $fletZipVenv) {
    $cachedZipVer = ""
    if (Test-Path $fletZipVerFile) {
        $rawZipVer = Get-Content -LiteralPath $fletZipVerFile -Raw -ErrorAction SilentlyContinue
        if ($rawZipVer) {
            $cachedZipVer = $rawZipVer.Trim()
        }
    }
    if ($cachedZipVer -ne $fletVer) {
        Write-Host "  Removendo flet-windows.zip desatualizado (cache='$cachedZipVer', flet_desktop='$fletVer')..." -ForegroundColor Yellow
        Remove-Item -LiteralPath $fletZipVenv -Force -ErrorAction SilentlyContinue
    }
}
if (-not (Test-Path $fletZipVenv)) {
    $cacheClient = Join-Path $env:USERPROFILE ".flet\client\flet-desktop-full-$fletVer"
    if ((Test-Path $cacheClient) -and (Test-Path (Join-Path $cacheClient "flet\flet.exe"))) {
        Write-Host "  Compactando cache local $cacheClient" -ForegroundColor Gray
        Compress-Archive -Path (Join-Path $cacheClient "*") -DestinationPath $fletZipVenv -Force
    } else {
        $url = "https://github.com/flet-dev/flet/releases/download/v$fletVer/flet-windows.zip"
        Write-Host "  Baixando $url" -ForegroundColor Gray
        Invoke-WebRequest -Uri $url -OutFile $fletZipVenv
    }
    if (Test-Path $fletZipVenv) {
        [System.IO.File]::WriteAllText($fletZipVerFile, $fletVer, (New-Object System.Text.UTF8Encoding($false)))
    }
}
if (-not (Test-Path $fletZipVenv)) {
    Write-Error "Falha ao preparar flet-windows.zip em $fletZipVenv"
    exit 1
}

# Substitui o icone padrao do flet.exe pelo KiwiDown.ico (barra de tarefas / pin).
$patchIconScript = Join-Path $ScriptDir "scripts\patch_flet_exe_icon.py"
if (-not (Test-Path $patchIconScript)) {
    Write-Error "Script de icone nao encontrado: $patchIconScript"
    exit 1
}
Write-Host "  Aplicando KiwiDown.ico em flet.exe dentro do zip..." -ForegroundColor Gray
& $PYTHON_EXE $patchIconScript --zip $fletZipVenv --icon (Join-Path $ScriptDir $ICON_SOURCE)
if ($LASTEXITCODE -ne 0) {
    Write-Error "Falha ao gravar icone no flet-windows.zip (exit code $LASTEXITCODE)."
    exit 1
}

# Extrai FORA de site-packages: o Flutter Windows traz data\app.so e o Pynsist
# rejeita qualquer .so ao copiar o pacote flet_desktop (ExtensionModuleMismatch).
# O cliente entra no instalador via files= (kreuzberg_parser_pynsist.cfg).
$fletRuntimeRoot = Join-Path $ScriptDir "build\flet_runtime"
$fletExtracted = Join-Path $fletRuntimeRoot "flet"
if (Test-Path $fletRuntimeRoot) {
    Remove-Item -LiteralPath $fletRuntimeRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $fletRuntimeRoot | Out-Null

# Remove extracao antiga dentro do pacote Python (builds anteriores).
$legacyExtracted = Join-Path $fletAppInVenv "flet"
if (Test-Path $legacyExtracted) {
    Write-Host "  Removendo extracao legada em flet_desktop\app\flet..." -ForegroundColor Gray
    Remove-Item -LiteralPath $legacyExtracted -Recurse -Force
}

Write-Host "  Extraindo cliente Flet patchado para build\flet_runtime..." -ForegroundColor Gray
Expand-Archive -Path $fletZipVenv -DestinationPath $fletRuntimeRoot -Force
if (-not (Test-Path (Join-Path $fletExtracted "flet.exe"))) {
    Write-Error "flet.exe nao encontrado apos extracao em $fletExtracted"
    exit 1
}

Write-Host ("  flet-windows.zip no venv OK ({0:N1} MB)" -f ((Get-Item $fletZipVenv).Length / 1MB)) -ForegroundColor Gray

# Remove NSI/icone residual de builds anteriores (evita NSI corrompido e KiwiDown.1.ico).
$nsisDir = Join-Path $ScriptDir "build\nsis"
if (Test-Path $nsisDir) {
    Remove-Item -LiteralPath (Join-Path $nsisDir "installer.nsi") -Force -ErrorAction SilentlyContinue
    Get-ChildItem -LiteralPath $nsisDir -Filter "KiwiDown*.ico" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -ne "KiwiDown.ico" } |
        Remove-Item -Force -ErrorAction SilentlyContinue
}

# Prepara pkgs/NSI sem makensis para podermos completar deps/metadados.
& $PYTHON_EXE -m nsist --no-makensis $CONFIG_FILE
if ($LASTEXITCODE -ne 0) {
    Write-Error "Pynsist falhou (exit code $LASTEXITCODE). Abortando."
    exit 1
}

$pkgsOut = Join-Path $ScriptDir "build\nsis\pkgs"
if (-not (Test-Path $pkgsOut)) {
    Write-Error "Pasta de pacotes nao encontrada: $pkgsOut"
    exit 1
}

Write-Host "  Completando deps nativas / metadados do venv..." -ForegroundColor Gray
$extraItems = @(
    # Namespace package sem __init__ (o Pynsist nao o copia via packages=):
    # DLLs CUDA 13 / cuDNN 9 que o onnxruntime-gpu carrega (preload_dlls).
    "nvidia",
    "pynvml.py",
    "typing_extensions.py",
    "requests",
    "packaging",
    "certifi",
    "charset_normalizer",
    "idna",
    "urllib3",
    "httpx",
    "httpcore",
    "anyio",
    "sniffio",
    "h11",
    "msgpack",
    "flet_desktop",
    "rich",
    "markdown_it",
    "mdurl",
    "pygments",
    "tiktoken",
    "tiktoken_ext",
    "regex",
    "sentencepiece"
)
foreach ($item in $extraItems) {
    $src = Join-Path $venvSp $item
    $dest = Join-Path $pkgsOut $item
    if (-not (Test-Path $src)) { continue }
    # Evita aninhar pasta/pasta quando o pynsist ja copiou o pacote.
    if (Test-Path $dest) { continue }
    Copy-Item -LiteralPath $src -Destination $dest -Recurse -Force
}

# Metadados necessarios para importlib.metadata.version("kreuzberg"/...)
Get-ChildItem -Path $venvSp -Directory -Filter "*.dist-info" | ForEach-Object {
    $distName = $_.Name
    $pkgKey = ($distName -split '-')[0].ToLower().Replace('_', '-')
    $aliases = @{
        "pillow" = "PIL"
        "python-dotenv" = "dotenv"
        "pyyaml" = "yaml"
        "opencv-python-headless" = "cv2"
        "flet-desktop" = "flet_desktop"
    }
    $probe = if ($aliases.ContainsKey($pkgKey)) { $aliases[$pkgKey] } else { ($distName -split '-')[0] }
    $already = (Test-Path (Join-Path $pkgsOut $probe)) -or
               (Test-Path (Join-Path $pkgsOut ($probe + ".py"))) -or
               (Test-Path (Join-Path $pkgsOut ($probe.Replace("-", "_"))))
    $destMeta = Join-Path $pkgsOut $distName
    if ($already -and -not (Test-Path $destMeta)) {
        Copy-Item -LiteralPath $_.FullName -Destination $destMeta -Recurse -Force
    }
}

# Garantir zip do Flet no pkgs (File /r pkgs\*.* inclui o que estiver aqui).
$fletZipPkgs = Join-Path $pkgsOut "flet_desktop\app\flet-windows.zip"
if (-not (Test-Path $fletZipPkgs)) {
    New-Item -ItemType Directory -Force -Path (Split-Path $fletZipPkgs -Parent) | Out-Null
    Copy-Item -LiteralPath $fletZipVenv -Destination $fletZipPkgs -Force
}
if (-not (Test-Path $fletZipPkgs)) {
    Write-Error "flet-windows.zip ausente em $fletZipPkgs"
    exit 1
}
if (-not (Test-Path (Join-Path $pkgsOut "rich"))) {
    Write-Error "Pacote 'rich' ausente em $pkgsOut (necessario para import flet_desktop)."
    exit 1
}
Write-Host "  Verificacao Flet/rich OK" -ForegroundColor Gray
# Sem o plugin o tiktoken nao encontra o encoding cl100k_base (contagem OpenAI).
if (-not (Test-Path (Join-Path $pkgsOut "tiktoken_ext\openai_public.py"))) {
    Write-Error "Plugin 'tiktoken_ext' ausente em $pkgsOut. Rode .\scripts\update_deps.ps1 -Sync"
    exit 1
}
# Sem estas DLLs o ORT cai para CPU em silencio nos modos GPU.
foreach ($cudaDll in @("nvidia\cudnn\bin\cudnn64_9.dll", "nvidia\cu13\bin\x86_64\cublas64_13.dll")) {
    if (-not (Test-Path (Join-Path $pkgsOut $cudaDll))) {
        Write-Error "DLL CUDA ausente em pkgs: $cudaDll. Rode .\scripts\update_deps.ps1 -Sync (onnxruntime-gpu[cuda,cudnn])."
        exit 1
    }
}
Write-Host "  Verificacao DLLs CUDA/cuDNN OK" -ForegroundColor Gray

# Se o mapeamento files= aninhar *.libs\*.libs, desfaz.
foreach ($libsName in @("numpy.libs", "shapely.libs")) {
    $outer = Join-Path $pkgsOut $libsName
    $inner = Join-Path $outer $libsName
    if (Test-Path $inner) {
        Get-ChildItem -Path $inner -File | ForEach-Object {
            Move-Item -LiteralPath $_.FullName -Destination (Join-Path $outer $_.Name) -Force
        }
        Remove-Item -LiteralPath $inner -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Patch installer.nsi: close running Kiwi Down before overwriting assets.
# Never put PowerShell $_ / regex replacements into the .nsi — that corrupted
# prior builds (unterminated string). Helper .ps1 is File'd into PLUGINSDIR.
$nsiPath = Join-Path $ScriptDir "build\nsis\installer.nsi"
$closeHelperPath = Join-Path $ScriptDir "build\nsis\close_kiwi_down.ps1"
if (-not (Test-Path $nsisDir)) {
    New-Item -ItemType Directory -Path $nsisDir -Force | Out-Null
}

# Drop any leftover duplicate icon so pynsist/nsist does not ship KiwiDown.1.ico.
Get-ChildItem -LiteralPath $nsisDir -Filter "KiwiDown*.ico" -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -ne "KiwiDown.ico" } |
    Remove-Item -Force -ErrorAction SilentlyContinue

$closeHelperLines = @(
    "Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |"
    "  Where-Object {"
    "    `$_.Name -match '^(pythonw|python)\.exe$' -and"
    "    `$_.CommandLine -match 'Kiwi_Down|KreuzbergParser|kiwi_down'"
    "  } |"
    "  ForEach-Object {"
    "    Stop-Process -Id `$_.ProcessId -Force -ErrorAction SilentlyContinue"
    "  }"
)
[System.IO.File]::WriteAllLines($closeHelperPath, $closeHelperLines)

# Helper used at install time to stamp AppUserModelID on the Start Menu shortcut
# (prevents taskbar pins from targeting bare flet.exe -> white window).
$aumidHelperPath = Join-Path $nsisDir "stamp_lnk_aumid.ps1"
Copy-Item -LiteralPath (Join-Path $ScriptDir "scripts\stamp_lnk_aumid.ps1") `
    -Destination $aumidHelperPath -Force


if (-not (Test-Path $nsiPath)) {
    Write-Error "installer.nsi nao encontrado apos pynsist."
    exit 1
}

$nsi = [System.IO.File]::ReadAllText($nsiPath)
$productNameHits = ([regex]::Matches($nsi, '(?m)^!define PRODUCT_NAME ')).Count
if ($productNameHits -ne 1) {
    Write-Error "installer.nsi invalido apos pynsist (PRODUCT_NAME x$productNameHits). Apague build\nsis e rode de novo."
    exit 1
}
if ($nsi.Contains('pkgs\cv2\cv2')) {
    Write-Error "installer.nsi aninha OpenCV em pkgs\cv2\cv2 (import cv2 vira namespace vazio). Use 'cv2 > `$INSTDIR\pkgs' no $CONFIG_FILE."
    exit 1
}
if ($nsi.Contains("Get-CimInstance") -or $nsi.Contains("close_kiwi_down.ps1") -or $nsi.Contains("stamp_lnk_aumid.ps1")) {
    Write-Error "installer.nsi ja contem patch residual. Apague build\nsis\installer.nsi e rode de novo."
    exit 1
}

# Padrao: C:\Program Files\Kiwi Down (AllUsers) em vez de
# %LOCALAPPDATA%\Programs\Kiwi Down (CurrentUser).
# O usuario ainda pode escolher "apenas para mim" na pagina MultiUser.
$defaultUserMode = '!define MULTIUSER_INSTALLMODE_DEFAULT_CURRENTUSER'
$defaultAllUsers = '!define MULTIUSER_INSTALLMODE_DEFAULT_ALLUSERS'
if ($nsi.Contains($defaultAllUsers)) {
    Write-Host "  Install dir padrao ja e AllUsers (Program Files)" -ForegroundColor Gray
} elseif ($nsi.Contains($defaultUserMode)) {
    $nsi = $nsi.Replace($defaultUserMode, $defaultAllUsers)
    Write-Host "  Patch NSIS: install dir padrao -> Program Files\Kiwi Down" -ForegroundColor Gray
} else {
    Write-Error "Nao foi possivel localizar MULTIUSER_INSTALLMODE_DEFAULT_CURRENTUSER no installer.nsi."
    exit 1
}

$marker = "; Kiwi Down: release splash/GIF file locks before overwrite"
# Build inject as string[] then Join — avoids here-string / regex $ pitfalls.
$injectLines = @(
    "  $marker"
    '  DetailPrint "Encerrando instancias em execucao do Kiwi Down (se houver)..."'
    "  InitPluginsDir"
    '  SetOutPath "$PLUGINSDIR"'
    '  File "close_kiwi_down.ps1"'
    '  nsExec::ExecToLog ''powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PLUGINSDIR\close_kiwi_down.ps1"'''
    "  Sleep 800"
    "  ; Limpa residuos de installs antigos que bloqueiam a gravacao de assets"
    '  RMDir /r "$INSTDIR\assets\assets"'
    '  RMDir /r "$INSTDIR\assets\kiwi_down.gif"'
    '  Delete "$INSTDIR\assets\kiwi_down.gif"'
    '  RMDir /r "$INSTDIR\assets\kreuzberg-parser.png"'
    '  Delete "$INSTDIR\assets\kreuzberg-parser.png"'
    '  RMDir /r "$INSTDIR\assets\KiwiDown.ico"'
    '  Delete "$INSTDIR\assets\KiwiDown.ico"'
    '  Delete "$INSTDIR\kreuzberg-parser.ico"'
    '  Delete "$INSTDIR\kreuzberg-parser.1.ico"'
    '  Delete "$INSTDIR\assets\KiwiDown.1.ico"'
    ""
)
$inject = ($injectLines -join "`r`n") + "`r`n"

$anchor = "; Install files"
$idx = $nsi.IndexOf($anchor)
if ($idx -lt 0) {
    $anchor = "; Install directories"
    $idx = $nsi.IndexOf($anchor)
}
if ($idx -lt 0) {
    Write-Error "Nao foi possivel localizar ponto de injecao no installer.nsi."
    exit 1
}

$nsi = $nsi.Insert($idx, $inject)
# Strip accidental KiwiDown.1.ico File lines if residual icon was copied.
$nsi = [regex]::Replace($nsi, '(?m)^\s*File "KiwiDown\.\d+\.ico"\s*\r?\n', "")

# After CreateShortCut, stamp AppUserModelID so taskbar pins use the launcher
# instead of flet.exe (blank white window on relaunch).
$aumidMarker = "; Kiwi Down: stamp AppUserModelID on Start Menu shortcut"
if (-not $nsi.Contains($aumidMarker)) {
    $shortcutNeedle = 'CreateShortCut "$SMPROGRAMS\Kiwi Down.lnk"'
    $scIdx = $nsi.IndexOf($shortcutNeedle)
    if ($scIdx -lt 0) {
        Write-Error "Nao foi possivel localizar CreateShortCut do Kiwi Down no installer.nsi."
        exit 1
    }
    # Insert after the full CreateShortCut statement (may span two lines with \).
    $afterShortcut = $nsi.IndexOf("`n", $scIdx)
    if ($afterShortcut -lt 0) {
        Write-Error "CreateShortCut sem newline apos o comando."
        exit 1
    }
    # If line continues with `\`, skip one more line.
    $lineEnd = $nsi.Substring($scIdx, $afterShortcut - $scIdx)
    if ($lineEnd.TrimEnd().EndsWith("\")) {
        $afterShortcut = $nsi.IndexOf("`n", $afterShortcut + 1)
        if ($afterShortcut -lt 0) {
            Write-Error "CreateShortCut continuacao sem newline."
            exit 1
        }
    }
    $aumidInjectLines = @(
        "  $aumidMarker"
        '  DetailPrint "Configurando AppUserModelID do atalho (barra de tarefas)..."'
        "  InitPluginsDir"
        '  SetOutPath "$PLUGINSDIR"'
        '  File "stamp_lnk_aumid.ps1"'
        '  nsExec::ExecToLog ''powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PLUGINSDIR\stamp_lnk_aumid.ps1" -LnkPath "$SMPROGRAMS\Kiwi Down.lnk" -Aumid "KiwiDown.App"'''
        ""
    )
    $aumidInject = ($aumidInjectLines -join "`r`n") + "`r`n"
    $nsi = $nsi.Insert($afterShortcut + 1, $aumidInject)
    Write-Host "  Patch NSIS: AppUserModelID no atalho do menu Iniciar" -ForegroundColor Gray
}

$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText($nsiPath, $nsi, $utf8NoBom)

$productNameHits = ([regex]::Matches($nsi, '(?m)^!define PRODUCT_NAME ')).Count
if ($productNameHits -ne 1) {
    Write-Error "Patch NSIS corrompeu installer.nsi (PRODUCT_NAME x$productNameHits). Abortando antes do makensis."
    exit 1
}
if ($nsi.Contains("Get-CimInstance")) {
    Write-Error "Patch NSIS inseriu comando inline indevido. Abortando."
    exit 1
}
Write-Host "  Patch NSIS: liberacao de lock do GIF / limpeza assets aninhados" -ForegroundColor Gray

$makensis = $null
foreach ($candidate in @(
    "${env:ProgramFiles(x86)}\NSIS\makensis.exe",
    "$env:ProgramFiles\NSIS\makensis.exe",
    "makensis"
)) {
    if ($candidate -eq "makensis") {
        $cmd = Get-Command makensis -ErrorAction SilentlyContinue
        if ($cmd) { $makensis = $cmd.Source; break }
    } elseif (Test-Path $candidate) {
        $makensis = $candidate
        break
    }
}
if (-not $makensis) {
    Write-Error "makensis nao encontrado. Instale o NSIS."
    exit 1
}

Write-Host "  Executando makensis..." -ForegroundColor Gray
& $makensis (Join-Path $ScriptDir "build\nsis\installer.nsi")
if ($LASTEXITCODE -ne 0) {
    Write-Error "makensis falhou (exit code $LASTEXITCODE). Abortando."
    exit 1
}

# pynsist pode retornar 0 mesmo se makensis falhar; confirmar o .exe
Write-Host "`n[3/4] Verificando saida do instalador..." -ForegroundColor Cyan
$produced = @(Get-ChildItem -Path "build\nsis" -Filter "*.exe" -ErrorAction SilentlyContinue)
if (-not $produced) {
    Write-Error "Nenhum instalador .exe foi gerado em build\nsis. makensis provavelmente falhou."
    exit 1
}
if (-not (Test-Path $INSTALLER)) {
    $fallback = $produced | Where-Object { $_.Name -like "*_${VERSION}.exe" } | Select-Object -First 1
    if ($fallback) {
        Write-Host "Aviso: esperado $($INSTALLER | Split-Path -Leaf); usando $($fallback.Name)." -ForegroundColor Yellow
        $INSTALLER = $fallback.FullName
    } else {
        Write-Error "Instalador esperado nao encontrado: $INSTALLER (gerados: $($produced.Name -join ', '))"
        exit 1
    }
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host " INSTALLER BUILD SUCCESSFUL!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host "Versao:     $VERSION"
Write-Host "Instalador: $INSTALLER"

# --- Publicar Release no GitHub ------------------------------------------
if ($NoPublish) {
    Write-Host "`nPublicacao no GitHub omitida (-NoPublish)." -ForegroundColor Yellow
    Write-Host "Para publicar depois:" -ForegroundColor Gray
    Write-Host "  gh release upload $TAG `"$INSTALLER`" --repo $GITHUB_REPO --clobber   # Release ja existe" -ForegroundColor Gray
    Write-Host "  gh release create $TAG `"$INSTALLER`" --repo $GITHUB_REPO --title `"$APP_NAME $VERSION`" --latest" -ForegroundColor Gray
} else {
    Write-Host "`n[4/4] Commit/tag/push e publicacao de $TAG no GitHub..." -ForegroundColor Cyan

    if (-not $NoBump) {
        git add @VERSION_FILES
        if ($LASTEXITCODE -ne 0) { Write-Error "git add falhou."; exit 1 }
        git commit --quiet -m "Release $TAG" @VERSION_FILES
        if ($LASTEXITCODE -ne 0) { Write-Error "git commit falhou."; exit 1 }
        $script:BumpPending = $false
        Write-Host "  Commit do bump criado: $(Invoke-Git rev-parse --short HEAD)" -ForegroundColor Gray
    }
    Invoke-Git rev-parse -q --verify "refs/tags/$TAG" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        git tag -a $TAG -m "Release $TAG"
        if ($LASTEXITCODE -ne 0) { Write-Error "git tag falhou."; exit 1 }
        Write-Host "  Tag $TAG criada em $(Invoke-Git rev-parse --short HEAD)" -ForegroundColor Gray
    }
    $pushRefs = @("refs/tags/$TAG")
    if (-not $DETACHED) { $pushRefs = @("HEAD") + $pushRefs }
    $ErrorActionPreference = "Continue"   # git push escreve progresso em stderr
    git push --atomic origin @pushRefs
    $pushExit = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($pushExit -ne 0) {
        Write-Error "git push falhou. O instalador local esta em: $INSTALLER"
        exit 1
    }
    if ($AllowDirty -and (Invoke-Git status --porcelain)) {
        Write-Host "Aviso: build feito com -AllowDirty; o .exe inclui alteracoes que nao estao em $TAG." -ForegroundColor Yellow
    }

    $notes = @"
Instalador Windows do $APP_NAME $VERSION.

Baixe o arquivo .exe e execute o assistente de instalacao.

Requisitos: Windows 64-bit; modos GPU exigem driver NVIDIA 580+ (CUDA 13).
Poppler e tessdata sao baixados na primeira execucao.
"@

    $ErrorActionPreference = "Continue"
    gh release view $TAG --repo $GITHUB_REPO 2>$null | Out-Null
    $releaseExists = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = "Stop"

    if ($releaseExists) {
        Write-Host "  Release $TAG ja existe - anexando o .exe (sem recriar)." -ForegroundColor Gray
        gh release upload $TAG $INSTALLER --repo $GITHUB_REPO --clobber
    } else {
        gh release create $TAG $INSTALLER `
            --repo $GITHUB_REPO `
            --title "$APP_NAME $VERSION" `
            --notes $notes `
            --verify-tag `
            --latest
    }

    if ($LASTEXITCODE -ne 0) {
        Write-Error "Falha ao publicar na Release $TAG. O instalador local esta em: $INSTALLER"
        exit 1
    }

    $releaseUrl = "https://github.com/$GITHUB_REPO/releases/tag/$TAG"
    Write-Host "Release publicada: $releaseUrl" -ForegroundColor Green
}

Write-Host "`nBuild concluido!" -ForegroundColor Green
