[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $StaticLib,

    [string] $OutPluginsDir = "",
    [string] $ObsVersion = "30.2.3",
    [string] $GstVersion = "1.26.11"
)

$ErrorActionPreference = "Continue"

function Invoke-Checked {
    param([scriptblock] $Cmd)
    & $Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "Command exited with status $LASTEXITCODE"
    }
}

$RepoRoot = (Get-Location).Path
$StaticLibAbs = (Resolve-Path $StaticLib).Path
$DepsDir = Join-Path $RepoRoot "deps"
New-Item -ItemType Directory -Force -Path $DepsDir | Out-Null

Write-Host "=== [1/2] Building standalone obs-cu264.dll against OBS $ObsVersion ==="
$ObsZip = Join-Path $DepsDir "obs-$ObsVersion.zip"
$ObsBinRoot = Join-Path $DepsDir "obs-bin"
$ObsSrcRoot = Join-Path $DepsDir "obs-src"
$ObsLib = Join-Path $DepsDir "obs.lib"

if (-not (Test-Path $ObsZip)) {
    Invoke-Checked { curl.exe -fsSL --retry 3 -o $ObsZip "https://github.com/obsproject/obs-studio/releases/download/$ObsVersion/OBS-Studio-$ObsVersion-Windows.zip" }
}
if (-not (Test-Path "$ObsBinRoot\bin\64bit\obs.dll")) {
    New-Item -ItemType Directory -Force -Path $ObsBinRoot | Out-Null
    Invoke-Checked {
        python -c "import sys, zipfile; z=zipfile.ZipFile(sys.argv[1]); [z.extract(n, sys.argv[2]) for n in z.namelist() if n.startswith('bin/64bit/') or n.startswith('data/libobs/')]" $ObsZip $ObsBinRoot
    }
}
if (-not (Test-Path "$ObsSrcRoot\libobs\obs.h")) {
    if (Test-Path $ObsSrcRoot) { Remove-Item -Recurse -Force $ObsSrcRoot }
    Invoke-Checked { git clone --quiet --depth 1 --filter=blob:none --sparse --branch $ObsVersion https://github.com/obsproject/obs-studio.git $ObsSrcRoot }
    Invoke-Checked { git -C $ObsSrcRoot sparse-checkout set libobs }
}
Invoke-Checked { python "$RepoRoot\.github\scripts\make_obs_import_lib.py" "$ObsBinRoot\bin\64bit\obs.dll" $ObsLib }

$BuildObs = Join-Path $RepoRoot "build-obs"
Invoke-Checked {
    cmake -S "$RepoRoot\plugins\obs" -B $BuildObs -DCMAKE_BUILD_TYPE=Release `
        "-DOBS_INCLUDE_DIR=$ObsSrcRoot\libobs" "-DOBS_LIB=$ObsLib" "-DCU264_LIB=$StaticLibAbs"
}
Invoke-Checked { cmake --build $BuildObs --config Release --parallel }
$ObsPluginDll = Join-Path $BuildObs "Release\obs-cu264.dll"
Invoke-Checked { python "$RepoRoot\.github\scripts\verify_win_obs_dll.py" $ObsPluginDll "$ObsBinRoot\bin\64bit" }

$ObsTestExe = Join-Path $ObsBinRoot "bin\64bit\test_obs_real.exe"
Invoke-Checked { cl /nologo /std:c11 /W4 /O2 /MD "$RepoRoot\tests\test_obs_real.c" "/I$ObsSrcRoot\libobs" $ObsLib /link "/OUT:$ObsTestExe" }
$ObsPluginFwd = $ObsPluginDll -replace '\\', '/'
$PrevObsPath = $env:PATH
try {
    $env:PATH = "$ObsBinRoot\bin\64bit;$PrevObsPath"
    Push-Location "$ObsBinRoot\bin\64bit"
    Invoke-Checked { & $ObsTestExe $ObsPluginFwd }
} finally {
    Pop-Location -ErrorAction SilentlyContinue
    $env:PATH = $PrevObsPath
}

Write-Host "=== [2/2] Building standalone gstcu264.dll against GStreamer $GstVersion MSVC ==="
$GstStage = "C:\gst-sdk"
if (-not (Test-Path $GstStage)) {
    New-Item -ItemType Directory -Force -Path $GstStage | Out-Null
}
$GstRuntimeMsi = Join-Path $DepsDir "gstreamer-runtime-$GstVersion.msi"
$GstDevelMsi = Join-Path $DepsDir "gstreamer-devel-$GstVersion.msi"
if (-not (Test-Path $GstRuntimeMsi)) {
    Invoke-Checked { curl.exe -fsSL --retry 3 -o $GstRuntimeMsi "https://gstreamer.freedesktop.org/data/pkg/windows/$GstVersion/msvc/gstreamer-1.0-msvc-x86_64-$GstVersion.msi" }
}
if (-not (Test-Path $GstDevelMsi)) {
    Invoke-Checked { curl.exe -fsSL --retry 3 -o $GstDevelMsi "https://gstreamer.freedesktop.org/data/pkg/windows/$GstVersion/msvc/gstreamer-1.0-devel-msvc-x86_64-$GstVersion.msi" }
}

if (-not (Get-ChildItem $GstStage -Recurse -Filter "gstvideo-1.0.lib" -ErrorAction SilentlyContinue)) {
    foreach ($msi in @($GstRuntimeMsi, $GstDevelMsi)) {
        $proc = Start-Process -FilePath "msiexec.exe" -ArgumentList @("/a", $msi, "/qn", "TARGETDIR=$GstStage") -Wait -PassThru
        if ($proc.ExitCode -ne 0) {
            throw "msiexec /a $msi exited with $($proc.ExitCode)"
        }
    }
}

$GstInspect = Get-ChildItem $GstStage -Recurse -Filter "gst-inspect-1.0.exe" | Select-Object -First 1
if (-not $GstInspect) { throw "Could not find gst-inspect-1.0.exe under $GstStage" }
$GstBin = $GstInspect.DirectoryName
$GstRoot = Split-Path $GstBin -Parent
Write-Host "Found GStreamer MSVC SDK root: $GstRoot"

$BuildGst = Join-Path $RepoRoot "build-gst"
Invoke-Checked {
    cmake -S "$RepoRoot\plugins\gstreamer" -B $BuildGst -DCMAKE_BUILD_TYPE=Release `
        "-DGSTREAMER_ROOT=$GstRoot" "-DCU264_LIB=$StaticLibAbs"
}
Invoke-Checked { cmake --build $BuildGst --config Release --parallel }
$GstPluginDll = Join-Path $BuildGst "Release\gstcu264.dll"

$GstDeps = (dumpbin /nologo /dependents $GstPluginDll) | Out-String
Write-Host $GstDeps
if ($GstDeps -split "\r?\n" | Where-Object { $_.Trim().ToLower() -eq "cu264.dll" }) {
    throw "gstcu264.dll must be standalone (unexpected dependency on cu264.dll)"
}

$PrevPath = $env:PATH
try {
    $env:PATH = "$GstBin;$PrevPath"
    $env:GST_PLUGIN_SYSTEM_PATH_1_0 = "$GstRoot\lib\gstreamer-1.0"
    $env:GST_PLUGIN_PATH = (Split-Path $GstPluginDll -Parent)
    foreach ($elem in @("cu264enc", "cu264dec")) {
        Invoke-Checked { & $GstInspect.FullName $elem | Out-Null }
        Write-Host "[PASS] Windows gst-inspect-1.0 $elem OK"
    }
} finally {
    $env:PATH = $PrevPath
    Remove-Item Env:GST_PLUGIN_SYSTEM_PATH_1_0 -ErrorAction SilentlyContinue
    Remove-Item Env:GST_PLUGIN_PATH -ErrorAction SilentlyContinue
}

if ($OutPluginsDir) {
    New-Item -ItemType Directory -Force -Path $OutPluginsDir | Out-Null
    Copy-Item $ObsPluginDll (Join-Path $OutPluginsDir "obs-cu264.dll") -Force
    Copy-Item $GstPluginDll (Join-Path $OutPluginsDir "gstcu264.dll") -Force
    Write-Host "Copied standalone Windows plugins to $OutPluginsDir"
}
