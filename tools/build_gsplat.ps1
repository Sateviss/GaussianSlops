# Build gsplat with its CUDA kernels for the worker env (Windows).
# Needs Visual Studio Build Tools (C++ workload) and the NVIDIA CUDA Toolkit.
#
#   powershell -ExecutionPolicy Bypass -File tools\build_gsplat.ps1 [-Python <python.exe>] [-Version 1.5.3]
#   powershell -ExecutionPolicy Bypass -File tools\build_gsplat.ps1 -Git <repo url> -Ref <commit>
#
# The source (PyPI sdist or a git commit) is built with setup.py in tmp\build. setup.py pins nvcc to -std=c++17;
# torch >= 2.10 headers need C++20, so that flag is raised.
param(
    [string]$Python = "$PSScriptRoot\..\tmp\worker-venv\Scripts\python.exe",
    [string]$Version = "1.5.3",
    [string]$Git = "",
    [string]$Ref = ""
)
$ErrorActionPreference = 'Stop'
$Python = (Resolve-Path $Python).Path
$build = Join-Path (Resolve-Path "$PSScriptRoot\..\tmp") "build"
New-Item -ItemType Directory -Force $build | Out-Null

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio C++ build tools not found' }
# Import the vcvars64 environment (cl.exe, link.exe, INCLUDE, LIB) into this process.
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
}
if (-not $env:CUDA_HOME) {
    $env:CUDA_HOME = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
    if (-not $env:CUDA_HOME) { throw 'CUDA Toolkit not found (CUDA_PATH is not set)' }
}
$env:CUDA_PATH = $env:CUDA_HOME
$env:PATH = "$env:CUDA_HOME\bin;$(Split-Path $Python);$env:PATH"   # nvcc and ninja
if (-not $env:TORCH_CUDA_ARCH_LIST) {
    $env:TORCH_CUDA_ARCH_LIST = & $Python -c "import torch;c=torch.cuda.get_device_capability();print(f'{c[0]}.{c[1]}')"
}
# CUDA 13 keeps CCCL (cuda/std/...) in include\cccl, which nvcc adds by itself and cl.exe does not.
if (Test-Path "$env:CUDA_HOME\include\cccl") { $env:INCLUDE = "$env:CUDA_HOME\include\cccl;$env:INCLUDE" }
# CUDA 13's CCCL headers refuse MSVC's traditional preprocessor.
# -split-compile=0 runs nvcc's optimiser for one file on all cores: a few gsplat kernels (FromWorld3DGS*Fwd)
# take over 30 minutes on one core otherwise.
$env:NVCC_APPEND_FLAGS = (("$env:NVCC_APPEND_FLAGS -Xcompiler /Zc:preprocessor -split-compile=0").Trim())
$env:CL = "/Zc:preprocessor"
$env:DISTUTILS_USE_SDK = "1"
if (-not $env:MAX_JOBS) { $env:MAX_JOBS = "8" }

if ($Git) {
    $name = "gsplat-" + ($(if ($Ref) { $Ref.Substring(0, [Math]::Min(10, $Ref.Length)) } else { "head" }))
    $src = Join-Path $build $name
    # Drives without ownership records (exFAT, some NTFS mounts) trip git's safe.directory check: trust only
    # this clone, only for these commands.
    $trust = "safe.directory=$($src -replace '\\', '/')"
    if (-not (Test-Path $src)) { git clone --quiet $Git $src; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
    if ($Ref) { git -c $trust -C $src checkout --quiet $Ref; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
    git -c $trust -c "safe.directory=*" -C $src submodule update --init --recursive --quiet
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
} else {
    $src = Join-Path $build "gsplat-$Version"
    & $Python -c @"
import json, tarfile, urllib.request, pathlib, sys
build = pathlib.Path(sys.argv[1])
meta = json.load(urllib.request.urlopen('https://pypi.org/pypi/gsplat/$Version/json'))
url = next(u['url'] for u in meta['urls'] if u['packagetype'] == 'sdist')
tgz = build / url.rsplit('/', 1)[1]
if not tgz.exists(): urllib.request.urlretrieve(url, tgz)
with tarfile.open(tgz) as t: t.extractall(build, filter='data')
"@ $build
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
$setup = Join-Path $src "setup.py"
(Get-Content $setup -Raw).Replace('"-std=c++17"', '"-std=c++20"') | Set-Content $setup -NoNewline -Encoding utf8

Write-Host "Building gsplat from $src : CUDA_HOME=$env:CUDA_HOME arch=$env:TORCH_CUDA_ARCH_LIST jobs=$env:MAX_JOBS"
& $Python -m pip install --no-build-isolation --no-deps --force-reinstall $src
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Push-Location $env:TEMP
& $Python -c "import gsplat;from gsplat.cuda._backend import _C;print('gsplat', gsplat.__version__, 'kernels:', 'OK' if _C is not None else 'MISSING')"
$code = $LASTEXITCODE
Pop-Location
exit $code
