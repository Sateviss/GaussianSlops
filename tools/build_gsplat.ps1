# Build gsplat with its CUDA kernels for the worker env (Windows).
# Needs Visual Studio Build Tools (C++ workload) and the NVIDIA CUDA Toolkit.
# Usage: powershell -ExecutionPolicy Bypass -File tools\build_gsplat.ps1 [-Python path\to\python.exe] [-Version 1.5.3]
#
# Why not `pip install gsplat`: the PyPI wheel JIT-compiles on first use, and its JIT path passes the gcc flag
# -Wno-attributes to MSVC (fails). setup.py handles Windows but pins nvcc to -std=c++17, while torch >= 2.10
# headers need C++20. So: source release, that one flag changed, built with setup.py.
param(
    [string]$Python = "$PSScriptRoot\..\tmp\worker-venv\Scripts\python.exe",
    [string]$Version = "1.5.3"
)
$ErrorActionPreference = 'Stop'
$Python = (Resolve-Path $Python).Path
$build = Join-Path (Resolve-Path "$PSScriptRoot\..\tmp") "build"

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
# CUDA 13's CCCL headers refuse MSVC's traditional preprocessor.
$env:NVCC_APPEND_FLAGS = (("$env:NVCC_APPEND_FLAGS -Xcompiler /Zc:preprocessor").Trim())
$env:CL = "/Zc:preprocessor"
$env:DISTUTILS_USE_SDK = "1"
if (-not $env:MAX_JOBS) { $env:MAX_JOBS = "8" }

# Source release from PyPI, extracted into tmp\build\gsplat-<version>.
$src = Join-Path $build "gsplat-$Version"
& $Python -c @"
import json, tarfile, urllib.request, pathlib, sys
build = pathlib.Path(sys.argv[1]); build.mkdir(parents=True, exist_ok=True)
meta = json.load(urllib.request.urlopen('https://pypi.org/pypi/gsplat/$Version/json'))
url = next(u['url'] for u in meta['urls'] if u['packagetype'] == 'sdist')
tgz = build / url.rsplit('/', 1)[1]
if not tgz.exists(): urllib.request.urlretrieve(url, tgz)
with tarfile.open(tgz) as t: t.extractall(build, filter='data')
import re
src = build / 'gsplat-$Version'
setup = src / 'setup.py'
setup.write_text(setup.read_text().replace('"-std=c++17"', '"-std=c++20"'))
# MSVC mangles top-level const on by-value parameters; nvcc's host pass drops it. Declarations (cl.exe) and
# definitions (nvcc) then name different symbols (LNK2001). By-value parameters without top-level const mangle
# the same on both sides (same fix as gsplat PR #1055, item 4).
types = r'at::Tensor|at::optional<at::Tensor>|std::optional<at::Tensor>|c10::optional<at::Tensor>|uint32_t|int32_t|int64_t|uint64_t|bool|float|double|int'
param = re.compile(r'(^[ \t]*|[(,][ \t]*)const[ \t]+(' + types + r')[ \t]+(\w+)(?=[ \t]*(?:[,)=]|//|/\*|$))', re.M)
changed = 0
for f in (src / 'gsplat' / 'cuda').rglob('*'):
    if f.suffix in ('.h', '.cuh', '.cu', '.cpp'):
        text = f.read_text(encoding='utf-8')
        new = param.sub(lambda m: f'{m.group(1)}{m.group(2)} {m.group(3)}', text)
        if new != text:
            f.write_text(new, encoding='utf-8'); changed += 1
print('source:', src, '| files with by-value const params stripped:', changed)
"@ $build
if ($LASTEXITCODE) { exit $LASTEXITCODE }

Write-Host "Building gsplat $Version : CUDA_HOME=$env:CUDA_HOME arch=$env:TORCH_CUDA_ARCH_LIST jobs=$env:MAX_JOBS"
& $Python -m pip install --no-build-isolation --no-deps --force-reinstall $src
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Push-Location $env:TEMP
& $Python -c "from gsplat.cuda._backend import _C;print('gsplat kernels:', 'OK' if _C is not None else 'MISSING')"
$code = $LASTEXITCODE
Pop-Location
exit $code
