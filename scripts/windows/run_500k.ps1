# Pelne porownanie na 500 tys. wektorow: brute-force i IVF, CPU i GPU.
# Uruchom z dowolnego katalogu (cmd lub PowerShell; Windows, Visual Studio 2022, CUDA 12.x):
#   powershell -ExecutionPolicy Bypass -File scripts\windows\run_500k.ps1
# Wynik trafia do data\log_500k.txt

$ErrorActionPreference = "Continue"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$log = "$repo\data\log_500k.txt"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

$py = "python"
if (Get-Command py -ErrorAction SilentlyContinue) { $py = "py" }

# CMake wbudowany w Visual Studio (szukany przez vswhere, wiec nie trzeba Developer PowerShell)
$cmake = "cmake"
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $found = & $vswhere -latest -products * -find "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" | Select-Object -First 1
        if ($found) { $cmake = $found }
    }
}
# Gdy Visual Studio nie ma skladnika CMake: CMake z pip (dziala z generatorem Visual Studio)
if ($cmake -eq "cmake" -and -not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    & $py -m pip install -q cmake 2>&1 | Out-Null
    $cmakeDir = & $py -c "import cmake; print(cmake.CMAKE_BIN_DIR)"
    if ($cmakeDir -and (Test-Path "$cmakeDir\cmake.exe")) { $cmake = "$cmakeDir\cmake.exe" }
}

New-Item -ItemType Directory -Force "$repo\data" | Out-Null
if (Test-Path $log) { Remove-Item $log }

function Step($name, [scriptblock]$cmd) {
    "`n===== $name =====" | Tee-Object -FilePath $log -Append
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $global:LASTEXITCODE = 0
    & $cmd 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    "[kod wyjscia: $LASTEXITCODE, czas: $([math]::Round($sw.Elapsed.TotalSeconds, 1)) s]" | Tee-Object -FilePath $log -Append
}

Set-Location $repo
$bin = "$repo\build\Release"

Step "Konfiguracja CMake" { & $cmake -S . -B build -G "Visual Studio 17 2022" -A x64 }
Step "Kompilacja" { & $cmake --build build --config Release -- /m /v:minimal }
if (-not (Test-Path "$bin\ivf_gpu.exe")) {
    "`nNie powstal ivf_gpu.exe - przerywam." | Tee-Object -FilePath $log -Append
    exit 1
}

Step "Pakiety Python" { & $py -m pip install -q -r scripts\requirements.txt }

# Szybka kontrola IVF na GPU na 50 tys. (przy nprobe = nlist recall musi wyjsc 1.0)
if (Test-Path "data\dbp50k\gt.ibin") {
    Step "ivf_gpu (dbpedia 50k)" { & "$bin\ivf_gpu.exe" --base data\dbp50k\base.fbin --queries data\dbp50k\queries.fbin --gt data\dbp50k\gt.ibin --nlist 256 --iters 20 --nprobe 1,2,4,8,16,32,64,256 }
}

if (-not (Test-Path "data\base.fbin")) {
    Step "Dane dbpedia 500k" { & $py -u scripts\prepare_dbpedia.py --out data --cache-dir data\hf_cache }
}
if (-not (Test-Path "data\gt_500k.ibin")) {
    Step "Ground truth (bf_cpu, 500k)" { & "$bin\bf_cpu.exe" --base data\base.fbin --queries data\queries.fbin --out data\gt_500k.ibin --csv data\results.csv }
}
Step "Sprawdzenie w NumPy" { & $py -u scripts\verify_gt.py --base data\base.fbin --queries data\queries.fbin --ids data\gt_500k.ibin --m 20 }
Step "bf_gpu (500k)" { & "$bin\bf_gpu.exe" --base data\base.fbin --queries data\queries.fbin --gt data\gt_500k.ibin --csv data\results.csv }
Step "ivf_gpu (500k, nlist 1024)" { & "$bin\ivf_gpu.exe" --base data\base.fbin --queries data\queries.fbin --gt data\gt_500k.ibin --nlist 1024 --iters 20 --nprobe 1,2,4,8,16,32,64,128 --csv data\results.csv }
Step "ivf_cpu (500k, nlist 1024)" { & "$bin\ivf_cpu.exe" --base data\base.fbin --queries data\queries.fbin --gt data\gt_500k.ibin --nlist 1024 --iters 20 --nprobe 1,2,4,8,16,32,64,128 --csv data\results.csv }

"`n===== KONIEC =====" | Tee-Object -FilePath $log -Append
