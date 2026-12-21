# Test kodu CPU na danych syntetycznych i 50 tys. wektorach dbpedii (kompilacja, poprawnosc, pierwsze pomiary).
# Uruchom z dowolnego katalogu (cmd lub PowerShell; Windows, Visual Studio 2022, CUDA 12.x):
#   powershell -ExecutionPolicy Bypass -File scripts\windows\run_tests.ps1
# Wynik trafia do data\log_tests.txt

$ErrorActionPreference = "Continue"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$log = "$repo\data\log_tests.txt"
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

Step "Srodowisko" {
    git --version
    "CMake: $cmake"
    & $cmake --version
    & $py --version
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    Get-CimInstance Win32_Processor | ForEach-Object { "CPU: $($_.Name), rdzenie: $($_.NumberOfCores), watki: $($_.NumberOfLogicalProcessors)" }
    "RAM: $([math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)) GB"
    "Wolne na C: $([math]::Round((Get-PSDrive C).Free / 1GB, 1)) GB"
}

Set-Location $repo
$bin = "$repo\build\Release"

Step "Konfiguracja CMake" { & $cmake -S . -B build -G "Visual Studio 17 2022" -A x64 }
Step "Kompilacja" { & $cmake --build build --config Release -- /m /v:minimal }
if (-not (Test-Path "$bin\bf_cpu.exe")) {
    "`nKompilacja sie nie udala - przerywam." | Tee-Object -FilePath $log -Append
    exit 1
}
Step "Pakiety Python" { & $py -m pip install -q -r scripts\requirements.txt }

Step "Dane syntetyczne" { & $py -u scripts\make_synthetic.py --out data\synth --n 20000 --nq 100 }
Step "bf_cpu (synt.)" { & "$bin\bf_cpu.exe" --base data\synth\base.fbin --queries data\synth\queries.fbin --out data\synth\gt.ibin }
Step "Sprawdzenie w NumPy (synt.)" { & $py -u scripts\verify_gt.py --base data\synth\base.fbin --queries data\synth\queries.fbin --ids data\synth\gt.ibin --m 100 }
Step "bf_cpu 1 watek (synt.)" { & "$bin\bf_cpu.exe" --base data\synth\base.fbin --queries data\synth\queries.fbin --gt data\synth\gt.ibin --threads 1 }
Step "ivf_cpu (synt.)" { & "$bin\ivf_cpu.exe" --base data\synth\base.fbin --queries data\synth\queries.fbin --gt data\synth\gt.ibin --nlist 128 --iters 10 --nprobe 1,2,4,128 }

Step "Dane dbpedia 50k" { & $py -u scripts\prepare_dbpedia.py --n-base 50000 --n-queries 1000 --out data\dbp50k --cache-dir data\hf_cache }
Step "bf_cpu (dbpedia 50k)" { & "$bin\bf_cpu.exe" --base data\dbp50k\base.fbin --queries data\dbp50k\queries.fbin --out data\dbp50k\gt.ibin --csv data\results_test.csv }
Step "Sprawdzenie w NumPy (dbpedia 50k)" { & $py -u scripts\verify_gt.py --base data\dbp50k\base.fbin --queries data\dbp50k\queries.fbin --ids data\dbp50k\gt.ibin --m 100 }
Step "ivf_cpu (dbpedia 50k)" { & "$bin\ivf_cpu.exe" --base data\dbp50k\base.fbin --queries data\dbp50k\queries.fbin --gt data\dbp50k\gt.ibin --nlist 256 --iters 20 --nprobe 1,2,4,8,16,32,64,256 --csv data\results_test.csv }

"`n===== KONIEC =====" | Tee-Object -FilePath $log -Append
