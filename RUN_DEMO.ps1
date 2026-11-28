# Windows PowerShell 5.1 / PowerShell 7. Uses the existing environment only.
[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$NoBrowser
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$demoRoot = $PSScriptRoot
$demoPython = Join-Path $demoRoot '.venv_v25_trial\Scripts\python.exe'
$demoApp = Join-Path $demoRoot 'experiments\v29_video_ab_demo\app.py'
$demoPort = 8519
$demoExit = 1
$demoLock = $null
$demoOwnsLock = $false
$demoPushed = $false

function Test-DemoPortBusy {
    return @([System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
        Where-Object { $_.Port -eq $demoPort }).Count -gt 0
}

try {
    if (-not (Test-Path -LiteralPath $demoPython -PathType Leaf)) {
        throw "Missing Python environment: $demoPython. Restore .venv_v25_trial; this launcher does not install packages or download models."
    }
    if (-not (Test-Path -LiteralPath $demoApp -PathType Leaf)) {
        throw "Missing demo app: $demoApp"
    }
    # Prevent two launcher instances from racing to start on the same port (CheckOnly stays read-only).
    $blockLaunch = $false
    if (-not $CheckOnly) {
        $demoLock = New-Object System.Threading.Mutex($false, 'Local\HelmetV29DemoPort8519')
        try { $demoOwnsLock = $demoLock.WaitOne(0) }
        catch [System.Threading.AbandonedMutexException] { $demoOwnsLock = $true }
        if (-not $demoOwnsLock) {
            Write-Warning 'Another RUN_DEMO launcher is active. No duplicate server was started. Open http://localhost:8519 or stop the earlier launcher with Ctrl+C.'
            $demoExit = 2
            $blockLaunch = $true
        }
        elseif (Test-DemoPortBusy) {
            Write-Warning 'Port 8519 is already in use. No new process was started. If this is the demo, open http://localhost:8519. Otherwise stop the owning application first; this script does not kill processes.'
            $demoExit = 2
            $blockLaunch = $true
        }
    }
    if (-not $blockLaunch) {
        Push-Location -LiteralPath $demoRoot
        $demoPushed = $true
        $demoYoloCfg = Join-Path $demoRoot 'reports\v29_video_ab_demo\runtime\ultralytics'
        if (-not (Test-Path -LiteralPath $demoYoloCfg)) {
            New-Item -ItemType Directory -Path $demoYoloCfg -Force | Out-Null
        }
        if (-not $env:YOLO_CONFIG_DIR) {
            $env:YOLO_CONFIG_DIR = $demoYoloCfg
        }
        $demoPreflight = @'
import ast, sys, pathlib, importlib
root = pathlib.Path.cwd()
sys.path.insert(0, str(root / 'experiments/v29_video_ab_demo'))
for name in ['streamlit', 'av', 'cv2', 'numpy', 'PIL', 'yaml', 'torch', 'torchvision', 'ultralytics', 'lap']:
    importlib.import_module(name)
import torch
import engine
import image_demo
from runtime import (
    backend,
    MODEL_PATHS,
    MODEL_HASHES,
    SELECTABLE_MODELS,
    COMPARE_MODELS,
    DEFAULT_MODEL,
    format_model_label,
)
from src.detector.detect import HelmetDetector, FIVE_CLASS_NAMES

assert DEFAULT_MODEL == 'V25', 'Default model must remain V25'
assert SELECTABLE_MODELS == ('V25', 'EXP2', 'EXP3', 'PILOT_C'), f'Unexpected selectable models: {SELECTABLE_MODELS}'
assert COMPARE_MODELS == ('V25', 'EXP2', 'EXP3'), f'Compare models must remain V25/EXP2/EXP3: {COMPARE_MODELS}'
assert 'PILOT_C' in MODEL_PATHS and 'PILOT_C' in MODEL_HASHES and 'PILOT_C' in engine.MODEL_HASHES
assert 'PILOT_C' in format_model_label('PILOT_C')

app_text = (root / 'experiments/v29_video_ab_demo/app.py').read_text(encoding='utf-8')
app_names = {n.id for n in ast.walk(ast.parse(app_text)) if isinstance(n, ast.Name)}
assert {'SELECTABLE_MODELS', 'COMPARE_MODELS'}.issubset(app_names), 'Sidebar/video UI must read SELECTABLE_MODELS and COMPARE_MODELS'

for key in MODEL_PATHS:
    problems = backend.backend_diagnostics(key)
    if problems:
        raise RuntimeError('; '.join(problems))
    checksum = backend.verify_checkpoint(key)
    print(f'{key}: checkpoint SHA-256 PASS ({checksum[:12]}...)', flush=True)

for path in [backend.HEAD_WEIGHTS, backend.RECOVERY_WEIGHTS]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'Required TV2/COCO weights missing: {path}')

probe_device = '0' if torch.cuda.is_available() else 'cpu'
pilot_detector = HelmetDetector(
    MODEL_PATHS['PILOT_C'],
    class_names=FIVE_CLASS_NAMES,
    imgsz=640,
    device=probe_device,
)
loaded_pilot = pilot_detector._load_model()
assert [loaded_pilot.names[i] for i in range(5)] == [FIVE_CLASS_NAMES[i] for i in range(5)]
print(f'PILOT_C: pipeline detector load PASS ({probe_device}, 5 classes verified)', flush=True)

print(f'Python {sys.version.split()[0]} | CUDA: {torch.cuda.is_available()}', flush=True)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), flush=True)
else:
    print('CUDA unavailable: select CPU in the sidebar. CPU inference is slower.', flush=True)
print('PREFLIGHT PASS. No training, model download or checkpoint modification.', flush=True)
'@
        $demoPreflight | & $demoPython -B -X utf8 -
        if ($LASTEXITCODE -ne 0) {
            throw 'Preflight failed. Read the error above; no Streamlit process was started.'
        }
        if ($CheckOnly) {
            if (Test-DemoPortBusy) { Write-Host 'Port 8519 is occupied (existing server untouched); CheckOnly did not start a server.' }
            $demoExit = 0
        }
        elseif (Test-DemoPortBusy) {
            Write-Warning 'Port 8519 became occupied during preflight. No duplicate server was started.'
            $demoExit = 2
        }
        else {
            Write-Host 'Starting V29 video demo: http://localhost:8519'
            Write-Host 'Keep this terminal open. Press Ctrl+C here to stop. V25 remains the default (selectable: V25, EXP2, EXP3, PILOT_C).'
            $demoHeadless = if ($NoBrowser) { 'true' } else { 'false' }
            & $demoPython -B -m streamlit run $demoApp --server.address 127.0.0.1 --server.port 8519 --server.headless $demoHeadless --server.fileWatcherType none --server.maxUploadSize 1024 --browser.serverAddress localhost --browser.gatherUsageStats false
            $demoExit = $LASTEXITCODE
        }
    }
}
catch {
    Write-Warning $_.Exception.Message
    $demoExit = 1
}
finally {
    if ($demoPushed) { Pop-Location }
    if ($demoOwnsLock) { $demoLock.ReleaseMutex() }
    if ($null -ne $demoLock) { $demoLock.Dispose() }
}
exit $demoExit
