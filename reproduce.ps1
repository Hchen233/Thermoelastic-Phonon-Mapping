param(
    [ValidateSet('test', 'evaluate', 'train')]
    [string]$Mode = 'test'
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if ($Mode -eq 'test') {
        python test_project.py
        if ($LASTEXITCODE -ne 0) { throw 'Project validation failed' }
    } elseif ($Mode -eq 'evaluate') {
        python evaluate.py --check-phonon
        if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
    } else {
        python train_phonon.py
        if ($LASTEXITCODE -ne 0) { throw 'Phonon training failed' }
        python train_marmousi13.py --q-model-dir artifacts/retrained_phonon
        if ($LASTEXITCODE -ne 0) { throw 'Marmousi13 training failed' }
        python evaluate.py --model-dir artifacts/retrained_marmousi13 --q-model-dir artifacts/retrained_phonon --check-phonon --output artifacts/retrained_evaluation
        if ($LASTEXITCODE -ne 0) { throw 'Trained-model evaluation failed' }
    }
} finally {
    Pop-Location
}
