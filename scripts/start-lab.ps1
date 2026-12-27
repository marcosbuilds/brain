param(
  [switch]$NoStartBrowser
)

$Host.UI.RawUI.WindowTitle = 'Brain Lab - NVIDIA'

$brainPath = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workspaceCandidate = (Resolve-Path (Join-Path $brainPath '..\..')).Path
$workspaceRoot = if (Test-Path (Join-Path $workspaceCandidate 'products')) { $workspaceCandidate } else { $brainPath }
$pythonPath = Join-Path $workspaceRoot 'local\venvs\brain\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
  throw 'O ambiente Python local do Brain não foi encontrado.'
}

$oldPythonPath = $env:PYTHONPATH
try {
  $env:PYTHONPATH = if ([string]::IsNullOrWhiteSpace($oldPythonPath)) { $brainPath } else { "$brainPath;$oldPythonPath" }
  Set-Location -LiteralPath $brainPath
  if ($NoStartBrowser) {
    & $pythonPath -m lab.terminal --no-start-browser
  } else {
    & $pythonPath -m lab.terminal
  }
  if ($LASTEXITCODE -ne 0) {
    throw "O terminal de laboratório encerrou com código $LASTEXITCODE."
  }
} finally {
  $env:PYTHONPATH = $oldPythonPath
}
