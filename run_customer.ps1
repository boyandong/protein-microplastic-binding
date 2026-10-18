param([int]$Port = 8765)
$taskRoot = $PSScriptRoot
$taskPreviousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $taskRoot 'src'
    python -B -m psbinder serve --port $Port
} finally {
    $env:PYTHONPATH = $taskPreviousPythonPath
}
