#!/usr/bin/env pwsh
# Thin launcher for `psbinder rank`. Every argument after the input file is
# forwarded verbatim to the Python CLI, so this script never needs updating when
# a new flag is added.
#
#   .\run_ranker.ps1 <input.fasta|csv> [output-dir] [more psbinder rank flags...]
#
# Examples:
#   .\run_ranker.ps1 inputs/query_002.fasta outputs/run_01
#   .\run_ranker.ps1 inputs/query_002.fasta outputs/run_02 --ph 4.8 --ionic-strength-m 0.001 `
#       --polymer PS --form film --functional-group none --no-retrieval
#   .\run_ranker.ps1 inputs/query_001.fasta outputs/run_03 --offline

param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$InputFile,

    # Every remaining token, in order, forwarded verbatim to the Python CLI.
    # Declaring this is required: without it PowerShell refuses to bind extra
    # arguments to a script.
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$bundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

if (Test-Path -LiteralPath $bundledPython) {
    $pythonExe = $bundledPython
    $pythonPrefix = @()
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $pythonExe = "py"
    $pythonPrefix = @("-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonExe = "python"
    $pythonPrefix = @()
} else {
    throw "No usable Python 3 interpreter was found."
}

$forwarded = @()
if ($Rest) { $forwarded = @($Rest) }

# The first forwarded token becomes the output directory unless it is a flag.
$outputDirectory = $null
if ($forwarded.Count -gt 0 -and -not $forwarded[0].StartsWith("-")) {
    $outputDirectory = $forwarded[0]
    if ($forwarded.Count -gt 1) {
        $forwarded = $forwarded[1..($forwarded.Count - 1)]
    } else {
        $forwarded = @()
    }
}
if (-not $outputDirectory) { $outputDirectory = "outputs/latest" }

$env:PYTHONPATH = Join-Path $projectRoot "src"
Push-Location $projectRoot
try {
    & $pythonExe @pythonPrefix -m psbinder rank $InputFile --out-dir $outputDirectory @forwarded
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
