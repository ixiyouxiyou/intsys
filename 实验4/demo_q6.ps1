param(
    [Parameter(Mandatory)]
    [ValidateSet(3, 15)]
    [int]$Limit
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv/Scripts/python.exe'
$demo = Join-Path $env:TEMP ('lr4-q6-' + [guid]::NewGuid().ToString('N'))

git clone --quiet --local $repo $demo
if ($LASTEXITCODE -ne 0) { throw 'Could not create the demo copy.' }
$lab = Join-Path $demo (Split-Path -Leaf $PSScriptRoot)

if ($Limit -eq 3) {
    $scriptPath = Join-Path $lab 'agent.py'
    $code = [IO.File]::ReadAllText($scriptPath)
    foreach ($pair in @(
        @{ Old = "'max_tool_calls':15"; New = "'max_tool_calls':3" }
        @{ Old = 'tools_used<15'; New = 'tools_used<3' }
        @{ Old = 'tools_used>=15'; New = 'tools_used>=3' }
        @{ Old = "      f=byname[step['tool']];"; New = "      if tools_used>=3:failure='max_tools';break`n      f=byname[step['tool']];" }
    )) {
        if (-not $code.Contains($pair.Old)) { throw "Expected code missing: $($pair.Old)" }
        $code = $code.Replace($pair.Old, $pair.New)
    }
    [IO.File]::WriteAllText($scriptPath, $code)
    git -C $lab add -- agent.py
    if ($LASTEXITCODE -ne 0) { throw 'Could not stage the demo copy.' }
    git -C $lab -c user.name='LR4 Demo' -c user.email='lr4-demo@example.invalid' -c commit.gpgsign=false commit --quiet -m 'Set LR4 demo tool limit to three'
    if ($LASTEXITCODE -ne 0) { throw 'Could not commit the demo copy.' }
}

Write-Host "Running 10 development tasks with a tool limit of $Limit."
Push-Location $lab
try {
    & $python .\agent.py dev
    if ($LASTEXITCODE -ne 0) { throw 'LR4 exited before completing the run.' }
} finally {
    Pop-Location
}

$run = Get-ChildItem -LiteralPath (Join-Path $lab 'runs') -Directory -Filter 'agent-dev-*' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
$trace = Join-Path $run.FullName 'traces.jsonl'
$rows = @(Get-Content -LiteralPath $trace -Encoding utf8 | ForEach-Object { $_ | ConvertFrom-Json })
$rows | Select-Object task_id, strategy, success, tool_calls, failure_reason | Format-Table -AutoSize
foreach ($group in ($rows | Group-Object strategy)) {
    $successes = @($group.Group | Where-Object { $_.success -eq $true }).Count
    Write-Host "$($group.Name): $successes/$($group.Count) succeeded"
}
Write-Host "Trace: $trace"
