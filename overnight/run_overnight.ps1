<#
Runs Claude Code unattended on overnight/OVERNIGHT_TASK.md and restarts it until overnight/STATUS.md says DONE.

- Each round is a fresh `claude -p` session in auto permission mode. The sessions share their memory through
  overnight/STATUS.md, which the task brief tells Claude to keep up to date.
- When a round stops on a usage limit ("You've hit your session limit - resets 3:45pm"), the script sleeps until
  that time (+3 min) and starts again. If no reset time can be read, it retries every 30 minutes.
- When Claude ends a round while a training job runs in the background, the script waits IdleWaitMinutes and
  starts a new round, which checks on the job.
- Keeps the PC awake while it runs (the screen may still turn off). Locking the screen is fine; logging off,
  shutting down or a Windows Update restart stops it.

Start it from the repo root:
    powershell -ExecutionPolicy Bypass -File overnight\run_overnight.ps1
Logs: overnight\logs\wrapper.log (one line per event) and overnight\logs\run_*.jsonl (each Claude round).
#>
param(
    [double]$MaxHours = 40,           # give up after this many hours in total
    [int]$IdleWaitMinutes = 10,       # pause between rounds when Claude ended normally
    [int]$MaxQuickFailures = 8,       # stop after this many rounds in a row that die within 2 minutes
    [string]$Model = "",              # optional, e.g. a model name; empty = your default model
    [string]$ClaudeExe = "claude"
)

$ErrorActionPreference = "Continue"
$RepoDir = Split-Path -Parent $PSScriptRoot
Set-Location $RepoDir
$LogDir = Join-Path $RepoDir "overnight\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$WrapLog = Join-Path $LogDir "wrapper.log"
$StatusFile = Join-Path $RepoDir "overnight\STATUS.md"
$LockFile = Join-Path $LogDir "wrapper.lock"

function Write-WrapLog([string]$msg) {
    $line = "{0:yyyy-MM-dd HH:mm:ss}  {1}" -f (Get-Date), $msg
    Write-Host $line
    Add-Content -Path $WrapLog -Value $line -Encoding utf8
}

function Test-TaskDone {
    if (-not (Test-Path $StatusFile)) { return $false }
    $first = Get-Content -Path $StatusFile -TotalCount 1
    return ([string]$first -match '^\s*STATUS:\s*DONE')
}

function Get-ResetTime([string]$text) {
    # "resets 3:45pm", "resets 4pm", "resets Mon 12:00am" -> next matching local time
    $m = [regex]::Match($text, '(?i)resets\s+(?:(mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)')
    if (-not $m.Success) { return $null }
    $hour = [int]$m.Groups[2].Value % 12
    if ($m.Groups[4].Value -ieq 'pm') { $hour += 12 }
    $minute = 0
    if ($m.Groups[3].Success) { $minute = [int]$m.Groups[3].Value }
    $now = Get-Date
    $t = $now.Date.AddHours($hour).AddMinutes($minute)
    if ($m.Groups[1].Success) {
        $days = @{ sun = 0; mon = 1; tue = 2; wed = 3; thu = 4; fri = 5; sat = 6 }
        $target = $days[$m.Groups[1].Value.ToLower()]
        $t = $t.AddDays(($target - [int]$now.DayOfWeek + 7) % 7)
        if ($t -le $now) { $t = $t.AddDays(7) }
    } elseif ($t -le $now) {
        $t = $t.AddDays(1)
    }
    return $t
}

function Wait-Until([datetime]$until, [string]$why) {
    Write-WrapLog ("waiting until {0:yyyy-MM-dd HH:mm} ({1})" -f $until, $why)
    while ((Get-Date) -lt $until) {
        $left = ($until - (Get-Date)).TotalSeconds
        Start-Sleep -Seconds ([int][math]::Max(1, [math]::Min(300, $left)))
    }
}

# --- single instance -------------------------------------------------------------------------
if (Test-Path $LockFile) {
    $oldPid = [int](Get-Content -Path $LockFile -TotalCount 1)
    if (Get-Process -Id $oldPid -ErrorAction SilentlyContinue) {
        Write-Host "Another copy of this script is already running (PID $oldPid). Exiting."
        exit 1
    }
}
Set-Content -Path $LockFile -Value $PID -Encoding ascii

# --- keep the PC awake (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) -------------------------------------
Add-Type -Namespace Overnight -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
[Overnight.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null

if (-not (Get-Command $ClaudeExe -ErrorAction SilentlyContinue)) {
    Write-WrapLog "cannot find '$ClaudeExe' on PATH - install Claude Code first. Stopping."
    Remove-Item -Path $LockFile -ErrorAction SilentlyContinue
    exit 1
}

$Prompt = 'Read overnight/OVERNIGHT_TASK.md in this folder and follow it exactly. You are running unattended overnight: ' +
          'nobody will answer, so never ask questions or wait for input. Start with its section 0 (read overnight/STATUS.md).'
$Deadline = (Get-Date).AddHours($MaxHours)
$round = 0
$quickFails = 0
Write-WrapLog "started in $RepoDir (deadline $($Deadline.ToString('yyyy-MM-dd HH:mm')))"

try {
    while ($true) {
        if (Test-TaskDone) { Write-WrapLog "STATUS.md says DONE - finished."; break }
        if ((Get-Date) -ge $Deadline) { Write-WrapLog "reached MaxHours ($MaxHours h) - stopping."; break }

        $round++
        $runLog = Join-Path $LogDir ("run_{0:yyyyMMdd_HHmmss}.jsonl" -f (Get-Date))
        $claudeArgs = @("-p", $Prompt, "--permission-mode", "auto", "--output-format", "stream-json", "--verbose")
        if ($Model) { $claudeArgs += @("--model", $Model) }
        Write-WrapLog "round $round starting -> $runLog"
        $start = Get-Date
        & $ClaudeExe @claudeArgs 2>&1 | ForEach-Object { "$_" } | Out-File -FilePath $runLog -Encoding utf8
        $code = $LASTEXITCODE
        $minutes = ((Get-Date) - $start).TotalMinutes
        Write-WrapLog ("round {0} ended after {1:N1} min, exit code {2}" -f $round, $minutes, $code)

        if (Test-TaskDone) { Write-WrapLog "STATUS.md says DONE - finished."; break }

        $tail = ""
        if (Test-Path $runLog) { $tail = (Get-Content -Path $runLog -Tail 60) -join "`n" }
        if ($tail -match "(?i)(hit your \w+ limit|usage limit|limit reached|rate limit)") {
            $quickFails = 0
            $reset = Get-ResetTime $tail
            if ($reset) {
                $wake = $reset.AddMinutes(3)
                if ($wake -gt $Deadline) { Write-WrapLog "limit resets after the deadline ($reset) - stopping."; break }
                Wait-Until $wake "usage limit, resets $($reset.ToString('ddd HH:mm'))"
            } else {
                Wait-Until ((Get-Date).AddMinutes(30)) "usage limit, reset time not found - retrying in 30 min"
            }
            continue
        }

        if ($minutes -lt 2) {
            $quickFails++
            if ($quickFails -ge $MaxQuickFailures) {
                Write-WrapLog "$quickFails rounds in a row failed within 2 minutes - stopping. Check the last run log."
                break
            }
            $pause = [math]::Min(30, [math]::Pow(2, $quickFails))
            Wait-Until ((Get-Date).AddMinutes($pause)) "round failed quickly ($quickFails in a row)"
            continue
        }

        $quickFails = 0
        Wait-Until ((Get-Date).AddMinutes($IdleWaitMinutes)) "round ended; checking again"
    }
}
finally {
    [Overnight.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null   # ES_CONTINUOUS: allow sleep again
    Remove-Item -Path $LockFile -ErrorAction SilentlyContinue
    Write-WrapLog "wrapper exited"
}
