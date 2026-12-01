# Own the native process handle through exit-code and log collection on Windows PowerShell 5.1.
function Invoke-RuntimeProcess {
    param(
        [Parameter(Mandatory=$true)][string]$FilePath,
        [Parameter(Mandatory=$true)][string]$Arguments,
        [Parameter(Mandatory=$true)][string]$WorkingDirectory,
        [Parameter(Mandatory=$true)][string]$LogPrefix,
        [scriptblock]$OnPoll
    )
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $FilePath
    $info.Arguments = $Arguments
    $info.WorkingDirectory = $WorkingDirectory
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = New-Object System.Text.UTF8Encoding($false)
    $info.StandardErrorEncoding = New-Object System.Text.UTF8Encoding($false)
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $info
    try {
        if (-not $proc.Start()) { throw 'Unable to start the dependency process.' }
        # Drain both pipes while the process runs; uv reports normal progress on stderr.
        $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
        $stderrTask = $proc.StandardError.ReadToEndAsync()
        while (-not $proc.HasExited) {
            if ($OnPoll) { & $OnPoll | Out-Null }
            Start-Sleep -Milliseconds 100
        }
        $proc.WaitForExit()
        $nativeExitCode = $proc.ExitCode
        $stdoutText = $stdoutTask.GetAwaiter().GetResult()
        $stderrText = $stderrTask.GetAwaiter().GetResult()
        $utf8 = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText($LogPrefix + '-output.log', $stdoutText, $utf8)
        [System.IO.File]::WriteAllText($LogPrefix + '-error.log', $stderrText, $utf8)
        if ($null -eq $nativeExitCode) { throw 'The dependency process exit code could not be read.' }
        if ($nativeExitCode -ne 0) {
            $logName = [System.IO.Path]::GetFileName($LogPrefix) + '-error.log'
            throw "Process failed (exit code $nativeExitCode). See logs/$logName."
        }
        return $nativeExitCode
    } finally {
        $proc.Dispose()
    }
}
