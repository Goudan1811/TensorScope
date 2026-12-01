param([switch]$Capture)
# Private runtime installer. Downloads live only in an automatically removed temp folder.
Add-Type -AssemblyName System.Windows.Forms
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimeRoot = Join-Path $projectRoot '.runtime'
$logRoot = Join-Path $projectRoot 'logs'
New-Item -ItemType Directory -Force -Path $runtimeRoot,$logRoot | Out-Null
$form = New-Object System.Windows.Forms.Form
$form.Text = 'TensorScope - Runtime setup'
$form.Size = New-Object System.Drawing.Size(650,420)
$form.StartPosition = 'CenterScreen'
$label = New-Object System.Windows.Forms.Label
$label.Text = 'Install private Python dependencies. Your system Python stays unchanged.'
$label.SetBounds(20,20,600,45)
$box = New-Object System.Windows.Forms.TextBox
$box.Multiline = $true; $box.ReadOnly = $true; $box.ScrollBars = 'Vertical'
$box.SetBounds(20,70,600,260)
$button = New-Object System.Windows.Forms.Button
$button.Text = 'Install'; $button.SetBounds(460,340,150,32)
$form.Controls.AddRange(@($label,$box,$button))
function Show-Progress([string]$message) {
    $box.AppendText($message + [Environment]::NewLine)
    [System.Windows.Forms.Application]::DoEvents()
}
$button.Add_Click({
    $button.Enabled = $false
    $taskTemp = Join-Path ([System.IO.Path]::GetTempPath()) ('TensorScope-setup-' + [Guid]::NewGuid())
    New-Item -ItemType Directory -Path $taskTemp | Out-Null
    try {
        $pythonDir = Join-Path $runtimeRoot 'python'
        $pythonExe = Join-Path $pythonDir 'python.exe'
        if (-not (Test-Path -LiteralPath $pythonExe)) {
            Show-Progress 'Downloading private CPython 3.11 (Windows x64)...'
            $pythonZip = Join-Path $taskTemp 'python.zip'
            Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip' -OutFile $pythonZip
            New-Item -ItemType Directory -Force -Path $pythonDir | Out-Null
            Expand-Archive -LiteralPath $pythonZip -DestinationPath $pythonDir
            $site = Join-Path $pythonDir 'Lib/site-packages'
            New-Item -ItemType Directory -Force -Path $site | Out-Null
            Set-Content -LiteralPath (Join-Path $pythonDir 'python311._pth') -Encoding ascii -Value "python311.zip`n.`nLib/site-packages`nimport site"
        }
        Show-Progress 'Downloading the dependency installer...'
        $uvZip = Join-Path $taskTemp 'uv.zip'
        Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/download/0.10.8/uv-x86_64-pc-windows-msvc.zip' -OutFile $uvZip
        Expand-Archive -LiteralPath $uvZip -DestinationPath $taskTemp
        $uvExe = (Get-ChildItem -LiteralPath $taskTemp -Filter uv.exe -Recurse | Select-Object -First 1).FullName
        if (-not $uvExe) { throw 'Dependency installer was not found.' }
        $lock = if ($Capture) { 'requirements-capture-lock.txt' } else { 'requirements-lock.txt' }
        $target = Join-Path $pythonDir 'Lib/site-packages'
        $arguments = 'pip install --no-cache --no-compile-bytecode --link-mode copy --python "' + $pythonExe + '" --target "' + $target + '" -r "' + (Join-Path $projectRoot $lock) + '"'
        if ($Capture) { $arguments += ' --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match' }
        Show-Progress ('Installing ' + $lock + ' (no persistent download cache)...')
        $proc = Start-Process -FilePath $uvExe -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logRoot 'setup-output.log') -RedirectStandardError (Join-Path $logRoot 'setup-error.log')
        while (-not $proc.HasExited) { [System.Windows.Forms.Application]::DoEvents(); Start-Sleep -Milliseconds 150 }
        $proc.WaitForExit()
        if ($proc.ExitCode -ne 0) { throw 'Installation failed. See logs/setup-error.log.' }
        Set-Content -LiteralPath (Join-Path $runtimeRoot 'python-path.txt') -Encoding ascii -Value '.runtime/python/pythonw.exe'
        Show-Progress 'Completed. Close this window and open TensorScope.'
        $label.Text = 'Runtime ready.'
        $button.Text = 'Completed'
    } catch {
        Show-Progress $_.Exception.Message
        $button.Enabled = $true
    } finally {
        # Resolve and check the exact task-owned temp directory before cleanup.
        $resolvedTemp = [System.IO.Path]::GetFullPath($taskTemp)
        $expectedTempParent = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath()).TrimEnd('\') + '\'
        if ($resolvedTemp.StartsWith($expectedTempParent, [StringComparison]::OrdinalIgnoreCase) -and ([System.IO.Path]::GetFileName($resolvedTemp)).StartsWith('TensorScope-setup-')) {
            Remove-Item -LiteralPath $resolvedTemp -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
})
[void]$form.ShowDialog()
