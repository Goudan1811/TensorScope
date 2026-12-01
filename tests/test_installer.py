"""Exercise the installer's native-process helper in Windows PowerShell 5.1."""
import os
from pathlib import Path
import subprocess

import pytest

POWERSHELL = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
HELPER = Path(__file__).resolve().parents[1] / 'scripts/Runtime-Process.ps1'
pytestmark = pytest.mark.skipif(os.name != 'nt' or not POWERSHELL.exists(), reason='Windows installer')


def invoke(tmp_path, body):
    child = tmp_path / 'child with spaces.ps1'
    child.write_text(body, encoding='utf-8')
    quote = lambda p: str(p).replace("'", "''")
    script = tmp_path / 'invoke.ps1'
    script.write_text(f"""$ErrorActionPreference = 'Stop'
. '{quote(HELPER)}'
try {{
    $result = Invoke-RuntimeProcess -FilePath '{quote(POWERSHELL)}' -Arguments '-NoProfile -File "{child}"' -WorkingDirectory '{quote(tmp_path)}' -LogPrefix '{quote(tmp_path / 'native')}'
    [Console]::Write('EXIT=' + $result)
}} catch {{
    [Console]::Error.Write($_.Exception.Message)
    exit 1
}}
""", encoding='utf-8')
    return subprocess.run([str(POWERSHELL), '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script)],
                          capture_output=True, text=True, timeout=30)


def test_successful_stderr_progress_is_not_an_install_failure(tmp_path):
    result = invoke(tmp_path, "[Console]::Error.WriteLine('Installed 14 packages'); exit 0")
    assert result.returncode == 0, result.stderr
    assert result.stdout == 'EXIT=0'
    assert 'Installed 14 packages' in (tmp_path / 'native-error.log').read_text()


def test_nonzero_exit_keeps_diagnostics_and_fails(tmp_path):
    result = invoke(tmp_path, "[Console]::Error.WriteLine('download failed'); exit 7")
    assert result.returncode == 1
    assert 'exit code 7' in result.stderr
    assert 'download failed' in (tmp_path / 'native-error.log').read_text()


def test_large_stdout_and_stderr_do_not_block_the_installer(tmp_path):
    result = invoke(tmp_path, "[Console]::Out.Write('o' * 262144); [Console]::Error.Write('e' * 262144); exit 0")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'native-output.log').stat().st_size == 262144
    assert (tmp_path / 'native-error.log').stat().st_size == 262144
