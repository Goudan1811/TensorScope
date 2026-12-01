Option Explicit
Dim fso, shell, root, pythonw, pointer, setup, launchCommand
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = fso.BuildPath(root, ".runtime\python\pythonw.exe")
pointer = fso.BuildPath(root, ".runtime\python-path.txt")
If fso.FileExists(pointer) Then
  pythonw = fso.BuildPath(root, Trim(fso.OpenTextFile(pointer, 1).ReadLine))
End If
If Not fso.FileExists(pythonw) Then
  setup = fso.BuildPath(root, "scripts\Setup-Runtime.ps1")
  shell.Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File """ & setup & """", 0, True
  If fso.FileExists(pointer) Then pythonw = fso.BuildPath(root, Trim(fso.OpenTextFile(pointer, 1).ReadLine))
End If
If Not fso.FileExists(pythonw) Then
  MsgBox "Runtime installation was not completed. Please run the repair launcher.", 48, "TensorScope"
  WScript.Quit 1
End If
shell.CurrentDirectory = root
launchCommand = """" & pythonw & """ """ & fso.BuildPath(root, "launcher.py") & """"
If WScript.Arguments.Named.Exists("test") Then launchCommand = launchCommand & " --no-browser"
shell.Run launchCommand, 0, False
