param(
  [Parameter(Mandatory=$true)][string]$Output,
  [ValidateSet("amd64", "arm64")][string]$TargetArchitecture = "amd64"
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'windows-toolchain.ps1') -TargetArchitecture $TargetArchitecture
$linkerMachine = if ($TargetArchitecture -eq 'arm64') { 'ARM64' } else { 'X64' }
$native = Join-Path (Split-Path -Parent $PSScriptRoot) 'native'
$Output = [IO.Path]::GetFullPath($Output)
$buildRoot = Join-Path ([IO.Path]::GetTempPath()) ('Magnitude CLI launcher build ' + [Guid]::NewGuid())
New-Item -ItemType Directory $buildRoot | Out-Null
New-Item -ItemType Directory -Force (Split-Path -Parent $Output) | Out-Null
Push-Location $buildRoot
try {
  $repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..'))
  $versionResource = Join-Path $buildRoot 'magnitude-launcher.res'
  & (Join-Path $PSScriptRoot 'windows-version-resource.ps1') `
    -FileDescription 'Magnitude CLI Launcher' -InternalName 'magnitude-launcher' `
    -OriginalFilename 'magnitude-launcher.exe' -FileType app `
    -ProcessorArchitecture $TargetArchitecture `
    -IconPath (Join-Path $repoRoot 'packages\release\resources\windows\Magnitude.ico') `
    -OutputRes $versionResource
  & cl.exe /nologo /W4 /WX /O2 /MT /std:c11 /D_WIN32_WINNT=0x0A00 /D_CRT_SECURE_NO_WARNINGS `
    (Join-Path $native 'windows-job.c') (Join-Path $native 'windows-cli-launcher.c') (Join-Path $native 'windows-cli-main.c') `
    $versionResource "/Fe:$Output" /link /WX "/MACHINE:$linkerMachine" /DYNAMICBASE /NXCOMPAT /MANIFEST:EMBED "/MANIFESTUAC:level='asInvoker' uiAccess='false'" shell32.lib ole32.lib uuid.lib advapi32.lib
  if ($LASTEXITCODE -ne 0) { throw 'Native Windows CLI launcher compilation failed.' }
} finally {
  Pop-Location
  Remove-Item -Recurse -Force $buildRoot
}
