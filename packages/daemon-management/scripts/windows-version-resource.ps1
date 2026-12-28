param(
  [Parameter(Mandatory = $true)][string]$FileDescription,
  [Parameter(Mandatory = $true)][string]$InternalName,
  [Parameter(Mandatory = $true)][string]$OriginalFilename,
  [ValidateSet('app', 'dll')][string]$FileType = 'app',
  [ValidateSet('amd64', 'arm64')][string]$ProcessorArchitecture = 'amd64',
  [string]$Version,
  [string]$CompanyName,
  [string]$IconPath,
  [switch]$EmbedManifest,
  [string]$OutputRes,
  [string]$PatchExecutable
)
$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($OutputRes) -eq [string]::IsNullOrWhiteSpace($PatchExecutable)) {
  throw 'Specify exactly one of -OutputRes or -PatchExecutable.'
}

$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..'))
if ([string]::IsNullOrWhiteSpace($Version)) {
  $pkg = Get-Content -Raw -LiteralPath (Join-Path $repoRoot 'packages\launcher\package.json') | ConvertFrom-Json
  $Version = [string]$pkg.version
}
$verMatch = [regex]::Match($Version, '^([0-9]+)\.([0-9]+)\.([0-9]+)')
if (-not $verMatch.Success) { throw "Invalid numeric version for Windows resource: $Version" }
$verMajor = [int]$verMatch.Groups[1].Value
$verMinor = [int]$verMatch.Groups[2].Value
$verPatch = [int]$verMatch.Groups[3].Value
$verComma = "$verMajor,$verMinor,$verPatch,0"
$verDot = "$verMajor.$verMinor.$verPatch.0"

if ([string]::IsNullOrWhiteSpace($CompanyName)) {
  $CompanyName = if (-not [string]::IsNullOrWhiteSpace($env:MAGNITUDE_WINDOWS_PUBLISHER)) {
    $env:MAGNITUDE_WINDOWS_PUBLISHER
  } else {
    'Magnitude AI Inc.'
  }
}

function Escape-RcString([string]$Value) {
  return $Value.Replace('\', '\\').Replace('"', '""')
}

$isArm64Host = $false
try {
  $isArm64Host = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -eq [System.Runtime.InteropServices.Architecture]::Arm64
} catch {
  $isArm64Host = $env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64'
}
$sdkToolArches = if ($isArm64Host) { @('arm64', 'x64') } else { @('x64') }

function Resolve-WindowsSdkTool([string]$Name) {
  $cmd = Get-Command $Name -ErrorAction SilentlyContinue
  if ($cmd) { return $cmd.Source }
  if (-not [string]::IsNullOrWhiteSpace($env:WindowsSdkDir) -and -not [string]::IsNullOrWhiteSpace($env:WindowsSDKVersion)) {
    foreach ($sdkArch in $sdkToolArches) {
      $candidate = Join-Path $env:WindowsSdkDir ("bin\$($env:WindowsSDKVersion.TrimEnd('\'))\$sdkArch\$Name")
      if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
  }
  $kitsRoot = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
  if (Test-Path -LiteralPath $kitsRoot -PathType Container) {
    $found = Get-ChildItem -LiteralPath $kitsRoot -Directory | Sort-Object Name -Descending | ForEach-Object {
      foreach ($sdkArch in $sdkToolArches) {
        $p = Join-Path $_.FullName "$sdkArch\$Name"
        if (Test-Path -LiteralPath $p -PathType Leaf) { $p; break }
      }
    } | Select-Object -First 1
    if ($found) { return $found }
  }
  throw "Windows SDK tool not found: $Name"
}

$rcTool = Resolve-WindowsSdkTool 'rc.exe'
$fileTypeValue = if ($FileType -eq 'dll') { '0x2L' } else { '0x1L' }
$stage = Join-Path ([IO.Path]::GetTempPath()) ('magnitude-winres-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $stage | Out-Null

try {
  $rcLines = New-Object System.Collections.Generic.List[string]
  if (-not [string]::IsNullOrWhiteSpace($IconPath) -and [string]::IsNullOrWhiteSpace($PatchExecutable)) {
    $resolvedIcon = [IO.Path]::GetFullPath($IconPath)
    if (-not (Test-Path -LiteralPath $resolvedIcon -PathType Leaf)) { throw "Icon not found: $resolvedIcon" }
    $rcLines.Add("1 ICON `"$(Escape-RcString $resolvedIcon)`"")
  }
  $rcLines.Add(@"
1 VERSIONINFO
FILEVERSION $verComma
PRODUCTVERSION $verComma
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE $fileTypeValue
FILESUBTYPE 0x0L
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904b0"
    BEGIN
      VALUE "CompanyName", "$(Escape-RcString $CompanyName)\0"
      VALUE "FileDescription", "$(Escape-RcString $FileDescription)\0"
      VALUE "FileVersion", "$(Escape-RcString $verDot)\0"
      VALUE "InternalName", "$(Escape-RcString $InternalName)\0"
      VALUE "LegalCopyright", "Copyright (c) $(Escape-RcString $CompanyName)\0"
      VALUE "OriginalFilename", "$(Escape-RcString $OriginalFilename)\0"
      VALUE "ProductName", "Magnitude\0"
      VALUE "ProductVersion", "$(Escape-RcString $Version)\0"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
"@)

  $rcFile = Join-Path $stage 'resource.rc'
  $resFile = if (-not [string]::IsNullOrWhiteSpace($OutputRes)) {
    $resolved = [IO.Path]::GetFullPath($OutputRes)
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $resolved) | Out-Null
    $resolved
  } else {
    Join-Path $stage 'resource.res'
  }
  [IO.File]::WriteAllText($rcFile, ($rcLines -join "`r`n") + "`r`n", [Text.Encoding]::ASCII)
  & $rcTool /nologo /fo $resFile $rcFile
  if ($LASTEXITCODE -ne 0) { throw "rc.exe failed with exit $LASTEXITCODE" }

  if (-not [string]::IsNullOrWhiteSpace($PatchExecutable)) {
    $targetExe = [IO.Path]::GetFullPath($PatchExecutable)
    if (-not (Test-Path -LiteralPath $targetExe -PathType Leaf)) { throw "Executable not found: $targetExe" }

    # Parse RT_VERSION (type 16, ID 1) payload from the compiled .res file (skipping the 32-byte empty header)
    # and stamp it directly via Win32 UpdateResourceW without disturbing Bun's .bun PE section.
    $resBytes = [IO.File]::ReadAllBytes($resFile)
    if ($resBytes.Length -lt 40) { throw 'Compiled .res file is unexpectedly small.' }
    $dataSize = [BitConverter]::ToUInt32($resBytes, 32)
    $hdrSize = [BitConverter]::ToUInt32($resBytes, 36)
    if ((32 + $hdrSize + $dataSize) -gt $resBytes.Length) { throw 'Compiled .res resource entry is truncated.' }
    $payload = New-Object byte[] $dataSize
    [Array]::Copy($resBytes, 32 + $hdrSize, $payload, 0, $dataSize)

    if (-not ('MagnitudeWinResUpdater' -as [type])) {
      Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class MagnitudeWinResUpdater {
  [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
  public static extern IntPtr BeginUpdateResource(string pFileName, bool bDeleteExistingResources);
  [DllImport("kernel32.dll", SetLastError = true)]
  public static extern bool UpdateResource(IntPtr hUpdate, IntPtr lpType, IntPtr lpName, ushort wLanguage, byte[] lpData, uint cbData);
  [DllImport("kernel32.dll", SetLastError = true)]
  public static extern bool EndUpdateResource(IntPtr hUpdate, bool fDiscard);
}
"@
    }

    $handle = [MagnitudeWinResUpdater]::BeginUpdateResource($targetExe, $false)
    if ($handle -eq [IntPtr]::Zero) { throw "BeginUpdateResource failed for $targetExe (Win32 error $([Runtime.InteropServices.Marshal]::GetLastWin32Error()))" }
    $discard = $true
    try {
      $ok = [MagnitudeWinResUpdater]::UpdateResource($handle, [IntPtr]16, [IntPtr]1, 0x0409, $payload, $dataSize)
      if (-not $ok) { throw "UpdateResource(RT_VERSION) failed for $targetExe (Win32 error $([Runtime.InteropServices.Marshal]::GetLastWin32Error()))" }
      $discard = $false
    } finally {
      $ended = [MagnitudeWinResUpdater]::EndUpdateResource($handle, $discard)
      if (-not $discard -and -not $ended) {
        throw "EndUpdateResource failed for $targetExe (Win32 error $([Runtime.InteropServices.Marshal]::GetLastWin32Error()))"
      }
    }

    if ($EmbedManifest) {
      $mtTool = Resolve-WindowsSdkTool 'mt.exe'
      $manifestPath = Join-Path $stage 'app.manifest'
      $manifestXml = @"
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity version="$verDot" processorArchitecture="$ProcessorArchitecture" name="Magnitude.$(Escape-RcString $InternalName)" type="win32"/>
  <description>$(Escape-RcString $FileDescription)</description>
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">
    <security>
      <requestedPrivileges>
        <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
      </requestedPrivileges>
    </security>
  </trustInfo>
  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">
    <application>
      <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>
    </application>
  </compatibility>
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
    </windowsSettings>
  </application>
</assembly>
"@
      [IO.File]::WriteAllText($manifestPath, $manifestXml, [Text.UTF8Encoding]::new($false))
      & $mtTool -nologo -manifest $manifestPath "-outputresource:$targetExe;#1"
      if ($LASTEXITCODE -ne 0) { throw "mt.exe failed for $targetExe with exit $LASTEXITCODE" }
    }
  }
} finally {
  Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
}
