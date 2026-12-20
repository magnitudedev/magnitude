; Per-user installation and current-format replacement under the application lease.
Unicode true
RequestExecutionLevel user
ManifestDPIAware true
Name "Magnitude"
OutFile "Magnitude-setup.exe"
InstallDir "$LOCALAPPDATA\Programs\Magnitude"
SetCompressor zlib
!include "MUI2.nsh"
!include "LogicLib.nsh"
Var Stage
Var PreviousVersion
Var ExitCode
!define MUI_ICON "Magnitude.ico"
!define MUI_UNICON "Magnitude.ico"
!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_WELCOME
!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipDirectoryForUpgrade
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"
!ifndef TARGET_ARCH
  !define TARGET_ARCH "x64"
!endif
!define REGKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\MagnitudeDesktop"
!define PROTOCOLKEY "Software\Classes\magnitude"
!macro LoadGuard
  InitPluginsDir
  SetOutPath "$PLUGINSDIR"
  File /oname=MagnitudeInstallGuard.dll "MagnitudeInstallGuard.dll"
!macroend
!macro Lease
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::HoldOwnership() i .r0'
  ${If} $0 != 0
    MessageBox MB_OK|MB_ICONSTOP "Close Magnitude using Quit from its tray menu, then run setup again. Installation access could not be acquired (code $0)." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
!macroend
Function .onInit
  SetShellVarContext current
  !insertmacro LoadGuard
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CheckNativeArchitecture(w "${TARGET_ARCH}") i .r0'
  ${If} $0 != 0
    ${If} "${TARGET_ARCH}" == "arm64"
      MessageBox MB_OK|MB_ICONSTOP "This Magnitude installer is for Windows ARM64 devices. Download the Windows x64 installer instead." /SD IDOK
    ${Else}
      MessageBox MB_OK|MB_ICONSTOP "This Magnitude installer is for Windows x64 devices. Download the Windows ARM64 installer instead." /SD IDOK
    ${EndIf}
    SetErrorLevel 1
    Abort
  ${EndIf}
  !insertmacro Lease
  ReadRegStr $8 HKCU "${REGKEY}" "InstallLocation"
  ${If} $8 != ""
    StrCpy $INSTDIR $8
  ${EndIf}
FunctionEnd
Function SkipDirectoryForUpgrade
  ReadRegStr $8 HKCU "${REGKEY}" "InstallLocation"
  ${If} $8 != ""
    Abort
  ${EndIf}
FunctionEnd
Function ValidateDestination
  System::Call 'kernel32::GetFullPathNameW(w "$INSTDIR", i 1024, w .r8, p 0) i .r0'
  ${If} $0 == 0
  ${OrIf} $0 >= 1024
    SetErrorLevel 1
    Abort "Choose a valid installation directory."
  ${EndIf}
  StrCpy $INSTDIR $8
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ValidateCliDestination(w "$INSTDIR", w "$LOCALAPPDATA\Programs\Magnitude CLI") i .r0'
  ${If} $0 != 0
    SetErrorLevel 1
    Abort "Choose an installation folder outside the Magnitude CLI folder."
  ${EndIf}
  StrCpy $PreviousVersion ""
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ReadInstallationVersion(w "$INSTDIR", w "${REGKEY}", w .r8, i 1024) i .r0'
  ${If} $0 == 0
    StrCpy $PreviousVersion $8
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::FlushInstallationRegistration(w "${REGKEY}") i .r0'
    ${If} $0 != 0
      SetErrorLevel 1
      Abort "The application registration could not be saved. Existing files were preserved. Run setup again."
    ${EndIf}
  ${ElseIf} $0 != 2
    MessageBox MB_OK|MB_ICONSTOP "The existing application registration could not be verified (code $0). It was preserved." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RecoverReplacement(w "$INSTDIR", w "$PreviousVersion") i .r0'
  ${If} $0 != 0
    MessageBox MB_OK|MB_ICONSTOP "An interrupted installation could not be recovered (code $0). Its files were preserved. Close applications using those files and run setup again." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
  ${If} $PreviousVersion != ""
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ValidateOwnedInstallation(w "$INSTDIR", w "$PreviousVersion") i .r0'
    ${If} $0 != 0
      MessageBox MB_OK|MB_ICONSTOP "The installed files could not be verified (code $0). Setup preserved them. Remove the existing installation before installing this version." /SD IDOK
      SetErrorLevel 1
      Abort
    ${EndIf}
    Return
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RequireUnusedRegistration(w "$SMPROGRAMS\Magnitude.lnk", w "${REGKEY}") i .r0'
  ${If} $0 != 0
    MessageBox MB_OK|MB_ICONSTOP "An existing shortcut or application registration could not be safely replaced (code $0). It was preserved." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::PrepareInstallationDirectory(w "$INSTDIR") i .r0'
  ${If} $0 != 0
    MessageBox MB_OK|MB_ICONSTOP "Setup requires an empty, accessible installation path (code $0). Existing files were preserved. If an earlier removal was interrupted, run $INSTDIR\Uninstall Magnitude.exe to finish it." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
FunctionEnd
Function CleanupStage
  StrCmp $Stage "" done
  SetOutPath "$PLUGINSDIR"
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CleanupStage() i .r0'
  ${If} $0 == 0
    StrCpy $Stage ""
  ${Else}
    DetailPrint "Temporary extraction could not be removed (code $0). Close files and run setup again."
  ${EndIf}
done:
FunctionEnd
Function .onInstFailed
  Call CleanupStage
  ${If} $ExitCode != ""
  ${AndIf} $ExitCode != "0"
    SetErrorLevel $ExitCode
  ${EndIf}
FunctionEnd
Section "Magnitude" SEC_MAGNITUDE
  Call ValidateDestination
  SectionGetSize ${SEC_MAGNITUDE} $0
  IntOp $0 $0 + 65536
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CheckDiskSpace(w "$INSTDIR", i $0) i .r1'
  ${If} $1 == 112
    StrCpy $ExitCode 112
    MessageBox MB_OK|MB_ICONSTOP "Not enough free disk space on the installation drive. Free up space and run setup again." /SD IDOK
    SetErrorLevel 112
    Abort
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CreateStage(w "$INSTDIR", w .r9, i 1024) i .r0'
  ${If} $0 != 0
    SetErrorLevel 1
    Abort "Could not create a private installation stage."
  ${EndIf}
  StrCpy $Stage $9
  ClearErrors
  SetOutPath "$Stage"
  IfErrors stageFailed
  SetOverwrite try
@PAYLOAD_FILES@
  IfErrors stageFailed
  SetOutPath "$Stage\resources"
  File /oname=installation-files.txt "installation-files.txt"
  IfErrors stageFailed
  WriteUninstaller "$Stage\Uninstall Magnitude.exe"
  IfErrors stageFailed
  SetOutPath "$PLUGINSDIR"
  ${If} $PreviousVersion != ""
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::BeginReplacement(w "$INSTDIR", w "$PreviousVersion", w "${MAGNITUDE_VERSION}") i .r0'
    ${If} $0 != 0
      ${If} $0 == 5
      ${OrIf} $0 == 32
      ${OrIf} $0 == 33
        StrCpy $ExitCode 32
      ${EndIf}
      Goto stageFailed
    ${EndIf}
    ClearErrors
    WriteRegStr HKCU "${REGKEY}" "DisplayIcon" "$INSTDIR\Magnitude.exe,0"
    IfErrors replacementRegistrationFailed
    ClearErrors
    WriteRegStr HKCU "${REGKEY}" "DisplayVersion" "${MAGNITUDE_VERSION}"
    IfErrors replacementRegistrationFailed
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::FlushInstallationRegistration(w "${REGKEY}") i .r0'
    ${If} $0 != 0
      SetErrorLevel 1
      Abort "The update registration could not be saved. Installation files were retained for recovery. Run setup again."
    ${EndIf}
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::FinishReplacement(w "$PreviousVersion") i .r0'
    ${If} $0 != 0
      DetailPrint "The update is installed. Previous files were retained because cleanup could not complete (code $0). Setup will retry cleanup next time."
      StrCpy $Stage ""
    ${Else}
      Call CleanupStage
    ${EndIf}
    Goto installed
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CommitStage(w "$INSTDIR") i .r0'
  ${If} $0 != 0
    ${If} $0 == 5
    ${OrIf} $0 == 32
    ${OrIf} $0 == 33
      StrCpy $ExitCode 32
    ${EndIf}
    Goto stageFailed
  ${EndIf}
  ; Only the empty stage container remains; remove it so a fresh install leaves nothing behind.
  Call CleanupStage
  ClearErrors
  SetOutPath "$INSTDIR"
  IfErrors registrationFailed
  CreateShortcut "$SMPROGRAMS\Magnitude.lnk" "$INSTDIR\Magnitude.exe"
  IfErrors registrationFailed
  SetOutPath "$PLUGINSDIR"
  ClearErrors
  WriteRegStr HKCU "${REGKEY}" "DisplayName" "Magnitude"
  IfErrors registrationFailed
  ClearErrors
  WriteRegStr HKCU "${REGKEY}" "Publisher" "${MAGNITUDE_PUBLISHER}"
  IfErrors registrationFailed
  ClearErrors
  WriteRegStr HKCU "${REGKEY}" "DisplayVersion" "${MAGNITUDE_VERSION}"
  IfErrors registrationFailed
  ClearErrors
  WriteRegStr HKCU "${REGKEY}" "InstallLocation" "$INSTDIR"
  IfErrors registrationFailed
  ClearErrors
  WriteRegStr HKCU "${REGKEY}" "DisplayIcon" "$INSTDIR\Magnitude.exe,0"
  IfErrors registrationFailed
  ClearErrors
  WriteRegStr HKCU "${REGKEY}" "UninstallString" '$\"$INSTDIR\Uninstall Magnitude.exe$\"'
  IfErrors registrationFailed
  ClearErrors
  WriteRegDWORD HKCU "${REGKEY}" "NoModify" 1
  IfErrors registrationFailed
  ClearErrors
  WriteRegDWORD HKCU "${REGKEY}" "NoRepair" 1
  IfErrors registrationFailed
  Goto installed
replacementRegistrationFailed:
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RollbackReplacement() i .r0'
  ${If} $0 != 0
    SetErrorLevel 1
    Abort "The update could not finish or restore the old installation. Files were retained for recovery. Run setup again."
  ${EndIf}
  Call CleanupStage
  SetErrorLevel 1
  Abort "The update could not be registered. The previous installation was restored."
registrationFailed:
  SetOutPath "$PLUGINSDIR"
  SetErrorLevel 1
  Abort "Application registration is incomplete. Run $INSTDIR\Uninstall Magnitude.exe before reinstalling."
stageFailed:
  ${If} $ExitCode == ""
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CheckDiskSpace(w "$INSTDIR", i 65536) i .r1'
    ${If} $1 == 112
      StrCpy $ExitCode 112
    ${EndIf}
  ${EndIf}
  Call CleanupStage
  ${If} $ExitCode == 112
    SetErrorLevel 112
    Abort "Not enough free disk space on the installation drive. Free up space and run setup again."
  ${Else}
    SetErrorLevel 1
    Abort "Setup could not complete. Installation files were retained for recovery. Close applications using them and run setup again."
  ${EndIf}
installed:
  ; Earlier versions registered magnitude:// links; remove that registration while it still names this installation.
  ReadRegStr $9 HKCU "${PROTOCOLKEY}\shell\open\command" ""
  ${If} $9 == '"$INSTDIR\Magnitude.exe" "%1"'
    DeleteRegKey HKCU "${PROTOCOLKEY}"
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::InstallCliLauncher(w "$INSTDIR\resources\magnitude-launcher.exe", w "$LOCALAPPDATA\Programs\Magnitude CLI") i .r0'
  ${If} $0 != 0
    SetErrorLevel 1
    Abort "Magnitude is installed, but its command could not be published (code $0). Run setup again to repair it."
  ${EndIf}
  ReadRegStr $9 HKCU "${REGKEY}" "OwnedCliPath"
  ${If} $9 == "$INSTDIR\resources"
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ConfigureCliPath(w "$INSTDIR\resources", w "${REGKEY}", i 1) i .r0'
    ${If} $0 != 0
      SetErrorLevel 1
      Abort "The previous command registration could not be retired (code $0). Run setup again."
    ${EndIf}
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ConfigureCliPath(w "$LOCALAPPDATA\Programs\Magnitude CLI", w "${REGKEY}", i 0) i .r0'
  ${If} $0 != 0
    SetErrorLevel 1
    Abort "Magnitude is installed, but its command could not be added to PATH (code $0). Run setup again to repair command registration."
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RemovePreviousCliCommands(w "$LOCALAPPDATA\Programs\Magnitude CLI", w "$INSTDIR", w "$INSTDIR\resources", w .r8, i 1024) i .r0'
  ${If} $0 != 0
    SetErrorLevel 1
    Abort "Magnitude is installed, but setup could not replace a previous command: $8 (code $0). Close programs using it and run setup again."
  ${EndIf}
  DetailPrint "The magnitude command is available in new terminals."
SectionEnd
; NSIS carries the original uninstaller directory into its temporary child as $INSTDIR.
Function un.onInit
  SetShellVarContext current
  !insertmacro LoadGuard
  !insertmacro Lease
  ReadRegStr $8 HKCU "${REGKEY}" "InstallLocation"
  ${If} $8 != ""
  ${AndIf} $8 != $INSTDIR
    MessageBox MB_OK|MB_ICONSTOP "This uninstaller does not match the registered Magnitude installation." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::AcquireRemovalExecutable(w "$INSTDIR\Uninstall Magnitude.exe") i .r0'
  ${If} $0 != 0
    MessageBox MB_OK|MB_ICONSTOP "The installed uninstaller does not match this copy or is in use (code $0). Close applications using these files and retry. Application files were preserved." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
FunctionEnd
Section "Uninstall"
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RetirePreviousForRemoval(w "$INSTDIR") i .r0'
  ${If} $0 != 0
    MessageBox MB_OK|MB_ICONSTOP "Previous application files could not be retired (code $0). Close applications using them and run this uninstaller again. The current installation was preserved." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RemoveCliLauncher(w "$LOCALAPPDATA\Programs\Magnitude CLI") i .r0'
  ${If} $0 != 0
    SetErrorLevel 1
    Abort "Close Magnitude commands and retry uninstall (code $0). Application files were preserved."
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ConfigureCliPath(w "$LOCALAPPDATA\Programs\Magnitude CLI", w "${REGKEY}", i 1) i .r0'
  ${If} $0 != 0
    SetErrorLevel 1
    Abort "Command registration could not be removed (code $0). Application files were preserved."
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RemoveOwnedStartup(w "$INSTDIR\Magnitude.exe") i .r0'
  ${If} $0 != 0
    MessageBox MB_OK|MB_ICONSTOP "Startup registration could not be removed (code $0). Application files were preserved." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
@REMOVE_FILES@
@REMOVE_DIRECTORIES@
  ClearErrors
  Delete "$SMPROGRAMS\Magnitude.lnk"
  IfErrors removalFailed
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RemoveRegistration(w "${REGKEY}") i .r0'
  ${If} $0 != 0
    Goto removalFailed
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RemoveRemovalExecutable() i .r0'
  ${If} $0 != 0
    Goto removalFailed
  ${EndIf}
  Goto removed
removalFailed:
  SetErrorLevel 1
  Abort "Removal is incomplete. Close applications using these files and run this uninstaller again."
removed:
SectionEnd
