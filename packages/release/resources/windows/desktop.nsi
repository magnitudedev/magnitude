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
!insertmacro MUI_LANGUAGE "Korean"
; Use the OS UI language; English remains the fallback. Localized strings only.
LangString SetupDetails ${LANG_ENGLISH} "$\r$\n$\r$\nDetails: $7"
LangString SetupDetails ${LANG_KOREAN} "$\r$\n$\r$\n세부 정보: $7"
LangString LeaseInUse ${LANG_ENGLISH} "Close Magnitude using Quit from its tray menu, then run setup again. Installation access could not be acquired (code $0).$6"
LangString LeaseInUse ${LANG_KOREAN} "트레이 메뉴에서 종료를 선택하여 Magnitude를 닫은 다음 설치 프로그램을 다시 실행하세요. 설치 접근 권한을 확보하지 못했습니다(코드 $0).$6"
LangString LeaseAccessDenied ${LANG_ENGLISH} "Windows denied access to Magnitude's state folder (code $0). Check folder permissions, antivirus or Controlled Folder Access settings, and run setup normally as your user account.$6"
LangString LeaseAccessDenied ${LANG_KOREAN} "Windows에서 Magnitude 상태 폴더에 대한 접근을 거부했습니다(코드 $0). 폴더 권한, 바이러스 백신 또는 제어된 폴더 액세스 설정을 확인하고 일반 사용자 계정으로 설치 프로그램을 실행하세요.$6"
LangString LeaseFailed ${LANG_ENGLISH} "Installation access could not be acquired (code $0). Check that your user profile folder is accessible and run setup again.$6"
LangString LeaseFailed ${LANG_KOREAN} "설치 접근 권한을 확보하지 못했습니다(코드 $0). 사용자 프로필 폴더에 접근할 수 있는지 확인한 후 설치 프로그램을 다시 실행하세요.$6"
LangString WrongArm64 ${LANG_ENGLISH} "This Magnitude installer is for Windows ARM64 devices. Download the Windows x64 installer instead."
LangString WrongArm64 ${LANG_KOREAN} "이 Magnitude 설치 프로그램은 Windows ARM64 기기용입니다. Windows x64 설치 프로그램을 다운로드하세요."
LangString WrongX64 ${LANG_ENGLISH} "This Magnitude installer is for Windows x64 devices. Download the Windows ARM64 installer instead."
LangString WrongX64 ${LANG_KOREAN} "이 Magnitude 설치 프로그램은 Windows x64 기기용입니다. Windows ARM64 설치 프로그램을 다운로드하세요."
LangString InvalidDirectory ${LANG_ENGLISH} "Choose a valid installation directory."
LangString InvalidDirectory ${LANG_KOREAN} "유효한 설치 디렉터리를 선택하세요."
LangString CliDestination ${LANG_ENGLISH} "Choose an installation folder outside the Magnitude CLI folder."
LangString CliDestination ${LANG_KOREAN} "Magnitude CLI 폴더 밖의 설치 폴더를 선택하세요."
LangString SaveRegistration ${LANG_ENGLISH} "The application registration could not be saved. Existing files were preserved. Run setup again."
LangString SaveRegistration ${LANG_KOREAN} "앱 등록 정보를 저장하지 못했습니다. 기존 파일은 보존되었습니다. 설치 프로그램을 다시 실행하세요."
LangString VerifyRegistration ${LANG_ENGLISH} "The existing application registration could not be verified (code $0). It was preserved."
LangString VerifyRegistration ${LANG_KOREAN} "기존 앱 등록 정보를 검증할 수 없습니다(코드 $0). 기존 등록 정보는 보존되었습니다."
LangString RecoverInstallation ${LANG_ENGLISH} "An interrupted installation could not be recovered (code $0). Its files were preserved. Close applications using those files and run setup again."
LangString RecoverInstallation ${LANG_KOREAN} "중단된 설치를 복구하지 못했습니다(코드 $0). 관련 파일은 보존되었습니다. 파일을 사용하는 앱을 종료한 후 설치 프로그램을 다시 실행하세요."
LangString VerifyInstalledFiles ${LANG_ENGLISH} "The installed files could not be verified (code $0). Setup preserved them. Move any personal files out of the installation folder, or remove the existing installation before installing this version."
LangString VerifyInstalledFiles ${LANG_KOREAN} "설치된 파일을 검증할 수 없습니다(코드 $0). 설치 프로그램에서 파일을 보존했습니다. 개인 파일은 설치 폴더 밖으로 이동하거나 이 버전을 설치하기 전에 기존 설치를 제거하세요."
LangString OwnershipCollision ${LANG_ENGLISH} "An existing shortcut or application registration could not be safely replaced (code $0). It was preserved."
LangString OwnershipCollision ${LANG_KOREAN} "기존 바로 가기 또는 앱 등록 정보를 안전하게 교체할 수 없습니다(코드 $0). 기존 정보는 보존되었습니다."
LangString PrepareDirectory ${LANG_ENGLISH} "Setup requires an empty, accessible installation path (code $0). Existing files were preserved. If an earlier removal was interrupted, run $INSTDIR\Uninstall Magnitude.exe to finish it."
LangString PrepareDirectory ${LANG_KOREAN} "비어 있고 접근 가능한 설치 경로가 필요합니다(코드 $0). 기존 파일은 보존되었습니다. 이전 제거가 중단되었다면 $INSTDIR\Uninstall Magnitude.exe를 실행해 완료하세요."
LangString TempCleanup ${LANG_ENGLISH} "Temporary extraction could not be removed (code $0). Close files and run setup again."
LangString TempCleanup ${LANG_KOREAN} "임시 압축 해제 파일을 제거하지 못했습니다(코드 $0). 파일을 닫고 설치 프로그램을 다시 실행하세요."
LangString DiskSpace ${LANG_ENGLISH} "Not enough free disk space on the installation drive. Free up space and run setup again."
LangString DiskSpace ${LANG_KOREAN} "설치 드라이브의 여유 공간이 부족합니다. 공간을 확보한 후 설치 프로그램을 다시 실행하세요."
LangString CreateStage ${LANG_ENGLISH} "Could not create a private installation stage."
LangString CreateStage ${LANG_KOREAN} "전용 설치 임시 공간을 만들 수 없습니다."
LangString UpdateRegistration ${LANG_ENGLISH} "The update registration could not be saved. Installation files were retained for recovery. Run setup again."
LangString UpdateRegistration ${LANG_KOREAN} "업데이트 등록 정보를 저장하지 못했습니다. 복구를 위해 설치 파일을 보존했습니다. 설치 프로그램을 다시 실행하세요."
LangString PreviousCleanup ${LANG_ENGLISH} "The update is installed. Previous files were retained because cleanup could not complete (code $0). Setup will retry cleanup next time."
LangString PreviousCleanup ${LANG_KOREAN} "업데이트가 설치되었습니다. 정리를 완료하지 못해 이전 파일을 보존했습니다(코드 $0). 다음에 설치 프로그램을 실행할 때 다시 정리합니다."
LangString RollbackFailed ${LANG_ENGLISH} "The update could not finish or restore the old installation. Files were retained for recovery. Run setup again."
LangString RollbackFailed ${LANG_KOREAN} "업데이트를 완료하거나 이전 설치를 복원하지 못했습니다. 복구를 위해 파일을 보존했습니다. 설치 프로그램을 다시 실행하세요."
LangString PreviousRestored ${LANG_ENGLISH} "The update could not be registered. The previous installation was restored."
LangString PreviousRestored ${LANG_KOREAN} "업데이트를 등록하지 못했습니다. 이전 설치는 복원되었습니다."
LangString IncompleteRegistration ${LANG_ENGLISH} "Application registration is incomplete. Run $INSTDIR\Uninstall Magnitude.exe before reinstalling."
LangString IncompleteRegistration ${LANG_KOREAN} "앱 등록이 완료되지 않았습니다. 다시 설치하기 전에 $INSTDIR\Uninstall Magnitude.exe를 실행하세요."
LangString SetupFailed ${LANG_ENGLISH} "Setup could not complete (code $ExitCode). Installation files were retained for recovery. Close applications using them and run setup again.$6"
LangString SetupFailed ${LANG_KOREAN} "설치를 완료하지 못했습니다(코드 $ExitCode). 복구를 위해 설치 파일을 보존했습니다. 파일을 사용하는 앱을 종료한 후 설치 프로그램을 다시 실행하세요.$6"
LangString CliPublish ${LANG_ENGLISH} "Magnitude is installed, but its command could not be published (code $0). Run setup again to repair it."
LangString CliPublish ${LANG_KOREAN} "Magnitude는 설치되었지만 명령을 등록할 수 없습니다(코드 $0). 설치 프로그램을 다시 실행하여 복구하세요."
LangString RetireCliPath ${LANG_ENGLISH} "The previous command registration could not be retired (code $0). Run setup again."
LangString RetireCliPath ${LANG_KOREAN} "이전 명령 등록 정보를 제거하지 못했습니다(코드 $0). 설치 프로그램을 다시 실행하세요."
LangString ConfigureCliPath ${LANG_ENGLISH} "Magnitude is installed, but its command could not be added to PATH (code $0). Run setup again to repair command registration."
LangString ConfigureCliPath ${LANG_KOREAN} "Magnitude는 설치되었지만 명령을 PATH에 추가하지 못했습니다(코드 $0). 설치 프로그램을 다시 실행하여 명령 등록을 복구하세요."
LangString ReplaceCliCommand ${LANG_ENGLISH} "Magnitude is installed, but setup could not replace a previous command: $8 (code $0). Close programs using it and run setup again."
LangString ReplaceCliCommand ${LANG_KOREAN} "Magnitude는 설치되었지만 이전 명령을 교체하지 못했습니다: $8(코드 $0). 해당 명령을 사용하는 프로그램을 종료한 후 설치 프로그램을 다시 실행하세요."
LangString CliAvailable ${LANG_ENGLISH} "The magnitude command is available in new terminals."
LangString CliAvailable ${LANG_KOREAN} "새 터미널에서 magnitude 명령을 사용할 수 있습니다."
LangString UninstallMismatch ${LANG_ENGLISH} "This uninstaller does not match the registered Magnitude installation."
LangString UninstallMismatch ${LANG_KOREAN} "이 제거 프로그램은 등록된 Magnitude 설치와 일치하지 않습니다."
LangString UninstallerInUse ${LANG_ENGLISH} "The installed uninstaller does not match this copy or is in use (code $0). Close applications using these files and retry. Application files were preserved.$6"
LangString UninstallerInUse ${LANG_KOREAN} "설치된 제거 프로그램이 이 사본과 일치하지 않거나 사용 중입니다(코드 $0). 해당 파일을 사용하는 앱을 종료하고 다시 시도하세요. 앱 파일은 보존되었습니다.$6"
LangString RetirePreviousFiles ${LANG_ENGLISH} "Previous application files could not be retired (code $0). Close applications using them and run this uninstaller again. The current installation was preserved."
LangString RetirePreviousFiles ${LANG_KOREAN} "이전 앱 파일을 제거하지 못했습니다(코드 $0). 해당 파일을 사용하는 앱을 종료한 후 제거 프로그램을 다시 실행하세요. 현재 설치는 보존되었습니다."
LangString CliInUse ${LANG_ENGLISH} "Close Magnitude commands and retry uninstall (code $0). Application files were preserved."
LangString CliInUse ${LANG_KOREAN} "Magnitude 명령을 종료한 후 제거를 다시 시도하세요(코드 $0). 앱 파일은 보존되었습니다."
LangString RemoveCliRegistration ${LANG_ENGLISH} "Command registration could not be removed (code $0). Application files were preserved."
LangString RemoveCliRegistration ${LANG_KOREAN} "명령 등록 정보를 제거하지 못했습니다(코드 $0). 앱 파일은 보존되었습니다."
LangString RemoveStartupRegistration ${LANG_ENGLISH} "Startup registration could not be removed (code $0). Application files were preserved."
LangString RemoveStartupRegistration ${LANG_KOREAN} "시작 프로그램 등록 정보를 제거하지 못했습니다(코드 $0). 앱 파일은 보존되었습니다."
LangString RemovalIncomplete ${LANG_ENGLISH} "Removal is incomplete. Close applications using these files and run this uninstaller again."
LangString RemovalIncomplete ${LANG_KOREAN} "제거가 완료되지 않았습니다. 해당 파일을 사용하는 앱을 종료한 후 제거 프로그램을 다시 실행하세요."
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
!macro LogStep STEP CODE
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::LogInstallEvent(w "$INSTDIR", w "${MAGNITUDE_VERSION}", w "${STEP}", i ${CODE}) i .r7'
!macroend
!macro FormatDetail OUT
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::GetLastInstallDetail(w .r7, i 512) i .r6'
  ${If} $7 != ""
    StrCpy ${OUT} "$(SetupDetails)"
  ${Else}
    StrCpy ${OUT} ""
  ${EndIf}
!macroend
!macro FailStep STEP WIN32_CODE EXIT_CODE MESSAGE
  !insertmacro LogStep "${STEP}" ${WIN32_CODE}
  !insertmacro FormatDetail $6
  StrCpy $ExitCode ${EXIT_CODE}
  MessageBox MB_OK|MB_ICONSTOP "${MESSAGE}$6" /SD IDOK
  SetErrorLevel ${EXIT_CODE}
  Abort
!macroend
!macro FailStepAbort STEP WIN32_CODE EXIT_CODE MESSAGE
  !insertmacro LogStep "${STEP}" ${WIN32_CODE}
  !insertmacro FormatDetail $6
  StrCpy $ExitCode ${EXIT_CODE}
  SetErrorLevel ${EXIT_CODE}
  Abort "${MESSAGE}$6"
!macroend
!macro Lease
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::HoldOwnership() i .r0'
  ${If} $0 != 0
    !insertmacro LogStep "HoldOwnership" $0
    !insertmacro FormatDetail $6
    ${If} $0 == 32
    ${OrIf} $0 == 33
      StrCpy $ExitCode 32
      MessageBox MB_OK|MB_ICONSTOP "$(LeaseInUse)" /SD IDOK
    ${ElseIf} $0 == 5
      StrCpy $ExitCode 5
      MessageBox MB_OK|MB_ICONSTOP "$(LeaseAccessDenied)" /SD IDOK
    ${Else}
      StrCpy $ExitCode 1
      MessageBox MB_OK|MB_ICONSTOP "$(LeaseFailed)" /SD IDOK
    ${EndIf}
    SetErrorLevel $ExitCode
    Abort
  ${EndIf}
!macroend
Function .onInit
  SetShellVarContext current
  !insertmacro LoadGuard
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CheckNativeArchitecture(w "${TARGET_ARCH}") i .r0'
  ${If} $0 != 0
    !insertmacro LogStep "CheckNativeArchitecture" $0
    StrCpy $ExitCode 50
    ${If} "${TARGET_ARCH}" == "arm64"
      MessageBox MB_OK|MB_ICONSTOP "$(WrongArm64)" /SD IDOK
    ${Else}
      MessageBox MB_OK|MB_ICONSTOP "$(WrongX64)" /SD IDOK
    ${EndIf}
    SetErrorLevel 50
    Abort
  ${EndIf}
  !insertmacro Lease
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ResolveRegisteredInstallLocation(w "${REGKEY}", w .r8, i 1024) i .r0'
  ${If} $0 == 0
  ${AndIf} $8 != ""
    StrCpy $INSTDIR $8
  ${EndIf}
FunctionEnd
Function SkipDirectoryForUpgrade
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ResolveRegisteredInstallLocation(w "${REGKEY}", w .r8, i 1024) i .r0'
  ${If} $0 == 0
  ${AndIf} $8 != ""
    Abort
  ${EndIf}
FunctionEnd
Function ValidateDestination
  System::Call 'kernel32::GetFullPathNameW(w "$INSTDIR", i 1024, w .r8, p 0) i .r0'
  ${If} $0 == 0
  ${OrIf} $0 >= 1024
    !insertmacro FailStepAbort "GetFullPathNameW" 161 1 "$(InvalidDirectory)"
  ${EndIf}
  StrCpy $INSTDIR $8
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ValidateCliDestination(w "$INSTDIR", w "$LOCALAPPDATA\Programs\Magnitude CLI") i .r0'
  ${If} $0 != 0
    !insertmacro FailStepAbort "ValidateCliDestination" $0 80 "$(CliDestination)"
  ${EndIf}
  StrCpy $PreviousVersion ""
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ReadInstallationVersion(w "$INSTDIR", w "${REGKEY}", w .r8, i 1024) i .r0'
  ${If} $0 == 0
    StrCpy $PreviousVersion $8
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::FlushInstallationRegistration(w "${REGKEY}") i .r0'
    ${If} $0 != 0
      !insertmacro FailStepAbort "FlushInstallationRegistration" $0 1 "$(SaveRegistration)"
    ${EndIf}
  ${ElseIf} $0 != 2
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RetireStaleRegistration(w "${REGKEY}", w "$SMPROGRAMS\Magnitude.lnk") i .r1'
    ${If} $1 == 0
      !insertmacro LogStep "RetireStaleRegistration" 0
    ${Else}
      ${If} $0 == 13
        StrCpy $ExitCode 13
      ${ElseIf} $0 == 5
        StrCpy $ExitCode 5
      ${Else}
        StrCpy $ExitCode 1
      ${EndIf}
      !insertmacro FailStep "ReadInstallationVersion" $0 $ExitCode "$(VerifyRegistration)"
    ${EndIf}
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RecoverReplacement(w "$INSTDIR", w "$PreviousVersion") i .r0'
  ${If} $0 != 0
    ${If} $0 == 32
    ${OrIf} $0 == 33
      StrCpy $ExitCode 32
    ${ElseIf} $0 == 13
    ${OrIf} $0 == 2
      StrCpy $ExitCode 13
    ${ElseIf} $0 == 5
      StrCpy $ExitCode 5
    ${Else}
      StrCpy $ExitCode 1
    ${EndIf}
    !insertmacro FailStep "RecoverReplacement" $0 $ExitCode "$(RecoverInstallation)"
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RetireStaleRegistration(w "${REGKEY}", w "$SMPROGRAMS\Magnitude.lnk") i .r0'
  ${If} $0 == 0
    !insertmacro LogStep "RetireStaleRegistration" 0
    StrCpy $PreviousVersion ""
  ${EndIf}
  ${If} $PreviousVersion != ""
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ValidateOwnedInstallation(w "$INSTDIR", w "$PreviousVersion") i .r0'
    ${If} $0 != 0
      ${If} $0 == 32
      ${OrIf} $0 == 33
        StrCpy $ExitCode 32
      ${ElseIf} $0 == 13
      ${OrIf} $0 == 2
        StrCpy $ExitCode 13
      ${ElseIf} $0 == 5
        StrCpy $ExitCode 5
      ${Else}
        StrCpy $ExitCode 1
      ${EndIf}
      !insertmacro FailStep "ValidateOwnedInstallation" $0 $ExitCode "$(VerifyInstalledFiles)"
    ${EndIf}
    Return
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RequireUnusedRegistration(w "$SMPROGRAMS\Magnitude.lnk", w "${REGKEY}") i .r0'
  ${If} $0 != 0
    ${If} $0 == 183
      StrCpy $ExitCode 80
    ${ElseIf} $0 == 5
      StrCpy $ExitCode 5
    ${Else}
      StrCpy $ExitCode 1
    ${EndIf}
    !insertmacro FailStep "RequireUnusedRegistration" $0 $ExitCode "$(OwnershipCollision)"
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::PrepareInstallationDirectory(w "$INSTDIR") i .r0'
  ${If} $0 != 0
    ${If} $0 == 145
    ${OrIf} $0 == 183
      StrCpy $ExitCode 80
    ${ElseIf} $0 == 32
    ${OrIf} $0 == 33
      StrCpy $ExitCode 32
    ${ElseIf} $0 == 5
      StrCpy $ExitCode 5
    ${Else}
      StrCpy $ExitCode 1
    ${EndIf}
    !insertmacro FailStep "PrepareInstallationDirectory" $0 $ExitCode "$(PrepareDirectory)"
  ${EndIf}
FunctionEnd
Function CleanupStage
  StrCmp $Stage "" done
  SetOutPath "$PLUGINSDIR"
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CleanupStage() i .r0'
  ${If} $0 == 0
    StrCpy $Stage ""
  ${Else}
    DetailPrint "$(TempCleanup)"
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
  !insertmacro LogStep "InstallStart" 0
  Call ValidateDestination
  SectionGetSize ${SEC_MAGNITUDE} $0
  IntOp $0 $0 + 65536
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CheckDiskSpace(w "$INSTDIR", i $0) i .r1'
  ${If} $1 == 112
    !insertmacro FailStep "CheckDiskSpace" 112 112 "$(DiskSpace)"
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CreateStage(w "$INSTDIR", w .r9, i 1024) i .r0'
  ${If} $0 != 0
    ${If} $0 == 112
      StrCpy $ExitCode 112
    ${ElseIf} $0 == 32
    ${OrIf} $0 == 33
      StrCpy $ExitCode 32
    ${ElseIf} $0 == 13
      StrCpy $ExitCode 13
    ${ElseIf} $0 == 5
      StrCpy $ExitCode 5
    ${Else}
      StrCpy $ExitCode 1
    ${EndIf}
    !insertmacro FailStepAbort "CreateStage" $0 $ExitCode "$(CreateStage)"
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
      !insertmacro LogStep "BeginReplacement" $0
      ${If} $0 == 5
      ${OrIf} $0 == 32
      ${OrIf} $0 == 33
        StrCpy $ExitCode 32
      ${ElseIf} $0 == 13
      ${OrIf} $0 == 2
        StrCpy $ExitCode 13
      ${ElseIf} $0 == 112
        StrCpy $ExitCode 112
      ${Else}
        StrCpy $ExitCode 1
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
      !insertmacro FailStepAbort "FlushInstallationRegistration" $0 1 "$(UpdateRegistration)"
    ${EndIf}
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::FinishReplacement(w "$PreviousVersion") i .r0'
    ${If} $0 != 0
      !insertmacro LogStep "FinishReplacementDeferred" $0
      DetailPrint "$(PreviousCleanup)"
      StrCpy $Stage ""
    ${Else}
      Call CleanupStage
    ${EndIf}
    Goto installed
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CommitStage(w "$INSTDIR") i .r0'
  ${If} $0 != 0
    !insertmacro LogStep "CommitStage" $0
    ${If} $0 == 5
    ${OrIf} $0 == 32
    ${OrIf} $0 == 33
      StrCpy $ExitCode 32
    ${ElseIf} $0 == 112
      StrCpy $ExitCode 112
    ${Else}
      StrCpy $ExitCode 1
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
    !insertmacro FailStepAbort "RollbackReplacement" $0 1 "$(RollbackFailed)"
  ${EndIf}
  Call CleanupStage
  !insertmacro FailStepAbort "ReplacementRegistration" 1 1 "$(PreviousRestored)"
registrationFailed:
  SetOutPath "$PLUGINSDIR"
  !insertmacro FailStepAbort "Registration" 1 1 "$(IncompleteRegistration)"
stageFailed:
  ${If} $ExitCode == ""
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::CheckDiskSpace(w "$INSTDIR", i 65536) i .r1'
    ${If} $1 == 112
      StrCpy $ExitCode 112
    ${Else}
      StrCpy $ExitCode 1
    ${EndIf}
    !insertmacro LogStep "StageExtraction" $ExitCode
  ${EndIf}
  !insertmacro FormatDetail $6
  Call CleanupStage
  ${If} $ExitCode == 112
    SetErrorLevel 112
    Abort "$(DiskSpace)"
  ${Else}
    SetErrorLevel $ExitCode
    Abort "$(SetupFailed)"
  ${EndIf}
installed:
  ; Earlier versions registered magnitude:// links; remove that registration while it still names this installation.
  ReadRegStr $9 HKCU "${PROTOCOLKEY}\shell\open\command" ""
  ${If} $9 == '"$INSTDIR\Magnitude.exe" "%1"'
    DeleteRegKey HKCU "${PROTOCOLKEY}"
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::InstallCliLauncher(w "$INSTDIR\resources\magnitude-launcher.exe", w "$LOCALAPPDATA\Programs\Magnitude CLI") i .r0'
  ${If} $0 != 0
    ${If} $0 == 32
    ${OrIf} $0 == 33
      StrCpy $ExitCode 32
    ${ElseIf} $0 == 112
      StrCpy $ExitCode 112
    ${ElseIf} $0 == 5
      StrCpy $ExitCode 5
    ${Else}
      StrCpy $ExitCode 1
    ${EndIf}
    !insertmacro FailStepAbort "InstallCliLauncher" $0 $ExitCode "$(CliPublish)"
  ${EndIf}
  ReadRegStr $9 HKCU "${REGKEY}" "OwnedCliPath"
  ${If} $9 == "$INSTDIR\resources"
    System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ConfigureCliPath(w "$INSTDIR\resources", w "${REGKEY}", i 1) i .r0'
    ${If} $0 != 0
      !insertmacro FailStepAbort "RetireCliPath" $0 1 "$(RetireCliPath)"
    ${EndIf}
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ConfigureCliPath(w "$LOCALAPPDATA\Programs\Magnitude CLI", w "${REGKEY}", i 0) i .r0'
  ${If} $0 != 0
    ${If} $0 == 5
      StrCpy $ExitCode 5
    ${Else}
      StrCpy $ExitCode 1
    ${EndIf}
    !insertmacro FailStepAbort "ConfigureCliPath" $0 $ExitCode "$(ConfigureCliPath)"
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RemovePreviousCliCommands(w "$LOCALAPPDATA\Programs\Magnitude CLI", w "$INSTDIR", w "$INSTDIR\resources", w .r8, i 1024) i .r0'
  ${If} $0 != 0
    ${If} $0 == 32
    ${OrIf} $0 == 33
      StrCpy $ExitCode 32
    ${ElseIf} $0 == 5
      StrCpy $ExitCode 5
    ${Else}
      StrCpy $ExitCode 1
    ${EndIf}
    !insertmacro FailStepAbort "RemovePreviousCliCommands" $0 $ExitCode "$(ReplaceCliCommand)"
  ${EndIf}
  !insertmacro LogStep "InstallSucceeded" 0
  DetailPrint "$(CliAvailable)"
SectionEnd
; NSIS carries the original uninstaller directory into its temporary child as $INSTDIR.
Function un.onInit
  SetShellVarContext current
  !insertmacro LoadGuard
  !insertmacro Lease
  ReadRegStr $8 HKCU "${REGKEY}" "InstallLocation"
  ${If} $8 != ""
  ${AndIf} $8 != $INSTDIR
    MessageBox MB_OK|MB_ICONSTOP "$(UninstallMismatch)" /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::AcquireRemovalExecutable(w "$INSTDIR\Uninstall Magnitude.exe") i .r0'
  ${If} $0 != 0
    !insertmacro LogStep "AcquireRemovalExecutable" $0
    !insertmacro FormatDetail $6
    MessageBox MB_OK|MB_ICONSTOP "$(UninstallerInUse)" /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
FunctionEnd
Section "Uninstall"
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RetirePreviousForRemoval(w "$INSTDIR") i .r0'
  ${If} $0 != 0
    MessageBox MB_OK|MB_ICONSTOP "$(RetirePreviousFiles)" /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RemoveCliLauncher(w "$LOCALAPPDATA\Programs\Magnitude CLI") i .r0'
  ${If} $0 != 0
    SetErrorLevel 1
    Abort "$(CliInUse)"
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::ConfigureCliPath(w "$LOCALAPPDATA\Programs\Magnitude CLI", w "${REGKEY}", i 1) i .r0'
  ${If} $0 != 0
    SetErrorLevel 1
    Abort "$(RemoveCliRegistration)"
  ${EndIf}
  System::Call '$PLUGINSDIR\MagnitudeInstallGuard.dll::RemoveOwnedStartup(w "$INSTDIR\Magnitude.exe") i .r0'
  ${If} $0 != 0
    MessageBox MB_OK|MB_ICONSTOP "$(RemoveStartupRegistration)" /SD IDOK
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
  Abort "$(RemovalIncomplete)"
removed:
SectionEnd
