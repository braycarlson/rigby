#ifndef MyAppVersion
    #error The version comes from build.zig.zon through /DMyAppVersion, which just installer passes.
#endif

#if Ver < EncodeVer(7, 0, 0)
    #error This script needs Inno Setup 7.0.0 or newer.
#endif

#define CameraClass "{{8F2C5A64-3B1D-4E0A-9C48-726967627901}"
#define CameraFile "rigby-camera-1.dll"
#define ClassKey "SOFTWARE\Classes\CLSID"
#define EffectKey "SOFTWARE\Classes\AudioEngine\AudioProcessingObjects"
#define MyAppExeName "rigby.exe"
#define MyAppId "{{11EABBD3-65D6-4C25-9C13-EDEE617B50BB}"
#define MyAppName "rigby"
#define MyAppPublisher "Brayden Carlson"
#define MyAppURL "https://www.braydencarlson.com/"
#define MyReleaseDir "..\zig-out\release"
#define SoundClass "{{8F2C5A64-3B1D-4E0A-9C47-726967627901}"
#define SoundFile "rigby-sound-1.dll"
#define SystemDir "{commonpf}\rigby"

[Setup]
AppId={#MyAppId}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={userpf}\{#MyAppName}
DisableDirPage=yes
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallFilesDir={#SystemDir}
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0.22000
CloseApplications=no
OutputDir=..\zig-out
OutputBaseFilename=rigby-setup
SetupIconFile=..\assets\rigby-icon.ico
SolidCompression=yes
WizardStyle=modern dynamic
PrivilegesRequired=admin
UsedUserAreasWarning=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
Source: "{#MyReleaseDir}\bin\{#CameraFile}"; DestDir: "{#SystemDir}"; Flags: ignoreversion
Source: "{#MyReleaseDir}\bin\{#SoundFile}"; DestDir: "{#SystemDir}"; Flags: ignoreversion
Source: "{#MyReleaseDir}\bin\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MyReleaseDir}\share\licenses\rigby\*"; DestDir: "{app}\licenses"; Flags: ignoreversion
Source: "{src}\models\*"; DestDir: "{localappdata}\{#MyAppName}\models"; Flags: external onlyifdoesntexist recursesubdirs skipifsourcedoesntexist uninsneveruninstall
Source: "{src}\voices\*"; DestDir: "{localappdata}\{#MyAppName}\voices"; Flags: external onlyifdoesntexist recursesubdirs skipifsourcedoesntexist uninsneveruninstall

[Icons]
Name: "{userprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"

[Registry]
Root: HKLM; Subkey: "{#ClassKey}\{#CameraClass}"; ValueType: string; ValueName: ""; ValueData: "rigby camera"; Flags: uninsdeletekey
Root: HKLM; Subkey: "{#ClassKey}\{#CameraClass}\InprocServer32"; ValueType: string; ValueName: ""; ValueData: "{#SystemDir}\{#CameraFile}"
Root: HKLM; Subkey: "{#ClassKey}\{#CameraClass}\InprocServer32"; ValueType: string; ValueName: "ThreadingModel"; ValueData: "Both"
Root: HKLM; Subkey: "{#ClassKey}\{#SoundClass}"; ValueType: string; ValueName: ""; ValueData: "rigby sound effect"; Flags: uninsdeletekey
Root: HKLM; Subkey: "{#ClassKey}\{#SoundClass}\InprocServer32"; ValueType: string; ValueName: ""; ValueData: "{#SystemDir}\{#SoundFile}"
Root: HKLM; Subkey: "{#ClassKey}\{#SoundClass}\InprocServer32"; ValueType: string; ValueName: "ThreadingModel"; ValueData: "Both"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: string; ValueName: "APOInterface0"; ValueData: "{{FD7F2B29-24D0-4B5C-B177-592C39F9CA10}"; Flags: uninsdeletekey
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: string; ValueName: "Copyright"; ValueData: "{#MyAppPublisher}"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: dword; ValueName: "Flags"; ValueData: "15"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: string; ValueName: "FriendlyName"; ValueData: "rigby sound effect"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: dword; ValueName: "MajorVersion"; ValueData: "1"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: dword; ValueName: "MaxInputConnections"; ValueData: "1"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: dword; ValueName: "MaxInstances"; ValueData: "$FFFFFFFF"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: dword; ValueName: "MaxOutputConnections"; ValueData: "1"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: dword; ValueName: "MinInputConnections"; ValueData: "1"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: dword; ValueName: "MinorVersion"; ValueData: "0"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: dword; ValueName: "MinOutputConnections"; ValueData: "1"
Root: HKLM; Subkey: "{#EffectKey}\{#SoundClass}"; ValueType: dword; ValueName: "NumAPOInterfaces"; ValueData: "1"
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "{#MyAppName}"; ValueData: """{app}\{#MyAppExeName}"" --background"; Flags: uninsdeletevalue

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; Flags: nowait postinstall skipifsilent

[Code]
const
    FeatureVectors = 40;
    InstanceCountMax = 8;
    QuitPauseMilliseconds = 500;
    QuitWaitMilliseconds = 10000;
    RetireAttemptsMax = 20;
    RetirePauseMilliseconds = 100;
    RightSynchronize = $00100000;
    RightTerminate = $00000001;
    WaitComplete = 0;
    WindowClass = 'rigby';
    WindowClose = $0010;

function CloseHandle(Handle: THandle): BOOL;
    external 'CloseHandle@kernel32.dll stdcall';

function GetWindowThreadProcessId(Window: HWND; var ProcessId: DWORD): DWORD;
    external 'GetWindowThreadProcessId@user32.dll stdcall';

function IsProcessorFeaturePresent(Feature: DWORD): BOOL;
    external 'IsProcessorFeaturePresent@kernel32.dll stdcall';

function OpenProcess(Access: DWORD; Inherit: BOOL; ProcessId: DWORD): THandle;
    external 'OpenProcess@kernel32.dll stdcall';

function TerminateProcess(Process: THandle; ExitCode: UINT): BOOL;
    external 'TerminateProcess@kernel32.dll stdcall';

function WaitForSingleObject(Handle: THandle; Milliseconds: DWORD): DWORD;
    external 'WaitForSingleObject@kernel32.dll stdcall';

function AccountShared: Boolean;
var
    Code: Integer;
    Parameters: String;
begin
    Parameters := '/c if /i "%LOCALAPPDATA%"=="' + ExpandConstant('{localappdata}') + '" (exit 0) else (exit 1)';

    Result := ExecAsOriginalUser(ExpandConstant('{cmd}'), Parameters, '', SW_HIDE, ewWaitUntilTerminated, Code);

    if Result then
        Result := Code = 0;
end;

procedure DevicesRestore;
var
    Code: Integer;
begin
    if not Exec(ExpandConstant('{app}\{#MyAppExeName}'), '--restore-devices', '', SW_HIDE, ewWaitUntilTerminated, Code) then
        Exit;

    if Code <> 0 then
        Log('rigby restored the sound devices with code ' + IntToStr(Code));
end;

procedure FileRetire(Path: String);
var
    Index: Integer;
    Retired: String;
begin
    for Index := 1 to RetireAttemptsMax do
    begin
        if not FileExists(Path) then
            Exit;

        if DeleteFile(Path) then
            Exit;

        Sleep(RetirePauseMilliseconds);
    end;

    Retired := GenerateUniqueName(ExtractFileDir(Path), '.old');

    if RenameFile(Path, Retired) then
        RestartReplace(Retired, '');
end;

procedure FilesRemove;
begin
    DelTree(ExpandConstant('{userappdata}\{#MyAppName}'), True, True, True);
    DelTree(ExpandConstant('{localappdata}\{#MyAppName}'), True, True, True);
end;

procedure FilesRetire;
begin
    FileRetire(ExpandConstant('{#SystemDir}\{#CameraFile}'));
    FileRetire(ExpandConstant('{#SystemDir}\{#SoundFile}'));
end;

procedure StateRemove;
var
    Directory: String;
begin
    Directory := ExpandConstant('{localappdata}\{#MyAppName}');

    DeleteFile(Directory + '\activate');
    DeleteFile(Directory + '\activate.part');
    DeleteFile(Directory + '\activate.taken');
    DeleteFile(Directory + '\instance.lock');
    DeleteFile(Directory + '\rigby.log');
    DeleteFile(Directory + '\rigby.old.log');
    RemoveDir(Directory);
end;

procedure WindowQuit(Window: HWND);
var
    Process: THandle;
    ProcessId: DWORD;
begin
    GetWindowThreadProcessId(Window, ProcessId);
    Process := OpenProcess(RightSynchronize or RightTerminate, False, ProcessId);
    PostMessage(Window, WindowClose, 0, 0);

    if Process = 0 then
    begin
        Sleep(QuitPauseMilliseconds);
        Exit;
    end;

    if WaitForSingleObject(Process, QuitWaitMilliseconds) <> WaitComplete then
    begin
        TerminateProcess(Process, 1);
        WaitForSingleObject(Process, QuitWaitMilliseconds);
    end;

    CloseHandle(Process);
end;

procedure InstanceQuit;
var
    Index: Integer;
    Window: HWND;
begin
    for Index := 1 to InstanceCountMax do
    begin
        Window := FindWindowByClassName(WindowClass);

        if Window = 0 then
            Exit;

        WindowQuit(Window);
    end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
    Prompt: String;
begin
    if CurUninstallStep <> usUninstall then
        Exit;

    InstanceQuit;
    DevicesRestore;
    FilesRetire;
    StateRemove;

    Prompt := 'Remove the rigby settings, voices and models as well?' + #13#10#13#10 +
        'This deletes ' + ExpandConstant('{userappdata}\{#MyAppName}') + ' and ' +
        ExpandConstant('{localappdata}\{#MyAppName}') + '.' + #13#10#13#10 +
        'Choose No to leave them in place.';

    if SuppressibleMsgBox(Prompt, mbConfirmation, MB_YESNO, IDNO) = IDYES then
        FilesRemove;
end;

function InitializeSetup: Boolean;
begin
    Result := IsProcessorFeaturePresent(FeatureVectors);

    if not Result then
        SuppressibleMsgBox('rigby needs a processor with AVX2.', mbCriticalError, MB_OK, IDOK);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
    if not AccountShared then
    begin
        Result := 'This installer runs under another account than yours. Sign in to Windows with an administrator account and run it again.';
        Exit;
    end;

    InstanceQuit;
    FileRetire(ExpandConstant('{app}\{#MyAppExeName}'));
    FilesRetire;
    Result := '';
end;
