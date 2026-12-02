; Optional Inno Setup 6 wrapper around dist\lml\lml.exe.
; Preferred Windows path for this release: build_windows_exe.bat (exe only).
; Keep AppVersion in sync with VERSION in lml_version.py.

#define AppName "LML"
; Keep in sync with VERSION in lml_version.py.
#define AppVersion "1.0.0-alpha"
#define AppPublisher "nether1082"
#define AppExeName "lml.exe"

[Setup]
AppId={{B2D7A8F1-9C34-4E61-A5F0-1C7D9B3E2A60}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
OutputDir=installer
OutputBaseFilename=LML-{#AppVersion}-Setup
UninstallDisplayName={#AppName}
ArchitecturesInstallIn64BitMode=x64
ArchitecturesAllowed=x64
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"; Flags: unchecked

[Files]
Source: "dist\lml\lml.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "lml_persona.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\LML"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\LML"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "Launch LML"; Flags: postinstall nowait skipifsilent
