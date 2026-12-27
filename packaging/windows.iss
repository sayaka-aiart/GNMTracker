; SPDX-License-Identifier: Apache-2.0
; Build with tools/build_installer.py using the verified Windows setup ZIP.
#define AppName "GNM Tracker"
[Setup]
AppId=GNMTracker.Windows
AppName={#AppName}
AppVersion={#Version}
AppVerName={#AppName} {#Version}
VersionInfoVersion={#Version}.0
VersionInfoDescription=GNM Tracker Setup
DefaultDirName={localappdata}\Programs\GNM Tracker
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
MinVersion=10.0.22000
DisableWelcomePage=no
DisableProgramGroupPage=yes
DisableDirPage=no
WizardStyle=modern dynamic
WizardSizePercent=115
ShowLanguageDialog=yes
LanguageDetectionMethod=uilanguage
Compression=lzma2/normal
SolidCompression=no
OutputDir={#Output}
OutputBaseFilename=GNMTracker-{#Version}-Setup-x64
SetupIconFile={#Stage}\app.ico
WizardImageFile={#Stage}\sidebar.bmp
WizardSmallImageFile={#Stage}\small.bmp
WizardImageStretch=yes
UninstallDisplayIcon={app}\GNMTracker.exe
UninstallDisplayName={#AppName} {#Version}
CloseApplications=no
RestartApplications=no
SetupLogging=yes
UsePreviousTasks=no
ChangesAssociations=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"; LicenseFile: "{#Stage}\payload\packaging\terms-en.txt"
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"; LicenseFile: "{#Stage}\payload\packaging\terms-ja.txt"

[LangOptions]
japanese.DialogFontName=Yu Gothic UI
japanese.WelcomeFontName=Yu Gothic UI

[Messages]
SelectLanguageTitle=Setup language / セットアップ言語
SelectLanguageLabel=Choose a language.%n言語を選択してください。
japanese.WelcomeLabel1=GNM Tracker {#Version} をセットアップ
english.WelcomeLabel1=Set up GNM Tracker {#Version}
japanese.WelcomeLabel2=Webカメラで表情・視線・頭の動きを追跡し、VTube Studio などに送るアプリです。%n%n初回は「軽量 · Edge」に必要なファイルだけを取得します。ほかのモデルは起動後に「モデル管理」から追加できます。%n%n通信量は初回約 5 GB です。システムドライブの空き容量は 20 GB 以上を推奨します。モデル変換には時間がかかります。
english.WelcomeLabel2=Track facial expressions, gaze and head movement with a webcam and send the results to apps such as VTube Studio.%n%nSetup downloads only the files needed for Lightweight Edge. Add other models later under Models.%n%nThe first setup downloads about 5 GB. We recommend 20 GB of free space on your system drive. Building the engines may take several minutes.
japanese.LicenseLabel3=利用条件と、外部ソフトウェアのダウンロードについてご確認ください。
english.LicenseLabel3=Please review the terms and the software that setup will download.
japanese.FinishedLabel=GNM Tracker の準備ができました。「デモ 1」を選ぶとカメラを使わずに試せます。
english.FinishedLabel=GNM Tracker is ready. Select Demo 1 to try it without using a camera.
japanese.FinishedLabelNoIcons=GNM Tracker の準備ができました。インストール先の GNMTracker.exe から起動できます。
english.FinishedLabelNoIcons=GNM Tracker is ready. Open GNMTracker.exe in the installation folder to start the app.

[CustomMessages]
japanese.DesktopIcon=デスクトップにショートカットを作成する
english.DesktopIcon=Create a desktop shortcut
japanese.Shortcuts=ショートカット
english.Shortcuts=Shortcuts
japanese.Parameters=パラメーター一覧
english.Parameters=Parameter list (Japanese)
japanese.StartApp=GNM Tracker を起動する
english.StartApp=Launch GNM Tracker
japanese.GpuName=使用する GPU
english.GpuName=Tracking GPU
japanese.GpuReady=TensorRT 用の基本条件を満たしています。
english.GpuReady=This GPU meets the basic requirements for TensorRT.
japanese.TestInfo=最後に合成動画で「軽量 · Edge」をテストします。
english.TestInfo=Setup will test Lightweight Edge using synthetic video.
japanese.NoCamera=カメラや外部への送信は開始しません。
english.NoCamera=Your camera and external tracking output will stay off.
japanese.GpuOld=Compute Capability 7.5 以上の NVIDIA GPU が必要です。
english.GpuOld=An NVIDIA GPU with compute capability 7.5 or higher is required.
japanese.DriverOld=CUDA 13 に対応した NVIDIA ドライバーに更新してください。
english.DriverOld=Update your NVIDIA driver to a version that supports CUDA 13.
japanese.GpuMissing=使用できる NVIDIA GPU を確認できません。GPU とドライバーを確認してください。
english.GpuMissing=No compatible NVIDIA GPU was found. Check your GPU and driver.
japanese.GpuCheck=GPU の確認
english.GpuCheck=GPU check
japanese.GpuInfo=顔の追跡に使用する GPU とドライバーを確認します。
english.GpuInfo=Check the GPU and driver used for face tracking.
japanese.CheckingGpu=確認中…
english.CheckingGpu=Checking…
japanese.PreparingApp=GNM Tracker を準備しています
english.PreparingApp=Setting up GNM Tracker
japanese.KeepAwake=完了までパソコンをスリープさせずにお待ちください。
english.KeepAwake=Keep your PC awake until setup finishes.
japanese.ResumeSetup=セットアップを再開できます
english.ResumeSetup=You can resume setup
japanese.DedicatedDir=ほかのファイルがある場所にはインストールできません。新しい専用フォルダーを選んでください。
english.DedicatedDir=This folder contains other files. Choose a new folder for GNM Tracker.
japanese.VcInfo=必要な場合は Microsoft のインストーラーが開きます
english.VcInfo=The Microsoft installer will open if needed.
japanese.PythonStage=Python の取得と検証
english.PythonStage=Downloading and verifying Python
japanese.ModelStage=モデルの取得と検証
english.ModelStage=Downloading and verifying models
japanese.ConverterStage=初回変換用ライブラリの準備
english.ConverterStage=Preparing model conversion tools
japanese.ReuseStage=共有データを再利用します
english.ReuseStage=Reusing existing files
japanese.ReuseInfo=モデルと GPU 用エンジンを確認しました
english.ReuseInfo=Compatible models and GPU engines found
japanese.EdgeModel=軽量モデル  /  Edge
english.EdgeModel=Lightweight model  /  Edge
japanese.StreamModel=表情推定  /  GMR Streaming
english.StreamModel=Expressions  /  GMR Streaming
japanese.TestStage=動作確認
english.TestStage=Testing GNM Tracker
japanese.TestingModes=合成動画で軽量モデルを確認しています
english.TestingModes=Testing Lightweight Edge with synthetic video
japanese.ReadyStage=準備が完了しました
english.ReadyStage=Setup complete
japanese.CheckVc=Microsoft Visual C++ x64 の確認
english.CheckVc=Checking Microsoft Visual C++ x64
japanese.RequiredLibs=実行に必要なライブラリを確認しています
english.RequiredLibs=Checking required libraries
japanese.RestartVc=Visual C++ の準備を完了するため、Windows を再起動してから GNM Tracker を開いてください。
english.RestartVc=Restart Windows to finish installing Visual C++, then open GNM Tracker.
japanese.LibraryStage=ライブラリの取得と検証
english.LibraryStage=Checking and installing libraries
japanese.TransferStage=ダウンロード中
english.TransferStage=Downloading
japanese.EngineStage=GPU 用エンジンの作成
english.EngineStage=Building GPU engines
japanese.LogPath=ログ
english.LogPath=Log
japanese.Elapsed=%1 分 %2 秒
english.Elapsed=%1 min %2 sec
japanese.FailedVc=Microsoft Visual C++ x64 を準備できませんでした。管理者の承認と通信環境を確認し、GNM Tracker を開いて再開してください。
english.FailedVc=Could not set up Microsoft Visual C++ x64. Check your connection and open GNM Tracker again. Approve the administrator prompt when it appears.
japanese.FailedSetup=アプリのファイルは配置済みです。接続、空き容量、GPU ドライバーを確認し、GNM Tracker を開いて準備を再開してください。
english.FailedSetup=The app files are installed. Check your connection, free disk space and GPU driver, then open GNM Tracker to resume setup.

[Tasks]
Name: "desktopicon"; Description: "{cm:DesktopIcon}"; GroupDescription: "{cm:Shortcuts}"; Flags: unchecked

[Files]
Source: "{#Stage}\SetupBridge.exe"; Flags: dontcopy
Source: "{#Stage}\payload\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; On a language change, retire only shortcuts that still point at this installation.
Type: files; Name: "{group}\使い方.lnk"; Languages: english; Check: IsGuideLink('使い方', '使い方.txt')
Type: files; Name: "{group}\パラメーター一覧.lnk"; Languages: english; Check: IsGuideLink('パラメーター一覧', 'parameters.html')
Type: files; Name: "{group}\User guide.lnk"; Languages: japanese; Check: IsGuideLink('User guide', 'README.en.md')
Type: files; Name: "{group}\Parameter list (Japanese).lnk"; Languages: japanese; Check: IsGuideLink('Parameter list (Japanese)', 'parameters.html')

[Icons]
Name: "{group}\GNM Tracker"; Filename: "{app}\GNMTracker.exe"; WorkingDir: "{app}"
Name: "{group}\使い方"; Filename: "{app}\使い方.txt"; Languages: japanese
Name: "{group}\User guide"; Filename: "{sys}\notepad.exe"; Parameters: """{app}\README.en.md"""; Languages: english
Name: "{group}\{cm:Parameters}"; Filename: "{app}\parameters.html"
Name: "{autodesktop}\GNM Tracker"; Filename: "{app}\GNMTracker.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\GNMTracker.exe"; WorkingDir: "{app}"; Description: "{cm:StartApp}"; Flags: postinstall nowait skipifsilent; Check: IsReady

[UninstallDelete]
; Only private application folders in the dedicated installation directory.
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\models\engines"
Type: files; Name: "{app}\self-test.json"
Type: filesandordirs; Name: "{app}\tools\__pycache__"
Type: filesandordirs; Name: "{app}\src\__pycache__"
Type: filesandordirs; Name: "{app}\packaging\__pycache__"
#include AddBackslash(Stage) + "vendor-cache.iss"

[Code]
var
  Hardware: TOutputMsgWizardPage;
  Progress: TOutputProgressWizardPage;
  GPU, Failure, Detail, Heading: String;
  Compatible, Ready, CheckedGPU: Boolean;
  Step, Seconds: Integer;

function Bridge: String;
begin
  Result := ExpandConstant('{tmp}\SetupBridge.exe');
end;

function IsReady: Boolean;
begin
  Result := Ready;
end;

function IsGuideLink(const Name, Document: String): Boolean;
var
  Path, Target, Args: String;
  Shell, Link: Variant;
begin
  Result := False;
  Path := ExpandConstant('{group}\') + Name + '.lnk';
  if not FileExists(Path) or not FileExists(ExpandConstant('{app}\unins000.exe')) then Exit;
  Target := ExpandConstant('{app}\') + Document;
  Args := '';
  if Document = 'README.en.md' then begin
    Args := '"' + Target + '"';
    Target := ExpandConstant('{sys}\notepad.exe');
  end;
  try
    Shell := CreateOleObject('WScript.Shell');
    Link := Shell.CreateShortcut(Path);
    Result := (CompareText(Link.TargetPath, Target) = 0) and (CompareText(Link.Arguments, Args) = 0);
  except
    Log('Keeping unverified shortcut: ' + Path);
  end;
end;

procedure GPUOutput(const S: String; const Error, FirstLine: Boolean);
begin
  if Pos('  /  SM ', S) > 0 then GPU := S;
end;

procedure ProbeGPU;
var
  Code: Integer;
begin
  if CheckedGPU then Exit;
  CheckedGPU := True;
  ExtractTemporaryFile('SetupBridge.exe');
  GPU := '';
  Compatible := ExecAndLogOutput(Bridge, '--probe', ExpandConstant('{tmp}'),
     SW_HIDE, ewWaitUntilTerminated, Code, @GPUOutput) and (Code = 0) and (GPU <> '');
  Log('GNM GPU: ' + GPU + ' / probe=' + IntToStr(Code));
  if Compatible then
    Hardware.MsgLabel.Caption := CustomMessage('GpuName') + #13#10#13#10 + GPU + #13#10#13#10 +
      CustomMessage('GpuReady') + #13#10 +
      CustomMessage('TestInfo') + #13#10#13#10 +
      CustomMessage('NoCamera')
  else begin
    case Code of
      3: Failure := CustomMessage('GpuOld');
      4: Failure := CustomMessage('DriverOld');
    else
      Failure := CustomMessage('GpuMissing');
    end;
    Hardware.MsgLabel.Caption := GPU + #13#10#13#10 + Failure;
  end;
  { The placeholder is one line. Reserve space for the full result after probing. }
  Hardware.MsgLabel.AutoSize := False;
  Hardware.MsgLabel.WordWrap := True;
  Hardware.MsgLabel.Height := Hardware.SurfaceHeight - Hardware.MsgLabel.Top;
end;

procedure InitializeWizard;
begin
  Hardware := CreateOutputMsgPage(wpWelcome, CustomMessage('GpuCheck'),
    CustomMessage('GpuInfo'), CustomMessage('CheckingGpu'));
  Progress := CreateOutputProgressPage(CustomMessage('PreparingApp'),
    CustomMessage('KeepAwake'));
end;

procedure CurPageChanged(PageID: Integer);
begin
  if PageID = Hardware.ID then ProbeGPU;
  if (PageID = wpFinished) and not Ready then begin
    WizardForm.FinishedHeadingLabel.Caption := CustomMessage('ResumeSetup');
    WizardForm.FinishedLabel.Caption := Failure;
  end;
end;

function NextButtonClick(PageID: Integer): Boolean;
begin
  Result := True;
  if PageID = Hardware.ID then begin
    ProbeGPU;
    Result := Compatible;
    if not Result then SuppressibleMsgBox(Failure, mbError, MB_OK, IDOK);
  end;
end;

function DirIsEmpty(const Folder: String): Boolean;
var
  Item: TFindRec;
begin
  Result := True;
  if FindFirst(AddBackslash(Folder) + '*', Item) then
  try
    repeat
      if (Item.Name <> '.') and (Item.Name <> '..') then begin
        Result := False;
        Exit;
      end;
    until not FindNext(Item);
  finally
    FindClose(Item);
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Folder: String;
begin
  Result := '';
  ProbeGPU;
  if not Compatible then begin Result := Failure; Exit; end;
  Folder := ExpandConstant('{app}');
  if DirExists(Folder) and not DirIsEmpty(Folder) and
     not (FileExists(Folder + '\unins000.exe') and FileExists(Folder + '\GNMTracker.exe')
          and FileExists(Folder + '\packaging\windows.lock')) then
    Result := CustomMessage('DedicatedDir');
end;

procedure UpdatePage;
begin
  Progress.SetText(Heading, Detail + '    ' +
    FmtMessage(CustomMessage('Elapsed'), [IntToStr(Seconds div 60), IntToStr(Seconds mod 60)]));
  Progress.SetProgress(Step, 100);
end;

procedure OnProgress(const S: String; const Error, FirstLine: Boolean);
var
  N, Divisor: Integer;
begin
  if S = 'TICK' then begin
    Seconds := Seconds + 4;
  end else if S = 'VCRUNTIME' then begin
    Detail := CustomMessage('VcInfo');
    Log('GNM: VCRUNTIME');
  end else if S = 'PYTHON' then begin
    Step := 2;
    Heading := CustomMessage('PythonStage');
    Detail := 'Python 3.12.10';
    Log('GNM: PYTHON');
  end else if Pos('PKG [', S) = 1 then begin
    N := StrToIntDef(Copy(S, 6, Pos('/', S) - 6), 0);
    Divisor := StrToIntDef(Copy(S, Pos('/', S) + 1, Pos(']', S) - Pos('/', S) - 1), 0);
    if Divisor < 1 then Exit;
    Step := 3 + 21 * (N - 1) div Divisor;
    Heading := CustomMessage('LibraryStage') + '  ' + IntToStr(N) + ' / ' + IntToStr(Divisor);
    Detail := Copy(S, Pos(']', S) + 2, 64);
    Log('GNM: ' + S);
  end else if Pos('MODEL [', S) = 1 then begin
    N := StrToIntDef(Copy(S, 8, Pos('/', S) - 8), 1);
    Divisor := StrToIntDef(Copy(S, Pos('/', S) + 1, Pos(']', S) - Pos('/', S) - 1), 0);
    if Divisor < 1 then Exit;
    Step := 24 + 16 * (N - 1) div Divisor;
    Heading := CustomMessage('ModelStage');
    Detail := Copy(S, 7, 90);
    Log('GNM: ' + S);
  end else if Pos('CONVERTER [', S) = 1 then begin
    Step := 40;
    Heading := CustomMessage('ConverterStage');
    Detail := Copy(S, 11, 72);
  end else if Pos('REUSE ', S) = 1 then begin
    Step := 94;
    Heading := CustomMessage('ReuseStage');
    Detail := CustomMessage('ReuseInfo');
  end else if Pos('TRANSFER ', S) = 1 then begin
    Detail := CustomMessage('TransferStage') + '  ' + Copy(S, 10, 3) + '%';
  end else if Pos('GPU ', S) = 1 then begin
    N := StrToIntDef(Copy(S, 5, 1), 1);
    Step := 48 + (N - 1) * 24;
    Heading := CustomMessage('EngineStage') + '  ' + IntToStr(N) + ' / 2';
    case N of
      1: Detail := CustomMessage('EdgeModel');
      2: Detail := CustomMessage('StreamModel');
    end;
    Log('GNM: ' + S);
  end else if S = 'TEST' then begin
    Step := 96;
    Heading := CustomMessage('TestStage');
    Detail := CustomMessage('TestingModes');
    Log('GNM: TEST');
  end else if S = 'DONE' then begin
    Step := 100;
    Heading := CustomMessage('ReadyStage');
    Detail := '';
    Log('GNM: DONE');
  end else Exit;
  UpdatePage;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
  LanguageCode: String;
begin
  if CurStep <> ssPostInstall then Exit;
  Heading := CustomMessage('CheckVc');
  Detail := CustomMessage('RequiredLibs');
  Step := 1;
  Progress.Show;
  try
    UpdatePage;
    if ActiveLanguage = 'english' then LanguageCode := 'en' else LanguageCode := 'ja';
    Ready := ExecAndLogOutput(Bridge, '--setup ' + LanguageCode, ExpandConstant('{app}'), SW_HIDE,
      ewWaitUntilTerminated, Code, @OnProgress) and (Code = 0) and
      FileExists(ExpandConstant('{app}\runtime\ready'));
    Log('GNM setup result: ' + IntToStr(Code));
    if not Ready then begin
      case Code of
        7: Failure := CustomMessage('FailedVc') + #13#10#13#10 +
             CustomMessage('LogPath') + '  ' + ExpandConstant('{app}\runtime\vc-runtime.log');
        8: Failure := CustomMessage('RestartVc');
      else
        Failure := CustomMessage('FailedSetup') + #13#10#13#10 +
          CustomMessage('LogPath') + '  ' + ExpandConstant('{app}\runtime\installer.log') + ', setup.log';
      end;
      SuppressibleMsgBox(Failure, mbError, MB_OK, IDOK);
    end;
  finally
    Progress.Hide;
  end;
end;

function GetCustomSetupExitCode: Integer;
begin
  if Ready then Result := 0 else Result := 10;
end;
