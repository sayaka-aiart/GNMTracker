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
ShowLanguageDialog=no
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
LicenseFile={#Stage}\terms.txt
CloseApplications=no
RestartApplications=no
SetupLogging=yes
UsePreviousTasks=no
ChangesAssociations=no

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"

[Messages]
WelcomeLabel1=GNM Tracker {#Version} をセットアップ
WelcomeLabel2=Webカメラで表情・視線・頭の動きを追跡し、VTube Studio などに送るアプリです。%n%n初回はモデルとライブラリを配布元から取得し、このPC用のエンジンを作成します。更新時は対応する共有データを再利用します。%n%n通信量は初回約 6 GB です。システムドライブの空き容量は 20 GB 以上を推奨します。モデル変換には時間がかかります。
LicenseLabel3=利用条件と、外部ソフトウェアのダウンロードについてご確認ください。
FinishedLabel=GNM Tracker の準備ができました。「デモ 1」を選ぶとカメラを使わずに試せます。
FinishedLabelNoIcons=GNM Tracker の準備ができました。インストール先の GNMTracker.exe から起動できます。

[Tasks]
Name: "desktopicon"; Description: "デスクトップにショートカットを作成する"; GroupDescription: "ショートカット"; Flags: unchecked

[Files]
Source: "{#Stage}\SetupBridge.exe"; Flags: dontcopy
Source: "{#Stage}\payload\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\GNM Tracker"; Filename: "{app}\GNMTracker.exe"; WorkingDir: "{app}"
Name: "{group}\使い方"; Filename: "{app}\使い方.txt"
Name: "{group}\パラメーター一覧"; Filename: "{app}\parameters.html"
Name: "{autodesktop}\GNM Tracker"; Filename: "{app}\GNMTracker.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\GNMTracker.exe"; WorkingDir: "{app}"; Description: "GNM Tracker を起動する"; Flags: postinstall nowait skipifsilent; Check: IsReady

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
    Hardware.MsgLabel.Caption := '使用する GPU' + #13#10#13#10 + GPU + #13#10#13#10 +
      'TensorRT 用の基本条件を満たしています。' + #13#10 +
      '最後に合成動画で 5 つの推論モードをテストします。' + #13#10#13#10 +
      'カメラや外部への送信は開始しません。'
  else begin
    case Code of
      3: Failure := 'Compute Capability 7.5 以上の NVIDIA GPU が必要です。';
      4: Failure := 'CUDA 13 に対応した NVIDIA ドライバーに更新してください。';
    else
      Failure := '使用できる NVIDIA GPU を確認できません。GPU とドライバーを確認してください。';
    end;
    Hardware.MsgLabel.Caption := GPU + #13#10#13#10 + Failure;
  end;
end;

procedure InitializeWizard;
begin
  Hardware := CreateOutputMsgPage(wpWelcome, 'GPU の確認',
    '顔の追跡に使用する GPU とドライバーを確認します。', '確認中…');
  Progress := CreateOutputProgressPage('GNM Tracker を準備しています',
    '完了までパソコンをスリープさせずにお待ちください。');
end;

procedure CurPageChanged(PageID: Integer);
begin
  if PageID = Hardware.ID then ProbeGPU;
  if (PageID = wpFinished) and not Ready then begin
    WizardForm.FinishedHeadingLabel.Caption := 'セットアップを再開できます';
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
    Result := 'ほかのファイルがある場所にはインストールできません。新しい専用フォルダーを選んでください。';
end;

procedure UpdatePage;
begin
  Progress.SetText(Heading, Detail + '    ' + IntToStr(Seconds div 60) + ' 分 ' +
    IntToStr(Seconds mod 60) + ' 秒');
  Progress.SetProgress(Step, 100);
end;

procedure OnProgress(const S: String; const Error, FirstLine: Boolean);
var
  N, Divisor: Integer;
begin
  if S = 'TICK' then begin
    Seconds := Seconds + 4;
  end else if S = 'VCRUNTIME' then begin
    Detail := '必要な場合は Microsoft のインストーラーが開きます';
    Log('GNM: VCRUNTIME');
  end else if S = 'PYTHON' then begin
    Step := 2;
    Heading := 'Python の取得と検証';
    Detail := 'Python 3.12.10';
    Log('GNM: PYTHON');
  end else if Pos('PKG [', S) = 1 then begin
    N := StrToIntDef(Copy(S, 6, Pos('/', S) - 6), 0);
    Divisor := StrToIntDef(Copy(S, Pos('/', S) + 1, Pos(']', S) - Pos('/', S) - 1), 0);
    if Divisor < 1 then Exit;
    Step := 3 + 21 * (N - 1) div Divisor;
    Heading := 'ライブラリの取得と検証  ' + IntToStr(N) + ' / ' + IntToStr(Divisor);
    Detail := Copy(S, Pos(']', S) + 2, 64);
    Log('GNM: ' + S);
  end else if Pos('MODEL [', S) = 1 then begin
    Step := 24 + 16 * (StrToIntDef(Copy(S, 8, Pos('/', S) - 8), 1) - 1) div 10;
    Heading := 'モデルの取得と検証';
    Detail := Copy(S, 7, 90);
    Log('GNM: ' + S);
  end else if Pos('CONVERTER [', S) = 1 then begin
    Step := 40;
    Heading := '初回変換用ライブラリの準備';
    Detail := Copy(S, 11, 72);
  end else if Pos('REUSE ', S) = 1 then begin
    Step := 94;
    Heading := '共有データを再利用します';
    Detail := 'モデルと GPU 用エンジンを確認しました';
  end else if Pos('TRANSFER ', S) = 1 then begin
    Detail := 'ダウンロード中  ' + Copy(S, 10, 3) + '%';
  end else if Pos('GPU ', S) = 1 then begin
    N := StrToIntDef(Copy(S, 5, 1), 1);
    Step := 48 + (N - 1) * 12;
    Heading := 'GPU 用エンジンの作成  ' + IntToStr(N) + ' / 4';
    case N of
      1: Detail := '軽量モデル  /  Edge';
      2: Detail := '顔の形状と表情  /  GMR';
      3: Detail := '省メモリモード  /  GMR Streaming';
      4: Detail := '高精度モデル  /  ViT-L';
    end;
    Log('GNM: ' + S);
  end else if S = 'TEST' then begin
    Step := 96;
    Heading := '動作確認';
    Detail := '合成動画で 5 モードを確認しています';
    Log('GNM: TEST');
  end else if S = 'DONE' then begin
    Step := 100;
    Heading := '準備が完了しました';
    Detail := '';
    Log('GNM: DONE');
  end else Exit;
  UpdatePage;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
begin
  if CurStep <> ssPostInstall then Exit;
  Heading := 'Microsoft Visual C++ x64 の確認';
  Detail := '実行に必要なライブラリを確認しています';
  Step := 1;
  Progress.Show;
  try
    UpdatePage;
    Ready := ExecAndLogOutput(Bridge, '--setup', ExpandConstant('{app}'), SW_HIDE,
      ewWaitUntilTerminated, Code, @OnProgress) and (Code = 0) and
      FileExists(ExpandConstant('{app}\runtime\ready'));
    Log('GNM setup result: ' + IntToStr(Code));
    if not Ready then begin
      case Code of
        7: Failure := 'Microsoft Visual C++ x64 を準備できませんでした。管理者の承認と通信環境を確認し、' +
             'GNM Tracker を開いて再開してください。' + #13#10#13#10 +
             'ログ  ' + ExpandConstant('{app}\runtime\vc-runtime.log');
        8: Failure := 'Visual C++ の準備を完了するため、Windows を再起動してから GNM Tracker を開いてください。';
      else
        Failure := 'アプリのファイルは配置済みです。接続、空き容量、GPU ドライバーを確認し、' +
          'GNM Tracker を開いて準備を再開してください。' + #13#10#13#10 +
          'ログ  ' + ExpandConstant('{app}\runtime\installer.log') + '、setup.log';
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
