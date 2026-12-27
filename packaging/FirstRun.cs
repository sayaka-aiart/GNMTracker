// SPDX-License-Identifier: Apache-2.0
// ZIP setup runs before Python or Qt is available. Keep the UI in the launcher.
using System;
using System.ComponentModel;
using System.Drawing;
using System.IO;
using System.Windows.Forms;

internal sealed class FirstRun : Form
{
    readonly Label heading = new Label();
    readonly Label description = new Label();
    readonly Label status = new Label();
    readonly ComboBox language = new ComboBox();
    readonly Button terms = new Button();
    readonly Button start = new Button();
    readonly Button cancel = new Button();
    readonly ProgressBar progress = new ProgressBar();
    bool busy;
    internal bool Failed { get; private set; }

    internal FirstRun(string title)
    {
        Text = title;
        StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        MinimizeBox = false;
        // Segoe UI alone can show boxes for Japanese in an English Windows session.
        var bilingual = new Font("Yu Gothic UI", 10);
        Font = bilingual.Name == "Yu Gothic UI" ? bilingual : new Font(SystemFonts.MessageBoxFont.FontFamily, 10);
        AutoScaleDimensions = new SizeF(96, 96);
        AutoScaleMode = AutoScaleMode.Dpi;
        ClientSize = new Size(610, 400);
        BackColor = SystemColors.Window;
        ForeColor = SystemColors.WindowText;
        var icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        if (icon != null) Icon = icon;

        heading.SetBounds(24, 20, 401, 40);
        heading.Font = new Font(Font.FontFamily, 15, FontStyle.Bold);
        language.SetBounds(446, 23, 140, 32);
        language.Name = "language";
        language.AccessibleName = "Language / 言語";
        language.DropDownStyle = ComboBoxStyle.DropDownList;
        language.Items.AddRange(new string[] {"日本語", "English"});
        language.SelectedIndex = Launcher.English ? 1 : 0;
        language.SelectedIndexChanged += delegate {
            Launcher.English = language.SelectedIndex == 1;
            Translate();
        };
        description.SetBounds(25, 76, 560, 245);
        description.UseMnemonic = false;
        status.SetBounds(25, 238, 560, 64);
        status.UseMnemonic = false;
        status.AutoEllipsis = true;
        progress.SetBounds(25, 311, 560, 12);
        progress.Style = ProgressBarStyle.Marquee;
        progress.MarqueeAnimationSpeed = 30;
        progress.Visible = status.Visible = false;

        terms.SetBounds(24, 341, 152, 36);
        cancel.SetBounds(281, 341, 121, 36);
        start.SetBounds(412, 341, 174, 36);
        foreach (var button in new [] {terms, start, cancel})
            button.UseVisualStyleBackColor = true;
        terms.Click += delegate { ShowTerms(); };
        cancel.DialogResult = DialogResult.Cancel;
        CancelButton = cancel;
        start.Click += delegate { Install(); };
        Controls.AddRange(new Control[] {language, heading, description, terms, start, cancel, status, progress});
        Translate();
    }

    void Translate()
    {
        heading.Text = Launcher.Local("GNM Tracker のセットアップ", "Set up GNM Tracker");
        description.Text = Launcher.Local(
            "初回は Hybrid 用のモデルと実行環境を準備します。モデルは約 90 MB です。別途、数 GB のライブラリと変換ツールを取得します。空き容量は 20 GB 以上を推奨します。\n\n" +
            "Google GNM、OpenCV YuNet、Python、TensorRT、CUDA、Qt for Python（LGPLv3）などを各配布元から取得します。Visual C++ x64 が不足している場合は Microsoft から取得し、管理者の承認を求めます。\n\n" +
            "対応するモデルとライブラリは同じ Windows ユーザーで共有します。動作確認には合成動画を使用し、カメラは起動しません。開始前に利用条件をご確認ください。",
            "Hybrid setup downloads about 90 MB of models plus several GB of libraries and conversion tools. Allow 20 GB of free space.\n\n" +
            "Setup gets Google GNM, OpenCV YuNet, Python, TensorRT, CUDA, Qt for Python (LGPLv3) and other components from their publishers. If Visual C++ x64 is missing, Windows will ask for administrator approval to install it from Microsoft.\n\n" +
            "Compatible versions share models and libraries for this Windows account. Tests use synthetic video and leave your camera off. Please review the terms before starting.");
        terms.Text = Launcher.Local("利用条件を読む", "View terms");
        start.Text = Launcher.Local("セットアップ開始", "Start setup");
        cancel.Text = Launcher.Local("キャンセル", "Cancel");
    }

    void ShowTerms()
    {
        try
        {
            string file = Launcher.Local(@"packaging\terms-ja.txt", @"packaging\terms-en.txt");
            using (var viewer = new Form())
            {
                viewer.Text = Launcher.Local("利用条件と入手先", "Terms and sources");
                viewer.Icon = Icon;
                viewer.StartPosition = FormStartPosition.CenterParent;
                viewer.Font = Font;
                viewer.Size = new Size(740, 540);
                viewer.MinimizeBox = false;
                viewer.ShowInTaskbar = false;
                var text = new RichTextBox {
                    ReadOnly = true, Dock = DockStyle.Fill, DetectUrls = false,
                    BackColor = SystemColors.Window, BorderStyle = BorderStyle.None,
                    Text = File.ReadAllText(file)
                };
                var close = new Button {
                    Text = Launcher.Local("閉じる", "Close"), Dock = DockStyle.Bottom,
                    Height = 38, DialogResult = DialogResult.Cancel
                };
                viewer.Padding = new Padding(16);
                viewer.Controls.Add(text);
                viewer.Controls.Add(close);
                viewer.CancelButton = close;
                viewer.ShowDialog(this);
            }
        }
        catch (Exception e)
        {
            MessageBox.Show(this, Launcher.Local("利用条件を開けません。ZIP をすべて展開してください。",
                "Could not open the terms. Extract all files from the ZIP.") + "\n\n" + e.Message,
                Text, MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    // The same stage identifiers drive the Inno wizard. Never display raw log lines.
    internal static string Stage(string line)
    {
        if (line == "VCRUNTIME") return Launcher.Local("Microsoft Visual C++ x64 を確認しています",
            "Checking Microsoft Visual C++ x64");
        if (line == "PYTHON") return Launcher.Local("Python を準備しています", "Preparing Python");
        if (line.StartsWith("REUSE ")) return Launcher.Local("既存のモデルと GPU 用エンジンを再利用します",
            "Reusing compatible models and GPU engine");
        if (line.StartsWith("TRANSFER ")) return Launcher.Local("ダウンロード中  ", "Downloading  ") + line.Substring(9) + "%";
        if (line.StartsWith("PKG ")) return Launcher.Local("ライブラリを確認しています  ", "Checking libraries  ") + line.Substring(4);
        if (line.StartsWith("MODEL ")) return Launcher.Local("モデルを確認しています  ", "Checking models  ") + line.Substring(6);
        if (line.StartsWith("CONVERTER ")) return Launcher.Local("変換ツールを準備しています  ", "Preparing conversion tools  ") + line.Substring(10);
        if (line.StartsWith("GPU ")) return Launcher.Local("Hybrid 用の GPU エンジンを作成しています",
            "Building the Hybrid GPU engine");
        if (line == "TEST") return Launcher.Local("合成動画で Hybrid を確認しています",
            "Testing Hybrid with synthetic video");
        if (line == "DONE") return Launcher.Local("準備が完了しました", "Setup complete");
        return null;
    }

    static string Failure(int code)
    {
        switch (code)
        {
            case 2: return Launcher.Local("NVIDIA GPU とドライバーを確認してください。",
                "Could not find a compatible NVIDIA GPU. Check the GPU and its driver.");
            case 3: return Launcher.Local("Compute Capability 7.5 以上の NVIDIA GPU が必要です。",
                "An NVIDIA GPU with compute capability 7.5 or higher is required.");
            case 4: return Launcher.Local("CUDA 13 に対応した NVIDIA ドライバーに更新してください。",
                "Update your NVIDIA driver to a version that supports CUDA 13.");
            case 7: return Launcher.Local(
                "Visual C++ x64 を準備できません。インターネット接続と管理者の承認を確認してください。\nログ  ",
                "Could not set up Visual C++ x64. Check your connection and approve the administrator prompt.\nLog  ") +
                @"runtime\vc-runtime.log";
            case 8: return Launcher.Local("Windows を再起動してから GNM Tracker をもう一度開いてください。",
                "Restart Windows to finish installing Visual C++, then open GNM Tracker again.");
            default: return Launcher.Local(
                "接続、空き容量、GPU ドライバーを確認し、もう一度開いて再開してください。\nログ  ",
                "Check your connection, free disk space and GPU driver. Open GNM Tracker again to resume.\nLogs  ") +
                @"runtime\installer.log, runtime\setup.log";
        }
    }

    void Install()
    {
        busy = true;
        terms.Visible = start.Visible = language.Enabled = cancel.Visible = false;
        CancelButton = null;
        heading.Text = Launcher.Local("準備しています", "Setting up GNM Tracker");
        description.Height = status.Top - description.Top;
        description.Text = Launcher.Local(
            "作成と確認が終わるまで、パソコンをスリープさせずにお待ちください。Microsoft の確認画面が表示されたら内容をご確認ください。\n\n完了後にアプリが開きます。",
            "Keep your PC awake until setup finishes. If Windows asks for permission to install Microsoft Visual C++, review the prompt to continue.\n\nGNM Tracker will open when setup is complete.");
        progress.Visible = status.Visible = true;
        status.Text = Launcher.Local("GPU を確認しています", "Checking your GPU");
        var worker = new BackgroundWorker();
        worker.DoWork += delegate(object sender, DoWorkEventArgs e) {
            int code;
            try { code = SetupBridge.Probe(); }
            catch (DllNotFoundException) { code = 2; }
            if (code == 0)
                code = SetupBridge.Install(delegate(string line) {
                    string message = Stage(line);
                    if (message != null) BeginInvoke(new Action(() => status.Text = message));
                });
            e.Result = code;
        };
        worker.RunWorkerCompleted += delegate(object sender, RunWorkerCompletedEventArgs e) {
            busy = false;
            worker.Dispose();
            Failed = e.Error != null || (int)e.Result != 0;
            if (Failed)
            {
                string reason = e.Error != null ? e.Error.Message : Failure((int)e.Result);
                MessageBox.Show(this, reason, Launcher.Local("セットアップを完了できませんでした",
                    "Setup could not finish"), MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            DialogResult = Failed ? DialogResult.Abort : DialogResult.OK;
        };
        worker.RunWorkerAsync();
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        // Avoid orphaning a downloader or GPU builder while it owns the setup lock.
        if (busy && e.CloseReason == CloseReason.UserClosing) e.Cancel = true;
        base.OnFormClosing(e);
    }
}
