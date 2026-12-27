// SPDX-License-Identifier: Apache-2.0
using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("GNM Tracker")]
[assembly: AssemblyProduct("GNM Tracker")]
[assembly: AssemblyVersion("0.52.1.0")]

internal static class Launcher
{
    const string Title = "GNM Tracker 0.52.1";
    const string PythonUrl = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip";
    const string PythonHash = "4ACBED6DD1C744B0376E3B1CF57CE906F9DC9E95E68824584C8099A63025A3C3";

    internal static string Shared
    {
        get { return Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA"), "GNMTracker", "shared"); }
    }

    internal static string Runtime
    {
        get
        {
            using (var sha = SHA256.Create())
            {
                string pins = File.ReadAllText(@"packaging\windows.lock").Replace("\r", "");
                byte[] hash = sha.ComputeHash(Encoding.ASCII.GetBytes(PythonHash + "\n" + pins));
                return Path.Combine(Shared, "runtime", BitConverter.ToString(hash).Replace("-", "").Substring(0, 24));
            }
        }
    }

    internal static string Python { get { return Path.Combine(Runtime, "python", "python.exe"); } }

    internal static FileStream BeginSetup()
    {
        Directory.CreateDirectory("runtime");
        Directory.CreateDirectory(Runtime);
        try {
            return File.Open(Path.Combine(Shared, "setup.lock"), FileMode.OpenOrCreate, FileAccess.Write, FileShare.None);
        } catch (IOException) {
            throw new IOException("別のセットアップが実行中です。完了後にもう一度起動してください。");
        }
    }

    static int Run(string program, string arguments, bool visible)
    {
        var start = new ProcessStartInfo(Path.GetFullPath(program), arguments);
        start.UseShellExecute = false;
        start.CreateNoWindow = !visible;
        start.EnvironmentVariables["PYTHONUTF8"] = "1";
        using (var process = Process.Start(start))
        {
            process.WaitForExit();
            return process.ExitCode;
        }
    }

    // Both entry points are x64. Check the files used by ONNX, Qt and LiteRT
    // in System32, independent of DLLs bundled in a particular Python wheel.
    const string VcHash = "7ACA0477C32519E54D888102ECF02495C8C05F83D61858A73BF75958DDC29835";
    const string VcUrl = "https://download.visualstudio.microsoft.com/download/pr/" +
        "c5d455ba-0384-409f-a5c4-c8faba4b0205/" + VcHash + "/VC_redist.x64.exe";
    const string VcLog = @"runtime\vc-runtime.log";

    internal static bool HasVisualCpp(string system)
    {
        foreach (var file in new[] { "msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll",
                                      "vcruntime140_1.dll", "vcruntime140_threads.dll" })
            if (!File.Exists(Path.Combine(system, file))) return false;
        return true;
    }

    static void LogVc(string message)
    {
        File.AppendAllText(VcLog, DateTime.Now.ToString("s") + "  " + message + Environment.NewLine);
    }

    static bool RepairVisualCpp()
    {
        const string key = @"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64";
        foreach (var view in new[] { Microsoft.Win32.RegistryView.Registry32, Microsoft.Win32.RegistryView.Registry64 })
        using (var machine = Microsoft.Win32.RegistryKey.OpenBaseKey(Microsoft.Win32.RegistryHive.LocalMachine, view))
        using (var vc = machine.OpenSubKey(key))
        {
            if (vc != null && Convert.ToInt32(vc.GetValue("Installed")) == 1 &&
                Convert.ToString(vc.GetValue("Version")).TrimStart('v', 'V') == "14.52.37025.0")
                return true;
        }
        return false;
    }

    // Only the pinned Microsoft installer may request elevation. Run it after
    // the user accepts setup, before downloading the large conversion wheels.
    internal static bool PrepareVisualCpp()
    {
        string system = Environment.SystemDirectory;
        if (HasVisualCpp(system))
        {
            LogVc("Visual C++ x64 already present. Skipping download.");
            return true;
        }
        string temp = Path.Combine(Path.GetTempPath(), "GNM-vc-" + Guid.NewGuid().ToString("N"));
        string exe = Path.Combine(temp, "VC_redist.x64.exe");
        try
        {
            Directory.CreateDirectory(temp);
            LogVc("Missing Visual C++ x64 dependencies. Downloading " + VcUrl);
            if (Run(Path.Combine(system, "curl.exe"),
                    "-q --proto =https --proto-redir =https --retry 3 --connect-timeout 30 -fsSL " +
                    VcUrl + " -o \"" + exe + "\"", false) != 0)
                throw new IOException("Microsoft からのダウンロードに失敗しました。");
            using (var sha = SHA256.Create())
            using (var stream = File.OpenRead(exe))
            {
                if (BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "") != VcHash)
                    throw new InvalidDataException("Visual C++ の SHA-256 が一致しません。");
                string action = RepairVisualCpp() ? "/repair" : "/install";
                LogVc("Verified SHA-256 " + VcHash + "  " + action);
                var info = new ProcessStartInfo(exe, action + " /passive /norestart");
                info.WorkingDirectory = temp;
                info.UseShellExecute = true;
                info.Verb = "runas";
                using (var process = Process.Start(info))
                {
                    process.WaitForExit();
                    int code = process.ExitCode;
                    LogVc("Microsoft installer exit " + code);
                    if (code == 3010 || code == 1641) return false;
                    if ((code != 0 && (code & 0xffff) != 1638) || !HasVisualCpp(system))
                        throw new IOException("必要な DLL を確認できません。終了コード " + code);
                }
            }
            LogVc("Visual C++ x64 ready.");
            return true;
        }
        catch (Exception error)
        {
            LogVc(error.ToString());
            throw new IOException("Microsoft Visual C++ x64 を準備できませんでした。\n" + error.Message +
                "\n管理者の承認と通信環境を確認し、再度起動してください。\nログ  " + VcLog, error);
        }
        finally
        {
            try { File.Delete(exe); Directory.Delete(temp); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }

    internal static void PreparePython(bool visible = true)
    {
        string target = Path.GetDirectoryName(Python);
        if (File.Exists(Python) && File.Exists(Path.Combine(target, "python312._pth"))
            && File.Exists(Path.Combine(target, "pythonw.exe"))) return;
        string zip = Path.Combine(Runtime, "python-3.12.10.zip");
        var curl = Path.Combine(Environment.SystemDirectory, "curl.exe");
        if (Run(curl, "-q --proto =https --proto-redir =https --retry 3 -fL " +
                PythonUrl + " -o \"" + zip + "\"", visible) != 0)
            throw new IOException("Pythonを公式サイトから取得できませんでした。");
        using (var sha = SHA256.Create())
        using (var stream = File.OpenRead(zip))
        {
            if (BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "") != PythonHash)
                throw new InvalidDataException("PythonのSHA-256が一致しません。");
        }
        string temp = Path.Combine(Runtime, "python-" + Guid.NewGuid().ToString("N"));
        ZipFile.ExtractToDirectory(zip, temp);
        File.WriteAllText(Path.Combine(temp, "python312._pth"),
            "python312.zip\r\n.\r\n..\\packages\r\nimport site\r\n", Encoding.ASCII);
        if (Directory.Exists(target)) Directory.Move(target, temp + "-old");
        Directory.Move(temp, target);
        File.Delete(zip);
    }

    static bool Confirm()
    {
        while (true)
        {
            var choice = MessageBox.Show(
                "GNM・YuNetモデル、Python、TensorRT・CUDA、Qt for Python（LGPLv3）などを各配布元から取得します。\n" +
                "Visual C++ x64 が不足している場合は Microsoft から取得し、管理者の承認を求めます。\n" +
                "初回の通信は約6 GBです。モデル変換とGPU用エンジンの作成には時間がかかります。\n" +
                "同じユーザーの対応版でモデルとライブラリを共有します。カメラは開始しません。\n\n" +
                "各提供元の利用条件を確認してから続行してください。Qtは互換版に差し替えられます。\n\n" +
                "はい　　ダウンロードとセットアップを開始\n" +
                "いいえ　利用条件・ソースの案内を開く\n" +
                "キャンセル　終了", Title, MessageBoxButtons.YesNoCancel, MessageBoxIcon.Information,
                MessageBoxDefaultButton.Button2);
            if (choice == DialogResult.Cancel) return false;
            if (choice == DialogResult.Yes) return true;
            Process.Start(Path.Combine(Environment.SystemDirectory, "notepad.exe"), "RUNTIME.md");
        }
    }

    [STAThread]
    static int Main(string[] args)
    {
        Directory.SetCurrentDirectory(AppDomain.CurrentDomain.BaseDirectory);
        bool test = args.Length == 1 && args[0] == "--self-test";
        try
        {
            string pythonw = Path.Combine(Runtime, "python", "pythonw.exe");
            if (File.Exists(Python) && File.Exists(pythonw) && File.Exists(@"runtime\ready")
                && File.Exists(Path.Combine(Runtime, "python", "python312._pth"))
                && HasVisualCpp(Environment.SystemDirectory))
            {
                int code = Run(test ? Python : pythonw,
                    "packaging/setup_runtime.py " + (test ? "--self-test" : "--launch"), false);
                if (code != 2) return code;
            }
            if (test) return 2;
            if (!Confirm()) return 0;
            using (BeginSetup())
            {
                if (!PrepareVisualCpp())
                    throw new IOException("Visual C++ の準備を完了するため、Windows を再起動してからもう一度開いてください。");
                PreparePython();
                if (Run(Python, "-u packaging/setup_runtime.py", true) != 0)
                    throw new IOException("セットアップが完了しませんでした。runtime\\setup.log を確認し、再度起動してください。");
            }
            return Run(pythonw, "packaging/setup_runtime.py --launch", false);
        }
        catch (Exception e)
        {
            if (!test) MessageBox.Show(e.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
