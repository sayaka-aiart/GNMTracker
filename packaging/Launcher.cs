// SPDX-License-Identifier: Apache-2.0
using System;
using System.Diagnostics;
using System.IO;
using System.Globalization;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("GNM Tracker")]
[assembly: AssemblyProduct("GNM Tracker")]
[assembly: AssemblyVersion("0.54.3.0")]

internal static class Launcher
{
    internal const string Title = "GNM Tracker 0.54.3";
    const string PythonHash = "7D0BD6A6A2D839FF3413225D7E0408F256B1238929D063C25B55727812F2C1FD";

    const string LanguageFile = @"runtime\setup-language";
    internal static bool English = CultureInfo.CurrentUICulture.TwoLetterISOLanguageName != "ja";

    internal static string Local(string ja, string en)
    {
        return English ? en : ja;
    }

    static void LoadLanguage()
    {
        if (!File.Exists(LanguageFile)) return;
        string code = File.ReadAllText(LanguageFile, Encoding.ASCII).Trim();
        if (code == "ja" || code == "en") English = code == "en";
    }

    // Keep this installation's default separate from the shared user profile.
    // A cancelled prompt or a second, locked-out setup must not change it.
    internal static void SaveLanguage()
    {
        File.WriteAllText(LanguageFile, Local("ja", "en"), Encoding.ASCII);
    }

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
            throw new IOException(Local("別のセットアップが実行中です。完了後にもう一度起動してください。",
                    "Another setup is running. Wait for it to finish, then open GNM Tracker again."));
        }
    }

    static int Run(string program, string arguments, bool visible)
    {
        var start = new ProcessStartInfo(Path.GetFullPath(program), arguments);
        start.UseShellExecute = false;
        start.CreateNoWindow = !visible;
        start.EnvironmentVariables["PYTHONUTF8"] = "1";
        if (arguments == "packaging/setup_runtime.py --launch")
            start.EnvironmentVariables["GNM_SETUP_LANGUAGE"] = Local("ja", "en");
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

    // Minimum runtime matching the MSVC toolset used for FFmpeg and PyAV.
    static readonly Version MinimumVc = new Version(14, 52, 37025, 0);
    internal static bool HasVisualCpp(string system)
    {
        foreach (var file in new[] { "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
                                     "vcruntime140.dll", "vcruntime140_1.dll", "vcruntime140_threads.dll" })
        {
            string full = Path.Combine(system, file);
            if (!File.Exists(full)) return false;
            var version = FileVersionInfo.GetVersionInfo(full);
            if (new Version(version.FileMajorPart, version.FileMinorPart,
                            version.FileBuildPart, version.FilePrivatePart) < MinimumVc) return false;
        }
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
    // the user accepts setup, before starting the bundled Python runtime.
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
                    "-q --proto =https --proto-redir =https --retry 2 --connect-timeout 15 --max-time 120 -fsS " +
                    VcUrl + " -o \"" + exe + "\"", false) != 0)
                throw new IOException(Local("Microsoft からのダウンロードに失敗しました。",
                    "Could not download Visual C++ from Microsoft."));
            using (var sha = SHA256.Create())
            using (var stream = File.OpenRead(exe))
            {
                if (BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "") != VcHash)
                    throw new InvalidDataException(Local("Visual C++ の SHA-256 が一致しません。",
                    "The Visual C++ download failed its SHA-256 check."));
                if (HasVisualCpp(system)) return true;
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
                        throw new IOException(Local("必要な DLL を確認できません。終了コード ",
                    "Required Visual C++ libraries are missing. Exit code ") + code);
                }
            }
            LogVc("Visual C++ x64 ready.");
            return true;
        }
        catch (Exception error)
        {
            LogVc(error.ToString());
            throw new IOException(Local("Microsoft Visual C++ x64 を準備できませんでした。",
                "Could not set up Microsoft Visual C++ x64.") + "\n" + error.Message +
                Local("\n管理者の承認と通信環境を確認し、再度起動してください。\nログ  ",
                    "\nCheck your internet connection and approve the administrator prompt when you try again.\nLog  ") +
                VcLog, error);
        }
        finally
        {
            try { File.Delete(exe); Directory.Delete(temp); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }

    internal static void PreparePython()
    {
        string target = Path.GetDirectoryName(Python);
        if (File.Exists(Python) && File.Exists(Path.Combine(target, "python312._pth"))
            && File.Exists(Path.Combine(target, "pythonw.exe"))) return;
        string zip = @"payload\python.zip";
        using (var sha = SHA256.Create())
        using (var stream = File.OpenRead(zip))
        {
            if (BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "") != PythonHash)
                throw new InvalidDataException(Local("PythonのSHA-256が一致しません。",
                    "The bundled Python archive failed its SHA-256 check."));
        }
        string temp = Path.Combine(Runtime, "python-" + Guid.NewGuid().ToString("N"));
        try
        {
            ZipFile.ExtractToDirectory(zip, temp);
            File.WriteAllText(Path.Combine(temp, "python312._pth"),
                "python312.zip\r\n.\r\n..\\packages\r\nimport site\r\n", Encoding.ASCII);
        }
        catch
        {
            if (Directory.Exists(temp)) Directory.Delete(temp, true);
            throw;
        }
        if (Directory.Exists(target)) Directory.Move(target, temp + "-old");
        Directory.Move(temp, target);
    }

    [STAThread]
    static int Main(string[] args)
    {
        Directory.SetCurrentDirectory(AppDomain.CurrentDomain.BaseDirectory);
        bool test = args.Length == 1 && args[0] == "--self-test";
        try
        {
            LoadLanguage();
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
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            using (var setup = new FirstRun(Title))
            {
                if (setup.ShowDialog() != DialogResult.OK) return setup.Failed ? 1 : 0;
            }
            return Run(pythonw, "packaging/setup_runtime.py --launch", false);
        }
        catch (Exception e)
        {
            if (!test) MessageBox.Show(Local(
                "GNM Tracker を開けませんでした。すべてのファイルを、書き込み可能なフォルダーに展開してください。",
                "Could not open GNM Tracker. Extract all files to a folder you can write to.") +
                "\n\n" + e.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
