// SPDX-License-Identifier: Apache-2.0
// Share the setup process and progress events between the installer and ZIP launcher.
using System;
using System.Diagnostics;
using System.IO;
using System.Text;

internal static class SetupBridge
{
    internal static int Probe()
    {
        // Do not probe the primary adapter here. ORT selects a high-performance
        // GPU and runs actual inference during the mandatory Hybrid self-test.
        foreach (var dll in new [] { "dxcore.dll", "d3d12.dll" })
            if (!File.Exists(Path.Combine(Environment.SystemDirectory, dll))) return 2;
        Console.WriteLine("DirectX 12 / DXCore / DirectML");
        return 0;
    }

    static void Forward(string line, Action<string> report)
    {
        if (line == null) return;
        if (line.StartsWith("MODEL ") || line.StartsWith("REUSE "))
            report(line);
        else if (line.StartsWith("[") && line.Contains("] ") && line.Contains("/"))
            report("PKG " + line);
        else if (line.StartsWith("Testing Hybrid")) report("TEST");
    }

    internal static int Install(Action<string> report)
    {
        Directory.CreateDirectory("runtime");
        using (Launcher.BeginSetup())
        {
            Launcher.SaveLanguage();
            report("VCRUNTIME");
            try
            {
                if (!Launcher.PrepareVisualCpp()) return 8;
            }
            catch (IOException)
            {
                return 7;
            }
            report("PYTHON");
            Launcher.PreparePython(false);
            var info = new ProcessStartInfo(Launcher.Python,
                                            "-u packaging/setup_runtime.py");
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.RedirectStandardOutput = true;
            info.RedirectStandardError = true;
            info.StandardOutputEncoding = Encoding.UTF8;
            info.StandardErrorEncoding = Encoding.UTF8;
            info.EnvironmentVariables["PYTHONUTF8"] = "1";
            using (var process = new Process { StartInfo = info })
            using (var file = new StreamWriter(@"runtime\installer.log", true, Encoding.UTF8))
            {
                file.AutoFlush = true;
                var log = TextWriter.Synchronized(file);
                process.OutputDataReceived += (sender, e) => {
                    if (e.Data != null) { log.WriteLine(e.Data); Forward(e.Data, report); }
                };
                int last = -1;
                process.ErrorDataReceived += (sender, e) => {
                    string line = e.Data;
                    if (String.IsNullOrWhiteSpace(line)) return;
                    if (!line.EndsWith("%")) { log.WriteLine(line); return; }
                    int dot = line.LastIndexOf('.');
                    int space = line.LastIndexOf(' ');
                    int percent;
                    if (dot > space && Int32.TryParse(line.Substring(space + 1, dot - space - 1), out percent)
                        && percent != last)
                    {
                        last = percent;
                        report("TRANSFER " + percent);
                    }
                };
                process.Start();
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();
                while (!process.WaitForExit(4000)) report("TICK");
                process.WaitForExit();
                if (process.ExitCode != 0 || !File.Exists(@"runtime\ready")) return 6;
            }
        }
        report("DONE");
        return 0;
    }

    static int Main(string[] args)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        try
        {
            if (args.Length == 1 && args[0] == "--probe") return Probe();
            if (args.Length == 2 && args[0] == "--setup" && (args[1] == "en" || args[1] == "ja")
                && File.Exists(@"packaging\windows.lock"))
            {
                Launcher.English = args[1] == "en";
                return Install(Console.WriteLine);
            }
            return 1;
        }
        catch (Exception e)
        {
            if (args.Length == 2 && args[0] == "--setup" && Directory.Exists("runtime"))
                File.AppendAllText(@"runtime\installer.log", e + Environment.NewLine);
            Console.Error.WriteLine(e.Message);
            return 5;
        }
    }
}
