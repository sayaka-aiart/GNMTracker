// SPDX-License-Identifier: Apache-2.0
// Compiled together with Launcher.cs. Only the installer uses this console entry point.
using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

internal static class SetupBridge
{
    [DllImport("nvcuda.dll"), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    static extern int cuInit(uint flags);
    [DllImport("nvcuda.dll"), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    static extern int cuDeviceGet(out int device, int ordinal);
    [DllImport("nvcuda.dll"), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    static extern int cuDriverGetVersion(out int version);
    [DllImport("nvcuda.dll"), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    static extern int cuDeviceGetName(StringBuilder name, int length, int device);
    [DllImport("nvcuda.dll"), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    static extern int cuDeviceGetAttribute(out int value, int attribute, int device);

    static int Probe()
    {
        int device, major, minor, version;
        var name = new StringBuilder(256);
        // CUDA device 0 is the device used by the tracker and the engine builder.
        if (cuInit(0) != 0 || cuDeviceGet(out device, 0) != 0 ||
            cuDriverGetVersion(out version) != 0 || cuDeviceGetName(name, name.Capacity, device) != 0 ||
            cuDeviceGetAttribute(out major, 75, device) != 0 ||
            cuDeviceGetAttribute(out minor, 76, device) != 0) return 2;
        Console.WriteLine("{0}  /  SM {1}.{2}  /  CUDA {3}.{4}", name, major, minor,
                          version / 1000, version % 1000 / 10);
        if (major * 10 + minor < 75) return 3;
        return version < 13000 ? 4 : 0;
    }

    static void Forward(string line)
    {
        if (line == null) return;
        if (line.StartsWith("MODEL ") || line.StartsWith("CONVERTER ") || line.StartsWith("REUSE "))
            Console.WriteLine(line);
        else if (line.StartsWith("[") && line.Contains("] ") && line.Contains("/"))
            Console.WriteLine("PKG " + line);
        else if (line.StartsWith("Building TensorRT engines")) Console.WriteLine("GPU 1");
        else if (line.StartsWith("edge ready") || (line.StartsWith("Existing ") && line.Contains(@"\edge\")))
            Console.WriteLine("GPU 2");
        else if (line.StartsWith("Building GMR with weight streaming")) Console.WriteLine("GPU 3");
        else if (line.StartsWith("Built ") && line.Contains(@"\gmr_stream\") ||
                 line.StartsWith("Existing ") && line.Contains(@"\gmr_stream\"))
            Console.WriteLine("GPU 4");
        else if (line.StartsWith("Testing all five")) Console.WriteLine("TEST");
    }

    static int Install()
    {
        Directory.CreateDirectory("runtime");
        using (Launcher.BeginSetup())
        {
            Console.WriteLine("VCRUNTIME");
            try
            {
                if (!Launcher.PrepareVisualCpp()) return 8;
            }
            catch (IOException error)
            {
                Console.Error.WriteLine(error.Message);
                return 7;
            }
            Console.WriteLine("PYTHON");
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
                    if (e.Data != null) { log.WriteLine(e.Data); Forward(e.Data); }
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
                        Console.WriteLine("TRANSFER " + percent);
                    }
                };
                process.Start();
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();
                while (!process.WaitForExit(4000)) Console.WriteLine("TICK");
                process.WaitForExit();
                if (process.ExitCode != 0 || !File.Exists(@"runtime\ready")) return 6;
            }
        }
        Console.WriteLine("DONE");
        return 0;
    }

    static int Main(string[] args)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        try
        {
            if (args.Length == 1 && args[0] == "--probe") return Probe();
            if (args.Length == 1 && args[0] == "--setup" && File.Exists(@"packaging\windows.lock"))
                return Install();
            return 1;
        }
        catch (Exception e)
        {
            if (args.Length == 1 && args[0] == "--setup" && Directory.Exists("runtime"))
                File.AppendAllText(@"runtime\installer.log", e + Environment.NewLine);
            Console.Error.WriteLine(e.Message);
            return 5;
        }
    }
}
