using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;
class FaceLabLauncher {
    [STAThread] static void Main(){
        string root=AppDomain.CurrentDomain.BaseDirectory;
        if(!File.Exists(Path.Combine(root,"facelab.py")))root=@"Z:\01-illustarotor\HS2-FaceLab";
        try{
            if(!File.Exists(Path.Combine(root,"facelab.py")))throw new IOException("请确认 Z 盘已连接，且 FaceLab 项目仍在原目录。");
            var p=new ProcessStartInfo(@"A:\Anaconda\pythonw.exe","-X utf8 facelab.py workspace/projects/20261214-001250-a3cbc");
            p.WorkingDirectory=root;
            p.UseShellExecute=false;
            p.CreateNoWindow=true;
            using(var proc=Process.Start(p)){
                if(proc.WaitForExit(5000) && proc.ExitCode!=0)
                    MessageBox.Show("请检查是否已打开 FaceLab，或查看 workspace 下的启动日志。","HS2 FaceLab");
            }
        }catch(Exception e){MessageBox.Show(e.Message,"HS2 FaceLab");}
    }
}

