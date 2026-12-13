$ErrorActionPreference='Stop'
$g=(Resolve-Path "$PSScriptRoot\..\HoneySelect 2").Path
$m="$g\HoneySelect2_Data\Managed"
$b="$g\BepInEx"
$refs=@("$b\core\BepInEx.dll","$b\core\0Harmony.dll","$b\Plugins\HS2API.dll","$b\Plugins\HS2ABMX.dll","$b\Plugins\HS2_OverlayMods.dll")
$refs+= 'IL','Assembly-CSharp','UnityEngine','UnityEngine.CoreModule','UnityEngine.ImageConversionModule','UnityEngine.ScreenCaptureModule','UnityEngine.UI','UnityEngine.AnimationModule','UnityEngine.PhysicsModule' | ForEach-Object {"$m\$_.dll"}
$flags=$refs | ForEach-Object {"/reference:$_"}
& "$env:windir\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:library /optimize+ "/out:$PSScriptRoot\build\HS2.FaceLab.dll" @flags "$PSScriptRoot\plugin\*.cs"
if($LASTEXITCODE){throw 'Compilation failed'}



