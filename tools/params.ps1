param($type,$method='.', $assembly='HoneySelect2_Data\Managed\Assembly-CSharp.dll')
$game=Join-Path $PSScriptRoot '..\..\HoneySelect 2'
Add-Type -Path (Resolve-Path "$game\BepInEx\core\Mono.Cecil.dll")
$a=[Mono.Cecil.AssemblyDefinition]::ReadAssembly((Resolve-Path "$game\$assembly").Path)
try {
$a.MainModule.Types | Where-Object FullName -Match $type | ForEach-Object {
 $_.FullName
 $_.Methods | Where-Object Name -Match $method | ForEach-Object {$_.FullName; foreach($p in $_.Parameters){"  $($p.Name)=$($p.Constant)"}}
 $_.Fields | Where-Object Name -Match $method | ForEach-Object {$_.FullName; foreach($p in $_.Parameters){"  $($p.Name)=$($p.Constant)"}}
}
} finally {$a.Dispose()}

