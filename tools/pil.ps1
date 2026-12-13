param($dll,$type,$method,$filter='.')
$game=Join-Path $PSScriptRoot '..\..\HoneySelect 2'
Add-Type -Path (Resolve-Path "$game\BepInEx\core\Mono.Cecil.dll")
$a=[Mono.Cecil.AssemblyDefinition]::ReadAssembly((Resolve-Path "$game\BepInEx\Plugins\$dll.dll").Path)
try {
$a.MainModule.Types | Where-Object FullName -Match $type | ForEach-Object {
 $_.Methods | Where-Object Name -Match $method | ForEach-Object {
 $_.FullName; $_.Body.Instructions | ForEach-Object ToString | Where-Object {$_ -match $filter}
 }
}
} finally {$a.Dispose()}

