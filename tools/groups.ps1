$g=(Resolve-Path "$PSScriptRoot\..\..\HoneySelect 2").Path
Add-Type -Path "$g\BepInEx\core\Mono.Cecil.dll"
$a=[Mono.Cecil.AssemblyDefinition]::ReadAssembly("$g\HoneySelect2_Data\Managed\Assembly-CSharp.dll")
foreach($t in $a.MainModule.Types | Where-Object Name -match '^CvsF_Shape'){
 $ins=($t.Methods | Where-Object Name -eq Awake).Body.Instructions
 $arr=($ins | Where-Object {$_.OpCode.Name -eq 'ldtoken'} | Select-Object -First 1).Operand.InitialValue
 $names=($ins | Where-Object {$_.OpCode.Name -eq 'ldfld'}).Operand.Name
 $t.Name
 if($arr){$(for($i=0;$i -lt $arr.Length;$i+=4){"$([BitConverter]::ToInt32($arr,$i))=$($names[$i/4])"}) -join ' '}
 else{$ins | ForEach-Object ToString | Select-Object -First 15}
}
$a.Dispose()
