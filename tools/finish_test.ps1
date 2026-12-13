param([int]$GameId)
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$g=(Resolve-Path '../HoneySelect 2').Path
$p=Get-Process -Id $GameId
if($p.Path -ne "$g\HoneySelect2.exe"){throw 'wrong game instance'}
python -c "from tools.cards import *;from engine.maker import *;assert np.array_equal(parse(request('read')),np.array(face(read(WORK/'v03orig.png')[1])['shapeValueFace'],dtype='float32'));assert np.allclose(extras()[5:],1)"
if($LASTEXITCODE){throw 'unexpected character'}
$p.CloseMainWindow()
if(!$p.WaitForExit(4000)){Stop-Process -InputObject $p; if(!$p.WaitForExit(3000)){throw 'still running'}}
Copy-Item "$g\output_log.txt" "workspace/game-$GameId.log"
foreach($name in 'com.bepis.bepinex.screenshotmanager.cfg','dhhai4mod.cfg'){
    $dest="$g\BepInEx\config\$name"
    $src="backup/config/$name"
    $diff=Compare-Object (Get-Content $src) (Get-Content $dest)
    if($diff | Where-Object {$_.InputObject -notmatch '^# Default value: (1920|1080|1280|720)$|^Enable SSS = (false|true)$'}){throw 'other changes'}
    if((Get-FileHash $dest).Hash -ne (Get-FileHash $src).Hash){
        Copy-Item $dest "backup/$GameId-$name"
        Copy-Item $src $dest
    }
}
