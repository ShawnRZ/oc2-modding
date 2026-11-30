param([Parameter(Mandatory=$true)][string]$GameDir,[Parameter(Mandatory=$true)][string]$NewtonsoftDll,[string]$OutputDll="EntityV2.dll")
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$g=$GameDir
$m="$g/Overcooked2_Data/Managed"
$dot=(Get-Command dotnet -ErrorAction Stop).Source
$sdk=(& $dot --list-sdks | Select-Object -Last 1)
if ($sdk -notmatch '^([^ ]+) \[(.+)\]$') { throw "Missing .NET SDK" }
$csc=Join-Path $Matches[2] "$($Matches[1])/Roslyn/bincore/csc.dll"
$refs=@('mscorlib','System','System.Core','Assembly-CSharp','Assembly-CSharp-firstpass','UnityEngine','UnityEngine.CoreModule','UnityEngine.PhysicsModule','UnityEngine.ImageConversionModule')|ForEach-Object {"$m/$_.dll"}
$refs+=@("$g/BepInEx/core/BepInEx.dll","$g/BepInEx/core/0Harmony.dll",$NewtonsoftDll)
$argsRef=$refs|ForEach-Object {"/reference:$_"}
& $dot $csc /noconfig /nostdlib+ /langversion:latest /optimize+ /target:library "/out:$OutputDll" @argsRef RLStateMod.shadow.cs RewardEventCollector.cs StateCollector.cs NativeAction.cs TimeController.cs PythonBridge.cs SettlementRestart.cs KitchenSnapshot.cs
exit $LASTEXITCODE
