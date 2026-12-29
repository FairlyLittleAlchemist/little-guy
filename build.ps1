# Builds out\LittleGuy.exe and runs the chord test. Needs Visual Studio 2022 or newer with C++.
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot; $out = Join-Path $here 'out'; New-Item -ItemType Directory -Force $out | Out-Null
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
function Invoke-Vc([string]$command) { # one command line in a 64-bit compiler shell
    $bat = Join-Path $out 'step.bat'; Set-Content $bat "@echo off`r`ncall `"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 >nul 2>&1`r`ncd /d `"$here`"`r`n$command" -Encoding ascii
    cmd /c "`"$bat`""; if ($LASTEXITCODE) { throw "failed: $command" }
}
$cl = 'cl /nologo /EHsc /O2 /fp:fast /MT /std:c++17 /utf-8 /DUNICODE /D_UNICODE /DNOMINMAX /D_USE_MATH_DEFINES /D_CRT_SECURE_NO_WARNINGS /Foout\'
Invoke-Vc 'rc /nologo /fo out\app.res app\app.rc'
Invoke-Vc "$cl app\main.cpp engine\Resampler.cpp out\app.res /Feout\LittleGuy.exe /link /SUBSYSTEM:WINDOWS"
Invoke-Vc "$cl tools\chords_test.cpp /Feout\chords_test.exe && out\chords_test.exe"
Invoke-Vc "$cl tools\inputs_test.cpp out\app.res /Feout\inputs_test.exe" # run it by hand: it needs a recording device
Get-Item (Join-Path $out 'LittleGuy.exe') | Select-Object Name, Length
