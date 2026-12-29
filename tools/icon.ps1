# Draws the icon: app\little-guy.ico and app\little-guy.png
Add-Type -AssemblyName System.Drawing
$home2 = Join-Path $PSScriptRoot '..\app'
function New-Guy([int]$n) {
    $b = New-Object Drawing.Bitmap $n, $n; $g = [Drawing.Graphics]::FromImage($b); $g.SmoothingMode = 'AntiAlias'; $g.ScaleTransform($n / 1024, $n / 1024)
    $p = New-Object Drawing.Drawing2D.GraphicsPath; foreach ($q in @(0, 0, 180), @(784, 0, 270), @(784, 784, 0), @(0, 784, 90)) { $p.AddArc($q[0], $q[1], 240, 240, $q[2], 90) }; $p.CloseFigure()
    $g.FillPath((New-Object Drawing.SolidBrush ([Drawing.Color]::FromArgb(17, 17, 17))), $p); $grey = New-Object Drawing.Pen ([Drawing.Color]::FromArgb(130, 130, 130)), 36; $green = New-Object Drawing.SolidBrush ([Drawing.Color]::FromArgb(52, 217, 105))
    foreach ($i in 0..3) { $g.DrawLine($grey, 212 + $i * 200, 230, 212 + $i * 200, 830) }; foreach ($i in 1..3) { $g.DrawLine($grey, 194, 230 + $i * 200, 830, 230 + $i * 200) } # a small chord box
    $g.FillRectangle([Drawing.Brushes]::White, 184, 190, 656, 76); foreach ($d in @(412, 530), @(612, 330), @(212, 730)) { $g.FillEllipse($green, $d[0] - 92, $d[1] - 92, 184, 184) }
    $g.Dispose(); $b
}
$sizes = 16, 24, 32, 48, 64, 128, 256
$png = foreach ($n in $sizes) { $b = New-Guy $n; $m = New-Object IO.MemoryStream; $b.Save($m, [Drawing.Imaging.ImageFormat]::Png); if ($n -eq 256) { $b.Save((Join-Path $home2 'little-guy.png')) }; $b.Dispose(); , $m.ToArray() }
$o = New-Object IO.MemoryStream; $w = New-Object IO.BinaryWriter $o; $w.Write([uint16]0); $w.Write([uint16]1); $w.Write([uint16]$sizes.Count); $at = 6 + 16 * $sizes.Count
for ($i = 0; $i -lt $sizes.Count; $i++) { $s = $sizes[$i] % 256; $w.Write([byte]$s); $w.Write([byte]$s); $w.Write([uint16]0); $w.Write([uint16]1); $w.Write([uint16]32); $w.Write([uint32]$png[$i].Length); $w.Write([uint32]$at); $at += $png[$i].Length }
foreach ($d in $png) { $w.Write([byte[]]$d) }
[IO.File]::WriteAllBytes((Join-Path $home2 'little-guy.ico'), $o.ToArray())
