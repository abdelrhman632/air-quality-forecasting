param(
    [string]$Pptx = "C:\Users\Abdelrhman Yasser\air-quality-forecasting\reports\Air_Quality_Forecasting_Presentation.pptx",
    [string]$ManifestPath = "C:\Users\Abdelrhman Yasser\air-quality-forecasting\reports\ppt_anim_manifest.json",
    [string]$PdfOut = "C:\Users\Abdelrhman Yasser\air-quality-forecasting\reports\Air_Quality_Forecasting_Presentation.pdf"
)

$ErrorActionPreference = "Stop"
$data = Get-Content -Raw -Encoding UTF8 $ManifestPath | ConvertFrom-Json

$effectIds = @{ fade = 10; zoom = 23; wipe = 22 }
$msoAnimTriggerAfterPrevious = 3
$msoAnimTriggerWithPrevious = 2
$ppSaveAsPDF = 32

$ppt = New-Object -ComObject PowerPoint.Application
try { $ppt.DisplayAlerts = 1 } catch {}
$pres = $ppt.Presentations.Open($Pptx, $false, $false, $false)

$totalEffects = 0
try {
    $slideCount = $pres.Slides.Count
    Write-Output "slides: $slideCount  manifest slides: $($data.slides.Count)"
    for ($i = 1; $i -le $slideCount; $i++) {
        $slide = $pres.Slides.Item($i)
        $steps = $data.slides[$i - 1].steps

        # Slide entry transition (fade)
        try {
            $slide.SlideShowTransition.EntryEffect = 3849
            $slide.SlideShowTransition.Duration = 450
        } catch {
            Write-Output "transition warning slide ${i}: $($_.Exception.Message)"
        }

        # Clear any existing main-sequence animations
        try {
            $seq = $slide.TimeLine.MainSequence
            while ($seq.Count -gt 0) { $seq.Item(1).Delete() }
        } catch {}

        $shapeMap = @{}
        foreach ($sh in $slide.Shapes) { $shapeMap[$sh.Name] = $sh }

        $seq = $slide.TimeLine.MainSequence
        foreach ($st in $steps) {
            $effId = $effectIds[$st.effect]
            if (-not $effId) { $effId = 10 }
            $first = $true
            foreach ($nm in $st.names) {
                $shape = $shapeMap[$nm]
                if ($null -eq $shape) {
                    Write-Output "WARN slide $i missing shape $nm"
                    continue
                }
                $trigger = if ($first) { $msoAnimTriggerAfterPrevious } else { $msoAnimTriggerWithPrevious }
                $effect = $seq.AddEffect($shape, $effId, 0, $trigger)
                try { $effect.Timing.Duration = [single]$st.dur } catch {}
                try { $effect.Timing.TriggerDelayTime = [single]0.04 } catch {}
                $first = $false
                $totalEffects++
            }
        }
        Write-Output ("slide {0,2}: {1} steps, {2} effects" -f $i, $steps.Count, $seq.Count)
    }

    $pres.Save()
    try {
        $pres.ExportAsFixedFormat($PdfOut, $ppSaveAsPDF)
    } catch {
        $pres.SaveCopyAs($PdfOut, $ppSaveAsPDF)
    }
    Write-Output "TOTAL animation effects: $totalEffects ; saved pptx + exported pdf"
} finally {
    try { $pres.Close() } catch {}
    try { $ppt.Quit() } catch {}
}

