# finalize_word.ps1 - post-process the pandoc DOCX files with Microsoft Word (tables, fonts, TOC) and export PDF.
# Usage (from the project root):  powershell -ExecutionPolicy Bypass -File reports\finalize_word.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$files = Get-ChildItem -Path (Join-Path $root "reports") -Recurse -Filter *.docx | Where-Object { $_.Name -notlike "~*" -and $_.Directory.Name -ne "livrable_1" }
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
  foreach ($f in $files) {
    Write-Host "Processing $($f.Name)"
    $doc = $word.Documents.Open($f.FullName)
    # page layout: A4, 2 cm margins
    $ps = $doc.PageSetup
    $ps.PaperSize = 7                    # wdPaperA4
    $ps.LeftMargin = 56; $ps.RightMargin = 56; $ps.TopMargin = 62; $ps.BottomMargin = 62
    # base fonts
    $doc.Styles.Item(-1).Font.Name = "Calibri"; $doc.Styles.Item(-1).Font.Size = 10.5      # Normal
    foreach ($i in 1, 2, 3) { $doc.Styles.Item(-1 - $i).Font.Name = "Calibri" }              # Heading 1-3
    # tables: borders, small font, header row, autofit to window
    foreach ($t in $doc.Tables) {
      $t.Borders.Enable = $true
      $t.Range.Font.Size = 8
      $t.Range.ParagraphFormat.SpaceAfter = 0
      $t.AutoFitBehavior(2)              # wdAutoFitWindow
      $t.Rows.Item(1).HeadingFormat = $true
      $t.Rows.Item(1).Range.Font.Bold = $true
      $t.Rows.Item(1).Shading.BackgroundPatternColor = 14277081
      $t.TopPadding = 1; $t.BottomPadding = 1
    }
    # code blocks keep their (monospace) style; refresh fields and table of contents
    if ($doc.TablesOfContents.Count -gt 0) {
      $toc = $doc.TablesOfContents.Item(1)
      $toc.Update()
      # cover page | table of contents | body  (page breaks before and after the TOC)
      $body = $doc.Range($toc.Range.End, $doc.Content.End)
      $heading = $doc.Styles.Item(-2).NameLocal
      foreach ($para in $body.Paragraphs) {
        if ($para.Style.NameLocal -eq $heading) {
          $para.Format.PageBreakBefore = -1
          break
        }
      }
      $h = $doc.Content
      $ok = $h.Find.Execute("Table des matières")                              # heading of the TOC: the page break goes before it
      if ($ok) { $h.Collapse(1); $h.InsertBreak(7) } else { $before = $doc.Range($toc.Range.Start, $toc.Range.Start); $before.InsertBreak(7) }
    }
    $doc.Fields.Update() | Out-Null
    $doc.Save()
    $pdf = [System.IO.Path]::ChangeExtension($f.FullName, ".pdf")
    $doc.ExportAsFixedFormat($pdf, 17)   # wdExportFormatPDF
    Write-Host ("  -> {0} pages, PDF {1:N0} KB" -f $doc.ComputeStatistics(2), ((Get-Item $pdf).Length / 1KB))
    $doc.Close(0)
  }
} finally {
  $word.Quit()
}
