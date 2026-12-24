# Open private workbooks in a fresh hidden Excel instance without saving edits.
$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject Excel.Application
$app.Visible = $false
$app.DisplayAlerts = $false
$app.AutomationSecurity = 3
try {
    $books = Get-ChildItem -LiteralPath 'private/human_annotation/sentiment' -Filter '*.xlsx'
    if ($books.Count -ne 8) {throw 'Missing study workbooks'}
    foreach ($item in $books) {
        $book = $app.Workbooks.Open($item.FullName,0,$true)
        try {
            $sheet = $book.Worksheets.Item(1)
            foreach ($col in 'C','D','E') {
                $cell = $sheet.Range($col+'2')
                if ($cell.Validation.Type -ne 3 -or !$cell.Validation.InCellDropdown) {throw 'Missing dropdown'}
                $cell.Value2 = 'invalid'
                if ($cell.Validation.Value) {throw 'Invalid choice accepted'}
                $cell.Value2 = $cell.Validation.Formula1.Split(',')[0]
                if (!$cell.Validation.Value) {throw 'Valid choice rejected'}
            }
            $app.Calculate()
            if ($sheet.Range('J2').Value2 -ne 1 -or $sheet.Range('J3').Value2 -ne ($sheet.Range('J4').Value2 - 1)) {throw 'Counter error'}
            Write-Output "PASS $($item.Name)"
        } finally { $book.Close($false) }
    }
} finally {
    $app.Quit()
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($app)
}
