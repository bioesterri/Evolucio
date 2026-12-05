# Windows PowerShell 5.1 reads this file as UTF-8 with BOM.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$env:WSL_UTF8 = '1'
$wsl = Join-Path $env:SystemRoot 'System32\wsl.exe'
$lastRun = $null

function Find-Ubuntu {
    if (Test-Path -LiteralPath $wsl) {
        # Older WSL versions return UTF-16LE even when WSL_UTF8 is set.
        $names = @(& $wsl --list --quiet | ForEach-Object { ($_ -replace "`0", '').Trim() })
        if ($LASTEXITCODE -eq 0) {
            if ($names -contains 'Ubuntu') { return 'Ubuntu' }
            return $names | Where-Object { $_ -match '^Ubuntu-[0-9]+\.[0-9]+$' } |
                Sort-Object -Descending | Select-Object -First 1
        }
    }
}

function Install-Ubuntu {
    if (!(Test-Path -LiteralPath $wsl)) {
        Write-Host 'Al menú Inici, obre «Activa o desactiva les característiques del Windows».'
        Write-Host 'Activa «Subsistema del Windows per al Linux» i «Plataforma de màquina virtual».'
        Write-Host 'Reinicia Windows, instal·la «Ubuntu» des de Microsoft Store i obre Ubuntu una vegada.'
        return
    }
    Write-Host "Cal instal·lar Ubuntu amb WSL. Windows et demanarà permís d’administrador."
    if ((Read-Host 'Vols iniciar la instal·lació ara? [S/N]') -eq 'S') {
        $p = Start-Process -FilePath $wsl -ArgumentList '--install','-d','Ubuntu' -Verb RunAs -Wait -PassThru
        if ($p.ExitCode -ne 0) {
            Write-Host 'Si Ubuntu encara no apareix, comprova Windows Update i la virtualització del PC.'
        }
        Write-Host "Reinicia Windows si t’ho demana. Obre Ubuntu des d’Inici i crea el teu usuari i contrasenya."
        Write-Host 'Després torna a obrir Evolucio.cmd i tria «Preparar».'
    }
}

function Get-ResultsPath([string]$distribution) {
    $path = & $wsl -d $distribution --cd $PSScriptRoot --exec bash ./launcher.sh results-path
    if ($LASTEXITCODE -ne 0 -or !$path) { throw "No s’ha pogut localitzar la carpeta de resultats a Ubuntu." }
    return $path.Trim()
}

Write-Host 'Evolució · motor v0.1.0 · model 1.0.0'
while ($true) {
    Write-Host ''
    Write-Host 'P  Preparar el primer ús o revisar les dependències'
    Write-Host 'I  Iniciar la simulació de referència (48 passos)'
    if ($lastRun) {
        Write-Host "A  Obrir l’animació"
        Write-Host "C  Obrir la carpeta d’aquesta execució"
    }
    Write-Host 'R  Obrir totes les execucions'
    Write-Host 'S  Sortir'
    $action = (Read-Host 'Tria una lletra i prem Retorn').Trim().ToUpperInvariant()
    if ($action -eq 'S') { break }

    try {
        if ($action -in 'A','C') {
            if (!$lastRun) { Write-Host 'Inicia una simulació o tria R per consultar les anteriors.'; continue }
            $target = $lastRun
            if ($action -eq 'A') { $target = Join-Path $lastRun 'baseline.gif' }
            Invoke-Item -LiteralPath $target
            continue
        }
        if ($action -notin 'P','I','R') { Write-Host 'Tria una de les lletres del menú.'; continue }
        $distribution = Find-Ubuntu
        if (!$distribution) {
            Write-Host "No s’ha trobat cap distribució Ubuntu disponible."
            if ($action -eq 'P') { Install-Ubuntu } else { Write-Host 'Tria P per preparar Ubuntu.' }
            continue
        }
        Write-Host "Ubuntu seleccionat: $distribution"
        if ($action -eq 'R') {
            $folder = Get-ResultsPath $distribution
            if (Test-Path -LiteralPath $folder) { Invoke-Item -LiteralPath $folder }
            else { Write-Host 'Encara no hi ha cap carpeta de resultats. Tria P per preparar-la.' }
            continue
        }
        if ($action -eq 'P') {
            Write-Host "Es prepararan el motor publicat i les dependències dins d’Ubuntu. Cal Internet."
            & $wsl -d $distribution --cd $PSScriptRoot --exec bash ./launcher.sh prepare
            if ($LASTEXITCODE -ne 0) { Write-Host 'Preparació incompleta. Revisa el missatge anterior i torna a triar P.' }
            continue
        }

        $lastRun = $null
        $id = (Get-Date -Format 'yyyy-MM-dd_HH-mm-ss') + '_' + [guid]::NewGuid().ToString('N')
        & $wsl -d $distribution --cd $PSScriptRoot --exec bash ./launcher.sh run $id
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'Execució incompleta. Si hi ha dades parcials, les pots consultar amb R.'
            continue
        }
        $folder = Join-Path (Get-ResultsPath $distribution) $id
        if (!(Test-Path -LiteralPath (Join-Path $folder 'baseline.gif') -PathType Leaf)) {
            throw "Windows no pot accedir al GIF generat. Obre Linux des de l’Explorador i consulta la carpeta Evolucio/Resultats del teu usuari."
        }
        $lastRun = $folder
        Write-Host "Simulació acabada. Resultats: $folder"
        Write-Host "Tria A per veure l’animació o C per obrir la carpeta."
    } catch {
        Write-Host "No s’ha pogut completar l’acció. $($_.Exception.Message)"
        Write-Host "Si el GIF no s’obre, tria C i obre baseline.gif amb el navegador. Si falla Ubuntu, obre’l des d’Inici i torna a triar P."
    }
}
