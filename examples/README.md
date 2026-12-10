# Demos reproducibles sin modelo

Las snapshots de esta carpeta fueron generadas por el CLI; no se editaron
dossiers a mano.

## `demo_manual`

Usa cinco claims **escritos a mano** con frases literales de Meigs, declarados
en `claims_meigs.json`. Se ejecuta en modo offline: solo corre la verificación
determinista de datos. No incluye extracción de claims por LLM ni verificación
textual.

Desde la raíz del repo:

```powershell
.\.venv\Scripts\python.exe reviewer_ai\cli\main.py review AI_Robotix_Hackathon_Papers --output outputs_demo --offline --claims-file claims_meigs.json
```

Los dossiers y el resumen están en
`examples/demo_manual/outputs_demo/dossiers/` y
`examples/demo_manual/outputs_demo/summary/`.
En la ejecución generada, los cinco claims de Meigs quedaron `Verified` por el
canal determinista de datos; esto no constituye verificación textual.

## `demo_alterado`

Es un ejemplo **sintético**: cambia intencionalmente `0.581` a `0.612` en la
fila `Sex` de una copia temporal del CSV. Los datos originales no se modifican.
El dossier deja C-01 como `Cannot be assessed`, documenta que solo dos de los
tres valores coinciden y deriva `Major revision`.

Desde la raíz del repo, prepara la copia temporal y modifica solo esa fila:

```powershell
$tempRoot = Join-Path $env:TEMP 'demo_alterado'
$paperId = '01_Meigs_2008_Type_2_Diabetes'
$paperCopy = Join-Path $tempRoot $paperId
New-Item -ItemType Directory -Path $tempRoot | Out-Null
Copy-Item -Recurse -LiteralPath (Join-Path 'AI_Robotix_Hackathon_Papers' $paperId) -Destination $paperCopy
$csvPath = Join-Path $paperCopy 'data\table_3_model_discrimination.csv'
$csvText = Get-Content -LiteralPath $csvPath -Raw
$original = 'Sex,0.534,0.502,0.565,0.581,0.546,0.617,0.01'
$altered = 'Sex,0.534,0.502,0.565,0.612,0.546,0.617,0.01'
if (-not $csvText.Contains($original)) { throw 'Expected Sex row was not found.' }
[IO.File]::WriteAllText($csvPath, $csvText.Replace($original, $altered), (New-Object System.Text.UTF8Encoding($false)))
```

Ejecuta la revisión offline y elimina la copia temporal al terminar:

```powershell
.\.venv\Scripts\python.exe reviewer_ai\cli\main.py review $tempRoot --output outputs_demo_alterado --offline --claims-file claims_meigs.json
Remove-Item -LiteralPath $tempRoot -Recurse
```

Los resultados guardados están en
`examples/demo_alterado/outputs_demo_alterado/`. Esto ilustra una discrepancia
en datos modificados a propósito; **no** demuestra la extracción por LLM ni la
verificación textual. La corrida real con LLM no se incluye porque no fue
auditada de punta a punta.
