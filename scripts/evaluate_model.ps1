# Evaluate Model Script for Fake News Detection Project
# This script evaluates the trained baseline model

param(
    [string]$ModelPath = "",
    [string]$ConfigFile = "",
    [switch]$Detailed = $false
)

Write-Host "📊 Evaluating Fake News Detection Model" -ForegroundColor Green
Write-Host "=======================================" -ForegroundColor Green

# Get script directory and project root
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectRoot = Split-Path -Parent $ScriptDir

# Change to project directory
Set-Location $ProjectRoot
Write-Host "📂 Working in: $ProjectRoot" -ForegroundColor Cyan

# Set default paths
if ($ConfigFile -eq "") {
    $ConfigFile = "$ProjectRoot\configs\config.yaml"
}

if ($ModelPath -eq "") {
    $ModelPath = "$ProjectRoot\models\baseline_model.pkl"
}

# Activate virtual environment if it exists
$VenvPath = "$ProjectRoot\venv"
if (Test-Path "$VenvPath\Scripts\Activate.ps1") {
    Write-Host "🔌 Activating virtual environment..." -ForegroundColor Blue
    & "$VenvPath\Scripts\Activate.ps1"
} else {
    Write-Host "⚠️  Virtual environment not found. Make sure dependencies are installed." -ForegroundColor Yellow
}

# Check if required files exist
Write-Host "🔍 Checking prerequisites..." -ForegroundColor Blue

$RequiredFiles = @{
    "Config file" = $ConfigFile
    "Model file" = $ModelPath
    "Vectorizer" = "$ProjectRoot\models\tfidf_vectorizer.pkl"
    "Test data" = "$ProjectRoot\data\raw\test.csv"
    "Evaluation script" = "$ProjectRoot\src\models\evaluate.py"
}

$MissingFiles = @()
foreach ($FileDesc in $RequiredFiles.Keys) {
    $FilePath = $RequiredFiles[$FileDesc]
    if (Test-Path $FilePath) {
        Write-Host "   ✅ $FileDesc" -ForegroundColor Green
    } else {
        Write-Host "   ❌ $FileDesc (missing: $FilePath)" -ForegroundColor Red
        $MissingFiles += $FileDesc
    }
}

if ($MissingFiles.Count -gt 0) {
    Write-Host ""
    Write-Host "❌ Missing required files. Please ensure:" -ForegroundColor Red
    Write-Host "1. Model is trained: .\scripts\train_baseline.ps1" -ForegroundColor White
    Write-Host "2. Dataset is downloaded: .\scripts\download_data.ps1" -ForegroundColor White
    exit 1
}

# Test Python environment
Write-Host "🐍 Testing Python environment..." -ForegroundColor Blue
try {
    $TestResult = python -c "import pandas, numpy, sklearn, matplotlib, seaborn, yaml; print('All required packages available')" 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "   ✅ All required packages available" -ForegroundColor Green
    } else {
        throw "Package import failed"
    }
} catch {
    Write-Host "   ❌ Missing required packages. Run setup script:" -ForegroundColor Red
    Write-Host "   .\scripts\setup_env.ps1" -ForegroundColor Cyan
    exit 1
}

# Create reports directory
Write-Host "📁 Creating reports directory..." -ForegroundColor Blue
$ReportsDir = "$ProjectRoot\reports\figures"
if (-not (Test-Path $ReportsDir)) {
    New-Item -ItemType Directory -Path $ReportsDir -Force | Out-Null
    Write-Host "   Created: reports\figures" -ForegroundColor Gray
}

# Start evaluation
Write-Host ""
Write-Host "🚀 Starting model evaluation..." -ForegroundColor Green
Write-Host "   This will generate comprehensive performance metrics" -ForegroundColor Gray
Write-Host ""

$StartTime = Get-Date

try {
    # Run the evaluation script
    $EvalArgs = @()
    if ($Detailed) {
        $EvalArgs += "--detailed"
    }
    
    python -m src.models.evaluate @EvalArgs
    
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation script failed with exit code $LASTEXITCODE"
    }
    
    $EndTime = Get-Date
    $Duration = $EndTime - $StartTime
    
    Write-Host ""
    Write-Host "🎉 Evaluation completed successfully!" -ForegroundColor Green
    Write-Host "   Duration: $($Duration.ToString('mm\:ss'))" -ForegroundColor Cyan
    
} catch {
    Write-Host ""
    Write-Host "❌ Evaluation failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

# Check generated reports
Write-Host ""
Write-Host "📈 Checking generated reports and visualizations..." -ForegroundColor Blue

$ReportFiles = @{
    "Confusion Matrix" = "$ReportsDir\confusion_matrix.png"
    "ROC Curve" = "$ReportsDir\roc_curve.png"
    "Precision-Recall Curve" = "$ReportsDir\pr_curve.png"
    "Feature Importance" = "$ReportsDir\feature_importance.png"
    "Prediction Distribution" = "$ReportsDir\prediction_distribution.png"
    "Classification Report" = "$ProjectRoot\reports\classification_report.txt"
}

$GeneratedFiles = @()
foreach ($FileDesc in $ReportFiles.Keys) {
    $FilePath = $ReportFiles[$FileDesc]
    if (Test-Path $FilePath) {
        $FileSize = (Get-Item $FilePath).Length
        Write-Host "   ✅ $FileDesc ($('{0:N0}' -f $FileSize) bytes)" -ForegroundColor Green
        $GeneratedFiles += $FilePath
    } else {
        Write-Host "   ⚠️  $FileDesc (not generated)" -ForegroundColor Yellow
    }
}

# Show some basic model info if available
if (Test-Path "$ProjectRoot\reports\classification_report.txt") {
    Write-Host ""
    Write-Host "📋 Model Performance Summary:" -ForegroundColor Magenta
    
    try {
        $ReportContent = Get-Content "$ProjectRoot\reports\classification_report.txt" -ErrorAction SilentlyContinue
        
        # Try to extract accuracy, precision, recall, f1-score
        $MetricsLines = $ReportContent | Select-String -Pattern "(accuracy|precision|recall|f1-score)"
        
        if ($MetricsLines) {
            foreach ($Line in $MetricsLines) {
                $CleanLine = $Line.ToString().Trim()
                if ($CleanLine -match "accuracy") {
                    Write-Host "   📊 $CleanLine" -ForegroundColor White
                }
            }
        }
        
        # Show macro avg if available
        $MacroLine = $ReportContent | Select-String -Pattern "macro avg"
        if ($MacroLine) {
            Write-Host "   📈 $($MacroLine.ToString().Trim())" -ForegroundColor White
        }
        
    } catch {
        Write-Host "   Could not parse performance metrics" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "🎯 Generated Reports:" -ForegroundColor Cyan
foreach ($FilePath in $GeneratedFiles) {
    $RelativePath = $FilePath -replace [regex]::Escape($ProjectRoot), "."
    Write-Host "   📁 $RelativePath" -ForegroundColor White
}

Write-Host ""
Write-Host "🔍 Next Steps:" -ForegroundColor Cyan
Write-Host "1. Review visualizations in: .\reports\figures\" -ForegroundColor White
Write-Host "2. Read detailed report: .\reports\classification_report.txt" -ForegroundColor White
Write-Host "3. Make predictions: .\scripts\predict.ps1 -Text 'Your news text'" -ForegroundColor White

# Open reports folder if requested
if ($GeneratedFiles.Count -gt 0) {
    Write-Host ""
    $OpenReports = Read-Host "Open reports folder? (y/N)"
    if ($OpenReports -eq "y" -or $OpenReports -eq "Y") {
        try {
            Invoke-Item "$ProjectRoot\reports"
        } catch {
            Write-Host "   Could not open reports folder automatically" -ForegroundColor Yellow
        }
    }
}
