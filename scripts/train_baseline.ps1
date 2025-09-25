# Train Baseline Model Script for Fake News Detection Project
# This script trains the TF-IDF + Logistic Regression baseline model

param(
    [switch]$SkipValidation = $false,
    [string]$ConfigFile = ""
)

Write-Host "🤖 Training Baseline Model" -ForegroundColor Green
Write-Host "=========================" -ForegroundColor Green

# Get script directory and project root
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectRoot = Split-Path -Parent $ScriptDir

# Change to project directory
Set-Location $ProjectRoot
Write-Host "📂 Working in: $ProjectRoot" -ForegroundColor Cyan

# Set config file path
if ($ConfigFile -eq "") {
    $ConfigFile = "$ProjectRoot\configs\config.yaml"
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
    "Training data" = "$ProjectRoot\data\raw\train.csv"
    "Training script" = "$ProjectRoot\src\models\train_baseline.py"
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
    Write-Host "1. Dataset is downloaded: .\scripts\download_data.ps1" -ForegroundColor White
    Write-Host "2. Project structure is complete" -ForegroundColor White
    exit 1
}

# Test Python environment
Write-Host "🐍 Testing Python environment..." -ForegroundColor Blue
try {
    $TestResult = python -c "import pandas, numpy, sklearn, nltk, matplotlib, seaborn, yaml, joblib; print('All required packages available')" 2>&1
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

# Create output directories
Write-Host "📁 Creating output directories..." -ForegroundColor Blue
$Dirs = @("models", "reports", "reports\figures")
foreach ($Dir in $Dirs) {
    $FullPath = "$ProjectRoot\$Dir"
    if (-not (Test-Path $FullPath)) {
        New-Item -ItemType Directory -Path $FullPath -Force | Out-Null
        Write-Host "   Created: $Dir" -ForegroundColor Gray
    }
}

# Start training
Write-Host ""
Write-Host "🚀 Starting baseline model training..." -ForegroundColor Green
Write-Host "   This may take several minutes depending on dataset size" -ForegroundColor Gray
Write-Host ""

$StartTime = Get-Date

try {
    # Run the training script
    $TrainingArgs = @()
    if ($SkipValidation) {
        $TrainingArgs += "--skip-validation"
    }
    
    python -m src.models.train_baseline @TrainingArgs
    
    if ($LASTEXITCODE -ne 0) {
        throw "Training script failed with exit code $LASTEXITCODE"
    }
    
    $EndTime = Get-Date
    $Duration = $EndTime - $StartTime
    
    Write-Host ""
    Write-Host "🎉 Training completed successfully!" -ForegroundColor Green
    Write-Host "   Duration: $($Duration.ToString('mm\:ss'))" -ForegroundColor Cyan
    
} catch {
    Write-Host ""
    Write-Host "❌ Training failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

# Check if model files were created
Write-Host ""
Write-Host "🔍 Verifying model files..." -ForegroundColor Blue

$ModelFiles = @{
    "Model" = "$ProjectRoot\models\baseline_model.pkl"
    "Vectorizer" = "$ProjectRoot\models\tfidf_vectorizer.pkl"
}

$AllFilesExist = $true
foreach ($FileDesc in $ModelFiles.Keys) {
    $FilePath = $ModelFiles[$FileDesc]
    if (Test-Path $FilePath) {
        $FileSize = (Get-Item $FilePath).Length
        Write-Host "   ✅ $FileDesc ($('{0:N0}' -f $FileSize) bytes)" -ForegroundColor Green
    } else {
        Write-Host "   ❌ $FileDesc (not found: $FilePath)" -ForegroundColor Red
        $AllFilesExist = $false
    }
}

if (-not $AllFilesExist) {
    Write-Host ""
    Write-Host "⚠️  Some model files are missing. Training may not have completed successfully." -ForegroundColor Yellow
}

# Check for generated reports
Write-Host ""
Write-Host "📊 Checking generated reports..." -ForegroundColor Blue

$ReportFiles = @(
    "$ProjectRoot\reports\figures\confusion_matrix_baseline.png",
    "$ProjectRoot\reports\classification_report.txt"
)

foreach ($ReportFile in $ReportFiles) {
    if (Test-Path $ReportFile) {
        Write-Host "   ✅ $(Split-Path -Leaf $ReportFile)" -ForegroundColor Green
    } else {
        Write-Host "   ⚠️  $(Split-Path -Leaf $ReportFile) (not generated)" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "🎯 Next Steps:" -ForegroundColor Cyan
Write-Host "1. Evaluate model: .\scripts\evaluate_model.ps1" -ForegroundColor White
Write-Host "2. Make predictions: .\scripts\predict.ps1 -Text 'Your news article text'" -ForegroundColor White
Write-Host "3. View reports in: .\reports\" -ForegroundColor White

if (Test-Path "$ProjectRoot\reports\figures\confusion_matrix_baseline.png") {
    Write-Host ""
    Write-Host "📈 View confusion matrix:" -ForegroundColor Magenta
    Write-Host "   .\reports\figures\confusion_matrix_baseline.png" -ForegroundColor Cyan
}
