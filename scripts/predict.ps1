# Predict Script for Fake News Detection Project
# This script makes predictions on new text using the trained model

param(
    [Parameter(Mandatory=$true)]
    [string]$Text,
    [string]$Title = "",
    [string]$Author = "",
    [string]$ModelPath = "",
    [string]$ConfigFile = "",
    [switch]$Detailed = $false
)

Write-Host "🔮 Fake News Prediction" -ForegroundColor Green
Write-Host "=======================" -ForegroundColor Green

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
    "Prediction script" = "$ProjectRoot\src\models\predict.py"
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
    Write-Host "2. Project structure is complete" -ForegroundColor White
    exit 1
}

# Test Python environment
Write-Host "🐍 Testing Python environment..." -ForegroundColor Blue
try {
    $TestResult = python -c "import pandas, numpy, sklearn, yaml, joblib; print('All required packages available')" 2>&1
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

# Display input information
Write-Host ""
Write-Host "📝 Input Article:" -ForegroundColor Magenta

if ($Title -ne "") {
    Write-Host "   📰 Title: $Title" -ForegroundColor White
}

if ($Author -ne "") {
    Write-Host "   ✍️  Author: $Author" -ForegroundColor White
}

$DisplayText = if ($Text.Length -gt 200) { $Text.Substring(0, 200) + "..." } else { $Text }
Write-Host "   📄 Text: $DisplayText" -ForegroundColor White

if ($Text.Length -gt 200) {
    Write-Host "   📊 Full text length: $($Text.Length) characters" -ForegroundColor Gray
}

# Make prediction
Write-Host ""
Write-Host "🤖 Making prediction..." -ForegroundColor Blue

try {
    # Prepare arguments for Python script
    $PredictArgs = @(
        "--text", $Text
    )
    
    if ($Title -ne "") {
        $PredictArgs += @("--title", $Title)
    }
    
    if ($Author -ne "") {
        $PredictArgs += @("--author", $Author)
    }
    
    if ($ConfigFile -ne "") {
        $PredictArgs += @("--config", $ConfigFile)
    }
    
    # Run prediction
    $PredictionOutput = python -m src.models.predict @PredictArgs 2>&1
    
    if ($LASTEXITCODE -ne 0) {
        throw "Prediction failed with exit code $LASTEXITCODE"
    }
    
    Write-Host "✅ Prediction completed successfully!" -ForegroundColor Green
    
    # Display prediction output
    Write-Host ""
    Write-Host "🎯 Prediction Results:" -ForegroundColor Cyan
    Write-Host $PredictionOutput -ForegroundColor White
    
} catch {
    Write-Host ""
    Write-Host "❌ Prediction failed: $($_.Exception.Message)" -ForegroundColor Red
    
    if ($PredictionOutput) {
        Write-Host ""
        Write-Host "Error details:" -ForegroundColor Yellow
        Write-Host $PredictionOutput -ForegroundColor Red
    }
    
    exit 1
}

# Additional analysis if detailed mode
if ($Detailed) {
    Write-Host ""
    Write-Host "🔬 Detailed Analysis:" -ForegroundColor Magenta
    
    # Text statistics
    $WordCount = ($Text -split '\s+').Count
    $SentenceCount = ($Text -split '[.!?]+').Count
    $AvgWordsPerSentence = if ($SentenceCount -gt 0) { [math]::Round($WordCount / $SentenceCount, 1) } else { 0 }
    
    Write-Host "   📊 Text Statistics:" -ForegroundColor Cyan
    Write-Host "      - Character count: $($Text.Length)" -ForegroundColor White
    Write-Host "      - Word count: $WordCount" -ForegroundColor White
    Write-Host "      - Sentence count: $SentenceCount" -ForegroundColor White
    Write-Host "      - Avg words/sentence: $AvgWordsPerSentence" -ForegroundColor White
    
    # Check for potential fake news indicators
    $FakeIndicators = @()
    
    if ($Text -match '!{2,}') { $FakeIndicators += "Multiple exclamation marks" }
    if ($Text -match '[A-Z]{5,}') { $FakeIndicators += "Excessive capitalization" }
    if ($Text -match '\b(BREAKING|URGENT|SHOCKING|UNBELIEVABLE)\b') { $FakeIndicators += "Sensational keywords" }
    if ($WordCount -lt 50) { $FakeIndicators += "Very short article" }
    if ($Text -match '\b(click here|find out|you won''t believe)\b') { $FakeIndicators += "Clickbait phrases" }
    
    if ($FakeIndicators.Count -gt 0) {
        Write-Host ""
        Write-Host "   ⚠️  Potential indicators detected:" -ForegroundColor Yellow
        foreach ($Indicator in $FakeIndicators) {
            Write-Host "      - $Indicator" -ForegroundColor Yellow
        }
    } else {
        Write-Host ""
        Write-Host "   ✅ No obvious fake news indicators detected" -ForegroundColor Green
    }
}

Write-Host ""
Write-Host "🎯 Next Steps:" -ForegroundColor Cyan
Write-Host "1. Verify from multiple reliable sources" -ForegroundColor White
Write-Host "2. Check author credentials and publication date" -ForegroundColor White
Write-Host "3. Look for supporting evidence and references" -ForegroundColor White

Write-Host ""
Write-Host "⚠️  Disclaimer:" -ForegroundColor Yellow
Write-Host "   This is an automated prediction tool. Always verify news from multiple" -ForegroundColor Gray
Write-Host "   reliable sources before making any decisions based on the content." -ForegroundColor Gray
