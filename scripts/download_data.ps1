# Download Data Script for Fake News Detection Project
# This script downloads the Kaggle fake news dataset

param(
    [switch]$Force = $false,
    [string]$DataDir = ""
)

Write-Host "📥 Downloading Fake News Dataset" -ForegroundColor Green
Write-Host "=================================" -ForegroundColor Green

# Get script directory and project root
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectRoot = Split-Path -Parent $ScriptDir

# Set data directory
if ($DataDir -eq "") {
    $DataDir = "$ProjectRoot\data\raw"
}

# Ensure data directory exists
if (-not (Test-Path $DataDir)) {
    New-Item -ItemType Directory -Path $DataDir -Force | Out-Null
}

Write-Host "📂 Data directory: $DataDir" -ForegroundColor Cyan

# Check if data already exists
$TrainFile = "$DataDir\train.csv"
$TestFile = "$DataDir\test.csv"

if ((Test-Path $TrainFile) -and (Test-Path $TestFile) -and (-not $Force)) {
    Write-Host "✅ Dataset files already exist:" -ForegroundColor Green
    Write-Host "   - $TrainFile" -ForegroundColor Gray
    Write-Host "   - $TestFile" -ForegroundColor Gray
    Write-Host "   Use -Force to re-download" -ForegroundColor Yellow
    return
}

# Check if Kaggle CLI is available
Write-Host "🔍 Checking Kaggle API..." -ForegroundColor Blue
try {
    $KaggleVersion = kaggle --version 2>&1
    Write-Host "✅ Found Kaggle CLI: $KaggleVersion" -ForegroundColor Green
} catch {
    Write-Host "❌ Kaggle CLI not found. Installing..." -ForegroundColor Yellow
    try {
        pip install kaggle
        Write-Host "✅ Kaggle CLI installed successfully" -ForegroundColor Green
    } catch {
        Write-Host "❌ Failed to install Kaggle CLI. Please install manually:" -ForegroundColor Red
        Write-Host "   pip install kaggle" -ForegroundColor Cyan
        exit 1
    }
}

# Check Kaggle API credentials
Write-Host "🔐 Checking Kaggle API credentials..." -ForegroundColor Blue

$KaggleConfigDir = "$env:USERPROFILE\.kaggle"
$KaggleConfigFile = "$KaggleConfigDir\kaggle.json"

if (-not (Test-Path $KaggleConfigFile)) {
    Write-Host "❌ Kaggle API credentials not found" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please set up your Kaggle API credentials:" -ForegroundColor Yellow
    Write-Host "1. Go to https://www.kaggle.com/account" -ForegroundColor White
    Write-Host "2. Click 'Create New API Token'" -ForegroundColor White
    Write-Host "3. Save the downloaded kaggle.json to: $KaggleConfigFile" -ForegroundColor White
    Write-Host ""
    Write-Host "Or set environment variables:" -ForegroundColor Yellow
    Write-Host "   KAGGLE_USERNAME=your_username" -ForegroundColor Cyan
    Write-Host "   KAGGLE_KEY=your_key" -ForegroundColor Cyan
    exit 1
}

# Verify credentials work
Write-Host "🧪 Testing Kaggle API connection..." -ForegroundColor Blue
try {
    $TestResult = kaggle competitions list --page-size 1 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Kaggle API connection successful" -ForegroundColor Green
    } else {
        throw "API test failed"
    }
} catch {
    Write-Host "❌ Kaggle API authentication failed" -ForegroundColor Red
    Write-Host "   Please check your credentials in $KaggleConfigFile" -ForegroundColor Yellow
    exit 1
}

# Download the dataset
Write-Host "⬇️  Downloading fake news dataset..." -ForegroundColor Blue
Write-Host "   This may take a few minutes..." -ForegroundColor Gray

Set-Location $DataDir

try {
    # Download the competition data
    kaggle competitions download -c fake-news
    
    if (Test-Path "fake-news.zip") {
        Write-Host "📦 Extracting dataset..." -ForegroundColor Blue
        Expand-Archive -Path "fake-news.zip" -DestinationPath "." -Force
        
        # Clean up zip file
        Remove-Item "fake-news.zip" -Force
        
        Write-Host "✅ Dataset downloaded and extracted successfully" -ForegroundColor Green
    } else {
        throw "Download failed - zip file not found"
    }
    
} catch {
    Write-Host "❌ Failed to download dataset: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host ""
    Write-Host "Alternative download methods:" -ForegroundColor Yellow
    Write-Host "1. Download manually from: https://www.kaggle.com/c/fake-news/data" -ForegroundColor White
    Write-Host "2. Extract files to: $DataDir" -ForegroundColor White
    exit 1
}

# Verify downloaded files
Write-Host "🔍 Verifying downloaded files..." -ForegroundColor Blue

$ExpectedFiles = @("train.csv", "test.csv", "submit.csv")
$MissingFiles = @()

foreach ($File in $ExpectedFiles) {
    if (Test-Path "$DataDir\$File") {
        $FileSize = (Get-Item "$DataDir\$File").Length
        Write-Host "   ✅ $File ($('{0:N0}' -f $FileSize) bytes)" -ForegroundColor Green
    } else {
        $MissingFiles += $File
        Write-Host "   ❌ $File (missing)" -ForegroundColor Red
    }
}

if ($MissingFiles.Count -gt 0) {
    Write-Host ""
    Write-Host "⚠️  Warning: Some files are missing:" -ForegroundColor Yellow
    foreach ($File in $MissingFiles) {
        Write-Host "   - $File" -ForegroundColor Red
    }
} else {
    Write-Host ""
    Write-Host "🎉 All dataset files downloaded successfully!" -ForegroundColor Green
}

# Show basic dataset info
if (Test-Path "$DataDir\train.csv") {
    Write-Host ""
    Write-Host "📊 Dataset Information:" -ForegroundColor Cyan
    
    try {
        # Try to get basic info about the dataset
        $TrainLines = (Get-Content "$DataDir\train.csv" | Measure-Object -Line).Lines - 1
        Write-Host "   Training samples: $TrainLines" -ForegroundColor White
        
        if (Test-Path "$DataDir\test.csv") {
            $TestLines = (Get-Content "$DataDir\test.csv" | Measure-Object -Line).Lines - 1
            Write-Host "   Test samples: $TestLines" -ForegroundColor White
        }
    } catch {
        Write-Host "   Could not read dataset info" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "1. Train baseline model: .\scripts\train_baseline.ps1" -ForegroundColor White
Write-Host "2. Evaluate model: .\scripts\evaluate_model.ps1" -ForegroundColor White

Set-Location $ProjectRoot
