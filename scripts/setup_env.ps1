# Setup Environment Script for Fake News Detection Project
# This script creates a virtual environment and installs dependencies

param(
    [switch]$Transformers = $false,
    [switch]$Force = $false
)

Write-Host "🚀 Setting up Fake News Detection Environment" -ForegroundColor Green
Write-Host "================================================" -ForegroundColor Green

# Get script directory and project root
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectRoot = Split-Path -Parent $ScriptDir

# Change to project directory
Set-Location $ProjectRoot
Write-Host "📂 Working in: $ProjectRoot" -ForegroundColor Cyan

# Check if Python is available
try {
    $PythonVersion = python --version 2>&1
    Write-Host "✅ Found Python: $PythonVersion" -ForegroundColor Green
} catch {
    Write-Host "❌ Python not found. Please install Python 3.8+ and add to PATH" -ForegroundColor Red
    exit 1
}

# Check Python version
$PythonVersionInfo = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
$MinVersion = [Version]"3.8"
$CurrentVersion = [Version]$PythonVersionInfo

if ($CurrentVersion -lt $MinVersion) {
    Write-Host "❌ Python $CurrentVersion found, but Python 3.8+ is required" -ForegroundColor Red
    exit 1
}

# Virtual environment setup
$VenvPath = "$ProjectRoot\venv"

if (Test-Path $VenvPath) {
    if ($Force) {
        Write-Host "🔄 Removing existing virtual environment..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force $VenvPath
    } else {
        Write-Host "⚠️  Virtual environment already exists at $VenvPath" -ForegroundColor Yellow
        Write-Host "   Use -Force to recreate or activate manually:" -ForegroundColor Yellow
        Write-Host "   .\venv\Scripts\Activate.ps1" -ForegroundColor Cyan
        return
    }
}

# Create virtual environment
Write-Host "📦 Creating virtual environment..." -ForegroundColor Blue
python -m venv venv

if (-not (Test-Path "$VenvPath\Scripts\Activate.ps1")) {
    Write-Host "❌ Failed to create virtual environment" -ForegroundColor Red
    exit 1
}

# Activate virtual environment
Write-Host "🔌 Activating virtual environment..." -ForegroundColor Blue
& "$VenvPath\Scripts\Activate.ps1"

# Upgrade pip
Write-Host "⬆️  Upgrading pip..." -ForegroundColor Blue
python -m pip install --upgrade pip

# Install base requirements
Write-Host "📥 Installing base requirements..." -ForegroundColor Blue
if (Test-Path "$ProjectRoot\requirements.txt") {
    pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Host "❌ Failed to install base requirements" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "❌ requirements.txt not found" -ForegroundColor Red
    exit 1
}

# Install transformer requirements if requested
if ($Transformers) {
    Write-Host "🤖 Installing transformer requirements..." -ForegroundColor Magenta
    if (Test-Path "$ProjectRoot\requirements-transformers.txt") {
        Write-Host "⚠️  Warning: This will install PyTorch and Transformers (large download)" -ForegroundColor Yellow
        $Confirm = Read-Host "Continue? (y/N)"
        if ($Confirm -eq "y" -or $Confirm -eq "Y") {
            pip install -r requirements-transformers.txt
            if ($LASTEXITCODE -ne 0) {
                Write-Host "❌ Failed to install transformer requirements" -ForegroundColor Red
                Write-Host "   You can install them later with:" -ForegroundColor Yellow
                Write-Host "   pip install -r requirements-transformers.txt" -ForegroundColor Cyan
            } else {
                Write-Host "✅ Transformer requirements installed successfully" -ForegroundColor Green
            }
        } else {
            Write-Host "⏭️  Skipping transformer requirements" -ForegroundColor Yellow
        }
    } else {
        Write-Host "❌ requirements-transformers.txt not found" -ForegroundColor Red
    }
}

# Create necessary directories
Write-Host "📁 Creating project directories..." -ForegroundColor Blue
$Dirs = @("data\raw", "data\processed", "models", "reports\figures")
foreach ($Dir in $Dirs) {
    $FullPath = "$ProjectRoot\$Dir"
    if (-not (Test-Path $FullPath)) {
        New-Item -ItemType Directory -Path $FullPath -Force | Out-Null
        Write-Host "   Created: $Dir" -ForegroundColor Gray
    }
}

# Test installation
Write-Host "🧪 Testing installation..." -ForegroundColor Blue
try {
    python -c "import pandas, numpy, sklearn, nltk, matplotlib, seaborn; print('✅ Core packages imported successfully')"
    Write-Host "✅ All core packages working correctly" -ForegroundColor Green
} catch {
    Write-Host "⚠️  Some packages may not be working correctly" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "🎉 Environment setup completed!" -ForegroundColor Green
Write-Host "================================================" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "1. Activate the environment: .\venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "2. Download data: .\scripts\download_data.ps1" -ForegroundColor White
Write-Host "3. Train model: .\scripts\train_baseline.ps1" -ForegroundColor White
Write-Host ""
Write-Host "For transformer models, run with -Transformers flag:" -ForegroundColor Yellow
Write-Host ".\scripts\setup_env.ps1 -Transformers" -ForegroundColor Cyan
