# push_to_github.ps1
# Helper script to initialize git, create .gitignore, commit and push to GitHub.
# Usage: Run from project root in PowerShell: .\tools\push_to_github.ps1

# Prompt for repository remote URL
$remote = Read-Host "Enter the GitHub repo URL (e.g. https://github.com/username/repo.git). Leave empty to only init locally"
$includeModel = Read-Host "Include saved_model/model.pkl in the repository? (y/N)"

# Create a .gitignore (appends if exists)
$gitignorePath = ".gitignore"
if (-Not (Test-Path $gitignorePath)) {
    @(
        "# Python artifacts",
        "__pycache__/",
        "*.py[cod]",
        "*.pyo",
        "*.pyd",
        "env/",
        ".venv/",
        "venv/",
        ".venv/",
        "pip-log.txt",
        "pip-delete-this-directory.txt",
        "# VS Code",
        ".vscode/",
        "# Jupyter",
        "*.ipynb_checkpoints",
        "# OS files",
        "Thumbs.db",
        "ehthumbs.db",
        "Desktop.ini",
        "# Logs",
        "logs/",
        "*.log"
    ) | Out-File -FilePath $gitignorePath -Encoding utf8
    Write-Host "Created .gitignore"
} else {
    Write-Host ".gitignore already exists, leaving it unchanged"
}

if ($includeModel -ne 'y' -and $includeModel -ne 'Y') {
    # Ensure model path is ignored
    $modelEntry = "saved_model/model.pkl"
    $content = Get-Content $gitignorePath -Raw
    if ($content -notmatch [regex]::Escape($modelEntry)) {
        Add-Content -Path $gitignorePath -Value "`n# Ignore trained model (optional)`nsaved_model/model.pkl"
        Write-Host "Added saved_model/model.pkl to .gitignore"
    } else {
        Write-Host "saved_model/model.pkl already in .gitignore"
    }
} else {
    Write-Host "Will include saved_model/model.pkl in the repo"
}

# Initialize git repo if not already
if (-Not (Test-Path ".git")) {
    git init
    Write-Host "Initialized empty git repository"
} else {
    Write-Host "Git repository already initialized"
}

# Stage files and commit
git add .
$commitMsg = Read-Host "Enter commit message (default: 'Initial commit: AI Disease Prediction System')"
if ([string]::IsNullOrWhiteSpace($commitMsg)) { $commitMsg = 'Initial commit: AI Disease Prediction System' }

git commit -m $commitMsg
Write-Host "Committed files"

if (-Not [string]::IsNullOrWhiteSpace($remote)) {
    # Add remote and push
    git remote add origin $remote
    git branch -M main
    Write-Host "Pushing to remote origin main..."
    git push -u origin main
    Write-Host "Push complete"
} else {
    Write-Host "No remote provided. Repository initialized locally. Add a remote later with:\n   git remote add origin https://github.com/username/repo.git\n   git push -u origin main"
}
