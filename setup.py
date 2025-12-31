#!/usr/bin/env python3
"""
Setup script for survival analysis project.
"""
import subprocess
import sys
import os


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("="*60)
    print("SURVIVAL ANALYSIS PROJECT SETUP")
    print("="*60)
    print("⚠️  RESEARCH TOOL ONLY - NOT FOR CLINICAL USE")
    print("="*60)
    
    # Check Python version
    python_version = sys.version_info
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 10):
        print(f"❌ Python 3.10+ required, found {python_version.major}.{python_version.minor}")
        sys.exit(1)
    else:
        print(f"✓ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Install dependencies
    print("\n1. Installing dependencies...")
    if not run_command("pip install -r requirements.txt", "Installing Python packages"):
        print("Failed to install dependencies. Please check requirements.txt")
        sys.exit(1)
    
    # Test installation
    print("\n2. Testing installation...")
    if not run_command("python test_installation.py", "Testing installation"):
        print("Installation test failed. Please check the error messages above.")
        sys.exit(1)
    
    # Create necessary directories
    print("\n3. Creating project directories...")
    directories = ['data', 'checkpoints', 'assets', 'logs']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    print("\n" + "="*60)
    print("✅ SETUP COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Next steps:")
    print("1. Run the demo: python scripts/demo.py")
    print("2. Train a model: python scripts/train.py --model cox_ph")
    print("3. Launch interactive demo: streamlit run demo/app.py")
    print("\n⚠️  Remember: This is a research tool only!")
    print("="*60)


if __name__ == "__main__":
    main()
