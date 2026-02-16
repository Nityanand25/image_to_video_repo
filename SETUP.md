# Project Setup Guide

## Virtual Environment Setup

Your project is now ready to use! Here's a summary of what was set up:

### Created Files:
- `venv/` - Python virtual environment
- `requirements.txt` - Project dependencies
- `.gitignore` - Git ignore file

### Installed Packages:
- **moviepy** (1.0.3) - Video processing library
- **opencv-python** (4.8.1.78) - Computer vision library
- **numpy** (1.24.3) - Numerical computing library

All dependencies and their sub-dependencies are installed.

## Activation Instructions

### On macOS/Linux:
```bash
cd "/Users/nityanand.yadav1/Documents/Personal Works/image_to_video"
source venv/bin/activate
```

### On Windows:
```bash
cd "path\to\image_to_video"
venv\Scripts\activate
```

## Verify Installation

To verify everything is working correctly, run:
```bash
python -c "import moviepy; import cv2; import numpy; print('All packages imported successfully!')"
```

## Running Python Scripts

With the virtual environment activated, you can run any of your scripts:
```bash
python animate_image.py
python apply_trim_and_transition.py
# etc.
```

## Installing New Packages

If you need to install additional packages:
```bash
# Make sure venv is activated
pip install package_name

# Then update requirements.txt
pip freeze > requirements.txt
```

## Deactivating Virtual Environment

When you're done working:
```bash
deactivate
```
