# NutriVision Food Recognition and Nutrition Analysis

NutriVision is a FastAPI-based food recognition and nutrition analysis system with a browser frontend.

The system detects food regions, classifies food using CLIP and FAISS, estimates plate scale, food area, depth, height-corrected volume, and optionally calls the OpenAI API to generate structured nutritional information.

> [!IMPORTANT]
> This project requires an NVIDIA GPU with CUDA support.
>
> CPU-only execution is currently not supported because the depth estimation and volume estimation pipeline depends on CUDA acceleration.
>
> PyTorch must be installed separately according to the user's GPU, NVIDIA driver, operating system, and supported CUDA version.

---

## Features

* Food detection using YOLO.
* Food classification using CLIP and FAISS.
* Threshold-based unknown-food and manual-review routing.
* Plate segmentation and real-world scale estimation.
* Food mask area estimation.
* Monocular metric depth estimation.
* Height correction and food volume estimation.
* Structured OpenAI nutrition estimation.
* Strict schema validation for nutritional results.
* SQLite meal history storage using `meals` and `meal_items`.
* User registration, login, authentication, and authorization.
* Frontend upload, inference, review, nutrition, and meal-history views.
* OpenAI configuration, network, nutrition, and full pipeline smoke tests.

---

# Download and Installation

## 1. System Requirements

Before downloading the project, make sure the computer has:

* Windows 10 or Windows 11.
* Python 3.11.
* Git.
* Git LFS.
* A supported NVIDIA GPU.
* An installed NVIDIA graphics driver.
* Internet access for downloading dependencies and model files.

The project currently does not support CPU-only execution.

Check whether the NVIDIA GPU and driver are available:

```powershell
nvidia-smi
```

The command should display the NVIDIA GPU model, driver version, memory usage, and supported CUDA version.

If `nvidia-smi` is not recognized or returns an error, install or update the NVIDIA graphics driver before continuing.

---

## 2. Install Git and Git LFS

Confirm that Git is installed:

```powershell
git --version
```

Confirm that Git LFS is installed:

```powershell
git lfs version
```

Initialize Git LFS:

```powershell
git lfs install
```

Git LFS is required because the repository contains large model weights and FAISS index files.

Do not use GitHub **Download ZIP**. ZIP downloads may contain only small Git LFS pointer files instead of the actual model files.

---

## 3. Clone the Repository

Open PowerShell and move to the folder where the project should be downloaded:

```powershell
cd C:\Users\user\Downloads
```

Clone the repository:

```powershell
git clone https://github.com/jockh/DL_project.git
```

Enter the project directory:

```powershell
cd DL_project
```

Download all Git LFS files:

```powershell
git lfs pull
```

Restore downloaded LFS files into the working directory:

```powershell
git lfs checkout
```

List the files managed by Git LFS:

```powershell
git lfs ls-files
```

---

## 4. Verify the Model Files

The main YOLO model should be located at:

```text
backend/models/food_detect.pt
```

Check the file size:

```powershell
Get-Item .\backend\models\food_detect.pt |
Select-Object Name, Length
```

A valid YOLO model should normally be several megabytes or larger.

If the file is only approximately 100 to 200 bytes, it is probably a Git LFS pointer file rather than the actual model.

Inspect the file:

```powershell
Get-Content .\backend\models\food_detect.pt -TotalCount 3
```

If the output begins with:

```text
version https://git-lfs.github.com/spec/v1
```

run:

```powershell
git lfs install
git lfs pull
git lfs checkout
```

Then check the model size again.

---

## 5. Create the Python Virtual Environment

Enter the backend directory:

```powershell
cd backend
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

When the environment is active, PowerShell should display:

```text
(.venv)
```

Upgrade `pip`, `setuptools`, and `wheel`:

```powershell
python -m pip install --upgrade pip setuptools wheel
```

All following Python installation commands must be executed while `.venv` is active.

---

# PyTorch and CUDA Installation

## 6. Install PyTorch Separately

PyTorch is intentionally not installed through the main `requirements.txt`.

The correct PyTorch package depends on:

* Operating system.
* NVIDIA GPU.
* NVIDIA driver version.
* Python version.
* CUDA versions currently supported by PyTorch.

Open the official PyTorch installation page:

```text
https://pytorch.org/get-started/locally/
```

Select the following options:

```text
PyTorch Build: Stable
Operating System: Windows
Package: Pip
Language: Python
Compute Platform: A supported CUDA version
```

Do not select the CPU option because this project does not support CPU-only inference.

Copy the installation command generated by the official PyTorch website and run it inside the activated virtual environment.

The command may look similar to:

```powershell
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

The CUDA version shown above is only an example. Use the command currently generated by the official PyTorch installation page.

---

## 7. Verify CUDA-enabled PyTorch

After installation, run:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
```

A correct CUDA installation should display output similar to:

```text
PyTorch: 2.x.x+cuXXX
CUDA build: 12.x
CUDA available: True
GPU: NVIDIA GeForce RTX 3050 Laptop GPU
```

The most important result is:

```text
CUDA available: True
```

If the result is:

```text
CUDA available: False
```

do not start the backend.

Possible causes include:

* The CPU version of PyTorch was installed.
* The NVIDIA graphics driver is missing or outdated.
* PyTorch was installed outside the project virtual environment.
* An incompatible PyTorch package was installed.
* The virtual environment is not active.

Remove the incorrect installation:

```powershell
python -m pip uninstall -y torch torchvision torchaudio
```

Then return to the official PyTorch installation page and install a CUDA-enabled build.

---

## 8. Install the Remaining Dependencies

After CUDA-enabled PyTorch has been installed successfully, install the remaining project dependencies:

```powershell
python -m pip install -r requirements.txt
```

The main `requirements.txt` should not contain:

```text
torch
torchvision
torchaudio
```

These packages must be installed separately to prevent the CUDA-enabled build from being replaced by an incompatible or CPU-only build.

A typical `requirements.txt` may include:

```text
redis
rq
fastapi
uvicorn[standard]
pydantic
python-dotenv
python-multipart
python-jose[cryptography]
argon2-cffi
tzdata
ultralytics
opencv-python
numpy
pillow
faiss-cpu
openai
huggingface_hub
pytest
git+https://github.com/openai/CLIP.git
```

---

# Environment Configuration

## 9. Create the `.env` File

From the `backend` directory, copy the example configuration:

```powershell
Copy-Item .env.example .env
```

Open the file:

```powershell
notepad .env
```

The public repository never stores real API keys.

Do not commit `backend/.env`.

---

## 10. CUDA Device Configuration

The current pipeline requires CUDA.

Set the following values in `backend/.env`:

```env
DEPTH_DEVICE=cuda
VOLUME_DEVICE=cuda
VOLUME_GPU_SERIALIZE=true
```

Do not change these values to `cpu`.

The current depth estimation and volume estimation pipeline does not support CPU-only execution.

Before starting the backend, confirm again:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

The output must be:

```text
True
```

---

# OpenAI Nutrition Configuration

## 11. Optional OpenAI Nutrition Analysis

The system can perform food recognition without an OpenAI API key.

However, complete generated food and nutritional information requires the user to provide their own OpenAI API key.

The safe default configuration is:

```env
OPENAI_API_KEY=
OPENAI_NUTRITION_ENABLED=False
OPENAI_NUTRITION_MODEL=
```

To enable OpenAI nutrition analysis:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_NUTRITION_ENABLED=True
OPENAI_NUTRITION_MODEL=gpt-5.4-mini
```

Replace:

```text
your_openai_api_key
```

with a valid personal API key.

Never place a real API key in:

* `README.md`
* `.env.example`
* Python source code
* screenshots
* Git commits
* issue reports
* terminal logs

The following file must remain private:

```text
backend/.env
```

---

# Backend Setup

## 12. Start the FastAPI Backend

Make sure the current directory is:

```text
DL_project/backend
```

Make sure the virtual environment is active:

```powershell
.\.venv\Scripts\Activate.ps1
```

Start the backend:

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

A successful startup should display something similar to:

```text
Uvicorn running on http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Alternative API documentation:

```text
http://127.0.0.1:8000/redoc
```

Health check:

```text
http://127.0.0.1:8000/health
```

---

# Frontend Setup

## 13. Start the Browser Frontend

The frontend is a static browser application.

Open another PowerShell terminal and enter the project root:

```powershell
cd C:\Users\user\Downloads\DL_project
```

Start a static HTTP server:

```powershell
python -m http.server 5500
```

Open the frontend:

```text
http://127.0.0.1:5500/frontdend/
```

The default backend API URL is:

```text
http://127.0.0.1:8000
```

Both the backend server and the frontend server must remain running while using the system.

---

# Redis and RQ

## 14. Background Job Requirements

The project includes:

```text
redis
rq
```

Installing the Python packages does not install the Redis server itself.

If the current configuration uses Redis Queue background jobs, a Redis server must also be installed and running.

Installing the Python client packages:

```powershell
python -m pip install redis rq
```

Check whether the Redis server is available:

```powershell
redis-cli ping
```

A running Redis server should return:

```text
PONG
```

Start an RQ worker from the backend environment using the worker command configured by the project.

If Redis and RQ are disabled in the current runtime configuration, this step may not be required.

---

# Repository Layout

```text
DL_project/
├─ backend/
│  ├─ app/                     FastAPI application
│  │  ├─ api/                  API routes
│  │  ├─ auth/                 Authentication and authorization
│  │  ├─ database/             Database schema and migration logic
│  │  ├─ jobs/                 Background inference tasks
│  │  ├─ pipeline/             Food analysis pipeline
│  │  └─ services/             Application services
│  │
│  ├─ models/                  Model weights managed by Git LFS
│  ├─ food101_faiss/           FAISS index and metadata
│  ├─ scripts/                 Utility and smoke-test scripts
│  ├─ tests/                   Backend tests
│  ├─ data/                    Local runtime data
│  ├─ .env.example             Public environment template
│  ├─ requirements.txt         Non-PyTorch dependencies
│  └─ .venv/                   Local virtual environment
│
├─ frontdend/                  Static browser frontend
├─ .gitattributes              Git LFS tracking rules
├─ .gitignore                  Ignored runtime and private files
└─ README.md
```

---

# Model Files

## 15. Git LFS Tracked Files

Large model and index files are managed by Git LFS.

Tracked file patterns may include:

```text
*.pt
*.pth
*.onnx
*.index
*.bin
```

List tracked files:

```powershell
git lfs ls-files
```

Download missing files:

```powershell
git lfs pull
```

Restore LFS files:

```powershell
git lfs checkout
```

---

## 16. Test the YOLO Model

From the `backend` directory:

```powershell
python -c "from ultralytics import YOLO; YOLO('models/food_detect.pt'); print('YOLO model OK')"
```

Expected result:

```text
YOLO model OK
```

If an error similar to the following appears:

```text
invalid load key, 'v'
```

the `.pt` file is probably a Git LFS pointer.

Run:

```powershell
cd ..
git lfs pull
git lfs checkout
cd backend
```

Then test the model again.

---

# Useful Checks

## 17. Verify Important Python Packages

Verify FastAPI:

```powershell
python -c "import fastapi; print('FastAPI OK')"
```

Verify Uvicorn:

```powershell
python -c "import uvicorn; print('Uvicorn OK')"
```

Verify YOLO:

```powershell
python -c "from ultralytics import YOLO; print('Ultralytics OK')"
```

Verify FAISS:

```powershell
python -c "import faiss; print('FAISS OK')"
```

Verify CLIP:

```powershell
python -c "import clip; print('CLIP OK')"
```

Verify JWT support:

```powershell
python -c "from jose import JWTError; print('python-jose OK')"
```

Verify Argon2:

```powershell
python -c "from argon2 import PasswordHasher; print('Argon2 OK')"
```

Verify Taipei timezone data:

```powershell
python -c "from zoneinfo import ZoneInfo; print(ZoneInfo('Asia/Taipei'))"
```

Verify CUDA:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

---

## 18. Compile the Python Source

From the `backend` directory:

```powershell
python -m compileall app tests scripts
```

---

## 19. Run Backend Tests

```powershell
python -m pytest -q tests app\tests
```

---

## 20. OpenAI Configuration Check

```powershell
python scripts/check_openai_config.py
```

---

## 21. OpenAI Network Check

```powershell
python scripts/check_openai_network.py
```

---

## 22. Live OpenAI Nutrition Test

This test may consume OpenAI API credits:

```powershell
python scripts/test_openai_nutrition.py --live
```

Make sure the following variables are configured:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_NUTRITION_ENABLED=True
```

---

# Full End-to-End Pipeline Test

## 23. Run the Full Food Pipeline Smoke Test

```powershell
python scripts/test_full_food_pipeline.py `
  --start-server `
  --server-port 8001 `
  --base-url http://127.0.0.1:8001 `
  --image data\uploads\2026-05-23\07287f39-65f9-43aa-8b82-e80720aff558.jpg `
  --plate-diameter-cm 24 `
  --timeout-seconds 600
```

Replace the example image path with an image that exists on the local computer.

Example:

```powershell
python scripts/test_full_food_pipeline.py `
  --start-server `
  --server-port 8001 `
  --base-url http://127.0.0.1:8001 `
  --image C:\Users\user\Pictures\food.jpg `
  --plate-diameter-cm 24 `
  --timeout-seconds 600
```

---

# Database and Runtime Data

SQLite databases, uploaded images, generated output files, review samples, temporary files, and logs are runtime data and are not committed to the repository.

Database schema creation and migration logic is located under:

```text
backend/app/database/
```

Runtime data may include:

```text
backend/data/
backend/data/uploads/
backend/data/outputs/
backend/data/review/
backend/logs/
*.db
*.sqlite
*.sqlite3
```

These files should normally remain ignored by Git.

---

# Troubleshooting

## `No module named uvicorn`

Install the backend dependencies:

```powershell
python -m pip install -r requirements.txt
```

Or install Uvicorn directly:

```powershell
python -m pip install "uvicorn[standard]"
```

---

## `Could not import module "main"`

The FastAPI application is located at:

```text
backend/app/main.py
```

Use:

```powershell
python -m uvicorn app.main:app --reload
```

Do not use:

```powershell
python -m uvicorn main:app --reload
```

---

## `No module named jose`

Install:

```powershell
python -m pip install "python-jose[cryptography]"
```

---

## `No module named argon2`

Install:

```powershell
python -m pip install argon2-cffi
```

---

## `No module named ultralytics`

Install:

```powershell
python -m pip install ultralytics
```

---

## `No module named faiss`

Install:

```powershell
python -m pip install faiss-cpu
```

The Python package name is `faiss-cpu`, but the import remains:

```python
import faiss
```

---

## `No module named clip`

Install OpenAI CLIP:

```powershell
python -m pip install git+https://github.com/openai/CLIP.git
```

Git must be installed before running this command.

---

## `No time zone found with key Asia/Taipei`

Install timezone data:

```powershell
python -m pip install tzdata
```

---

## `Torch not compiled with CUDA enabled`

This means the project is trying to use CUDA, but the currently installed PyTorch build does not contain CUDA support.

Check the installation:

```powershell
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

If `torch.version.cuda` displays:

```text
None
```

remove the current installation:

```powershell
python -m pip uninstall -y torch torchvision torchaudio
```

Then install a CUDA-enabled PyTorch build using the command generated by:

```text
https://pytorch.org/get-started/locally/
```

CPU-only PyTorch cannot run the current project pipeline.

---

## CUDA Out of Memory

An RTX 3050 Laptop GPU may have limited VRAM.

Close other GPU-intensive applications, including:

* Games.
* Video editors.
* Other Python model processes.
* Multiple backend server instances.
* GPU-enabled browser applications.

Check GPU memory usage:

```powershell
nvidia-smi
```

Stop unused Python processes before restarting the backend.

The project can also serialize GPU-heavy tasks with:

```env
VOLUME_GPU_SERIALIZE=true
```

---

# Security Notes

* Never commit `OPENAI_API_KEY`.
* Never commit `backend/.env`.
* Never store passwords as plain text.
* Do not log authorization headers.
* Do not log API keys.
* Do not commit user-uploaded images.
* Do not commit generated review samples.
* Do not commit SQLite runtime databases.
* Do not commit the local `.venv` directory.
* Review files before every push.

Confirm that `.env` is ignored:

```powershell
git check-ignore -v backend/.env
```

Check the repository status:

```powershell
git status
```

Search tracked files for accidentally committed API keys before publishing.

---

# Updating the Project

Pull the latest source code:

```powershell
git pull
```

Download updated model files:

```powershell
git lfs pull
```

Activate the backend environment:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
```

Update non-PyTorch dependencies:

```powershell
python -m pip install -r requirements.txt
```

Do not reinstall PyTorch from the default PyPI index unless the CUDA-enabled installation is intentionally being replaced.

---

# License

This project is released under the MIT License.

Third-party datasets, model weights, pretrained components, Python packages, and external services may have their own licenses and usage requirements.

Before redistribution or commercial use, review the upstream licenses and terms for:

* YOLO and Ultralytics.
* OpenAI CLIP.
* FAISS.
* Depth Anything V2.
* Food-101.
* Taiwan Food-101.
* Other food datasets included in the project.
* OpenAI API usage.
* Pretrained model weights.
