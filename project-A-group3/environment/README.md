# Environment

Use CPython 3.11.11. Runtime packages are pinned in `requirements.txt`;
`requirements-dev.txt` adds Black 25.1.0, used to format the Python code.

From the project root, create and activate a virtual environment, then install
the development environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r environment\requirements-dev.txt
```
