# QAOA Max-Cut Solver: Backend

The FastAPI server for the QAOA Max-Cut Solver. The Next.js frontend (`../qaoa-max-cut-solver-frontend`) sends it a graph, and it returns the result.

## Requirements

- Python 3.12 or newer (developed on 3.14)
- pip (included with Python)

Check your version:

```bash
python3 --version
```

## Installation

### 1. Go to the backend folder

```bash
cd qaoa-max-cut-solver-backend
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
```

Windows (PowerShell):

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

When it is active, your terminal prompt starts with `(.venv)`. Activate it again every time you open a new terminal.

### 4. Install the dependencies

```bash
pip install -r requirements.txt
```

## Running the server

```bash
fastapi dev main.py
```

The server starts at http://127.0.0.1:8000 and restarts by itself when you save a file.

| URL | What it is |
| --- | --- |
| http://127.0.0.1:8000/api/health | Returns `{"status": "ok"}` when the server is running |
| http://127.0.0.1:8000/docs | Interactive API docs where you can try each endpoint |

To stop the server, press `Ctrl + C`.

## API endpoints

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/api/health` | Checks that the server is running |
| POST | `/api/solve` | Solves Max-Cut for one graph with QAOA and the classical algorithms |
| POST | `/api/noise-sweep` | Runs QAOA with noise across a range of depths or noise strengths |

The full request and response formats are in [docs/CONTRACT.md](docs/CONTRACT.md), and the machine-readable
version the frontend generates its types from is [docs/openapi.json](docs/openapi.json).

Try it from the terminal:

```bash
curl -X POST http://127.0.0.1:8000/api/solve \
  -H "Content-Type: application/json" \
  -d '{"nodes": [0,1,2,3], "edges": [[0,1],[1,2],[2,3],[3,0]], "backend": "pennylane"}'
```

Both endpoints run the real solvers. A noisy solve on a large graph can take tens of seconds; requests over
60 s are stopped with a 504 (see "How long a request takes" in [docs/CONTRACT.md](docs/CONTRACT.md)).

After changing `models/` or the endpoints, regenerate the contract file with `python scripts/export_openapi.py`.

## Running with Docker

```bash
docker build -t qaoa-backend .
docker run -p 8000:8000 qaoa-backend
```

The API is then at http://localhost:8000, the same as above. Settings can be changed with environment
variables, e.g. `docker run -p 8000:8000 -e REQUEST_TIME_LIMIT_SECONDS=120 qaoa-backend`:

| Variable | Default | What it does |
| --- | --- | --- |
| `PORT` | 8000 | Port the server listens on |
| `REQUEST_TIME_LIMIT_SECONDS` | 60 | Longest a solve may run before it gets a 504 |
| `MAX_CONCURRENT_SOLVES` | 2 | Solves at the same time before new ones get a 503 |
| `ALLOWED_ORIGINS` | (none) | Extra web addresses allowed to call the API from the browser, comma-separated, e.g. `https://our-app.vercel.app`. The frontend on this computer is always allowed. |

## Running the tests

With the virtual environment active, from the backend folder:

```bash
pytest
```

The solver tests are in `tests/`. Add `-v` to see each test by name.

## Running with the frontend

1. Start the backend as described above (port `8000`).
2. In another terminal, start the frontend from `../qaoa-max-cut-solver-frontend`.

The backend accepts browser requests from a frontend on this computer (`http://localhost` or `http://127.0.0.1`, on any
port). A frontend on another address, such as a deployed site, must be added to the `ALLOWED_ORIGINS` environment
variable (see the table above).

## Adding a new package

With the virtual environment active:

```bash
pip install <package-name>
pip freeze > requirements.txt
```

Commit the updated `requirements.txt` so everyone else gets the package with `pip install -r requirements.txt`.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `command not found: fastapi` | The virtual environment is not active. Run the activate command from step 3. |
| `Address already in use` | Another program is using port 8000. Stop it, or run `fastapi dev main.py --port 8001`. |
| Windows: `running scripts is disabled on this system` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` in PowerShell once, then activate again. |
| A package fails to install on Python 3.14 | Some packages are not built for 3.14 yet. Install Python 3.12, delete `.venv`, and create it again with `python3.12 -m venv .venv`. |
| The frontend shows `Failed to fetch` | Check that the backend is running: http://localhost:8000/api/health should show `{"status":"ok"}`. A deployed frontend's address must also be in `ALLOWED_ORIGINS`. |
# qaoa-max-cut-solver-backend
