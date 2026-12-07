# Telco Customer Churn

Predicting customer churn on the IBM Telco Customer Churn dataset.
See [docs/ROADMAP.md](docs/ROADMAP.md) for project phases and status, and
[docs/ml_canvas.html](docs/ml_canvas.html) for the ML canvas.

## Requirements

- Docker (with Docker Compose)
- GNU make (on Windows: `choco install make`)
- A Kaggle API token at `~/.kaggle/kaggle.json`
  (Kaggle → Settings → API → *Create New Token*). It is mounted read-only into the
  container and is only needed to download the dataset.

## First run

```bash
make setup     # build + start the container, install deps, download the dataset
make jupyter   # JupyterLab at http://localhost:8888 (use the token printed in the terminal)
```

Then open `notebooks/01_exploratory_data_analysis.ipynb`.

Run `make` (or `make help`) to list every command. The common ones:

| Command        | What it does                                         |
|----------------|------------------------------------------------------|
| `make setup`   | First run: `up` + `install` + `data`                 |
| `make up`      | Build (if needed) and start the container            |
| `make down`    | Stop and remove the container                        |
| `make shell`   | Bash shell inside the container                      |
| `make data`    | Download the dataset into `data/raw/` (skips if present) |
| `make jupyter` | Start JupyterLab                                     |
| `make test`    | Run pytest                                           |
| `make lint`    | ruff + black checks                                  |

**VS Code:** instead of `make setup`, you can *Reopen in Container* (dev container).
Run `make data` afterwards from the host to fetch the dataset.

## Layout

```
data/        raw/, interim/, processed/ (git-ignored)
docs/        roadmap and ML canvas
models/      trained models
notebooks/   EDA and experiments
reports/     generated reports
tests/       tests
```
