# DIGAMS Local Monitoring Prototype (Prometheus + Grafana)

This is a local production-monitoring prototype. It uses synthetic requests and has not yet been deployed to the live DIGAMS service.

## Scope and Safety

- Local-only setup for monitoring demonstration.
- No production deployment actions are included.
- Uses synthetic traffic only.
- Does not expose request payloads in metrics.
- Does not include patient names, identifiers, specimen identifiers, or raw clinical values in metrics labels.

## Local Architecture

- FastAPI runs directly on the Windows host at port `8000`.
- Prometheus and Grafana run in Docker via `docker-compose.monitoring.yml`.
- Prometheus scrapes FastAPI through `host.docker.internal:8000`.

If FastAPI is later containerized in the same Compose network, update `monitoring/prometheus/prometheus.yml` target from:

- `host.docker.internal:8000`

to:

- `api:8000`

(assuming the FastAPI service name is `api` in Compose).

## PowerShell Commands

Run these from the `pipeline` directory.

### 1) Create or activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### 3) Configure local artifact loading and start FastAPI

```powershell
$env:MODEL_SOURCE = "local"
$env:DIGAMS_MODEL_VERSION = "local-prototype-v1"
$env:DIGAMS_APPLICATION_VERSION = "0.1.0-local"
$env:DIGAMS_LOCAL_ARTIFACTS_DIR = "$PWD\artifacts\digams-amr-serving-bundle-v1"
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

### 4) Verify health endpoints

```powershell
Invoke-RestMethod http://localhost:8000/health/live
Invoke-RestMethod http://localhost:8000/health/ready
```

### 5) Verify metrics endpoint

```powershell
Invoke-WebRequest http://localhost:8000/metrics -UseBasicParsing | Select-Object -ExpandProperty Content
```

### 6) Start Prometheus and Grafana

```powershell
docker compose -f docker-compose.monitoring.yml up -d
```

### 7) Check Prometheus targets

```powershell
Start-Process "http://localhost:9090/targets"
```

### 8) Generate synthetic monitoring traffic

```powershell
python .\scripts\generate_monitoring_traffic.py --base-url http://localhost:8000 --requests 40 --delay-seconds 0.05
```

### 9) Open Grafana dashboard

```powershell
Start-Process "http://localhost:3001"
```

Grafana default credentials are read from `.env.example`:

- `GRAFANA_ADMIN_USER=admin`
- `GRAFANA_ADMIN_PASSWORD=change-me`

### 10) Stop and remove monitoring containers

```powershell
docker compose -f docker-compose.monitoring.yml down
```

### 11) Preserve or remove monitoring volumes

Preserve historical metrics and dashboard state:

```powershell
docker compose -f docker-compose.monitoring.yml down
```

Remove volumes and reset monitoring state:

```powershell
docker compose -f docker-compose.monitoring.yml down -v
```

## Expected URLs

- FastAPI docs: http://localhost:8000/docs
- Metrics: http://localhost:8000/metrics
- Liveness: http://localhost:8000/health/live
- Readiness: http://localhost:8000/health/ready
- Prometheus: http://localhost:9090
- Prometheus targets: http://localhost:9090/targets
- Grafana: http://localhost:3001
