"""Linux monitoring UI and managed experiment API. Run one Uvicorn worker."""
from contextlib import asynccontextmanager
import asyncio
import json
import os
from pathlib import Path
import shutil
import threading
import time

from fastapi import Body, FastAPI, HTTPException, Request, Query
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles

from app.jobs import ARTIFACTS, Jobs
from tools.results import history_path, results_root
from app.optimization import Controller, Options, control, list_tasks, status as optimization_status
from tools.run_experiment import validate_config
from app.comparisons import Comparisons
from app.provenance import DecisionInput, TraceProfile
from app import integrations
from contracts.platform import EbpfBatch, CacheBatch, StrategyRequest, StrategyAdvice, WindowStrategyRequest
from contracts.monitoring import MonitoringProfile
from policy.interface import GPU_STRATEGIES, STRATEGIES, evaluate
from app.monitor import Monitor
from app.monitor_data import compact_samples, metadata, overview, recent_snapshots
from policy.demo import recommend_policy

STATIC = Path(__file__).parent / "static"
monitor = Monitor(os.environ.get("TRACEKV_VLLM_METRICS_URL", "http://127.0.0.1:8000/metrics"))
jobs = Jobs(results_root())
comparisons = Comparisons(jobs)
active_optimizer = None
_analyzing = set()
_shutting_down = threading.Event()
SSE_MAX_DURATION_S = 60.0
# Keep background host sampling out of every managed run, comparison, or optimization.
from app.runtime import port_busy


def _monitor_should_pause():
    if jobs.reservation is not None:
        return True
    if jobs.process is not None and jobs.process.poll() is None:
        return True
    if active_optimizer is not None and active_optimizer.thread is not None and active_optimizer.thread.is_alive():
        return True
    return port_busy("managed-gpu") or port_busy(8000)


monitor.paused_when = _monitor_should_pause


@asynccontextmanager
async def lifespan(app):
    _shutting_down.clear()
    monitor.start()
    try:
        yield
    finally:
        _shutting_down.set()
        try:
            if active_optimizer is not None:
                if hasattr(active_optimizer, "close"):
                    active_optimizer.close(timeout=10)
                elif active_optimizer.thread and active_optimizer.thread.is_alive():
                    try:
                        control(jobs.root, active_optimizer.path.parent.name, "pause")
                    except RuntimeError:
                        pass
                    active_optimizer.thread.join(timeout=10)
            comparisons.close()
            jobs.close()
            monitor.close()
        finally:
            _shutting_down.clear()


app = FastAPI(title="TraceKV Linux Monitor", version="0.3", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/docs", response_class=HTMLResponse, include_in_schema=False)
def offline_docs():
    from html import escape
    schema = app.openapi()
    sections = []
    for path, methods in sorted(schema["paths"].items()):
        for method, operation in methods.items():
            title = escape(f"{method.upper()} {path} · {operation.get('summary', '')}")
            body = escape(json.dumps(operation, ensure_ascii=False, indent=2))
            sections.append(f"<details><summary>{title}</summary><pre>{body}</pre></details>")
    models = escape(json.dumps(schema.get("components", {}), ensure_ascii=False, indent=2))
    return ("""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>TraceKV 接口文档</title>
    <style>body{font:16px/1.6 system-ui;max-width:75rem;margin:2rem auto;padding:0 1rem;color:#16334a}
    summary{cursor:pointer;padding:.6rem;border-bottom:1px solid #dfe7ee}pre{background:#f3f7fa;
    padding:1rem;overflow:auto}a{color:#1758a3}</style><h1>TraceKV 接口文档</h1>
    <p>展开接口查看参数及响应。 <a href="/openapi.json">OpenAPI JSON</a> ·
    <a href="/api/v1/interfaces/guide">集成指南</a></p>""" + "".join(sections)
            + f"<details><summary>数据模型</summary><pre>{models}</pre></details></html>")


@app.middleware("http")
async def local_writes(request: Request, call_next):
    if request.method in ("POST", "PUT", "DELETE"):
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "Cross-origin writes are not allowed"}, status_code=403)
    return await call_next(request)


_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="8" fill="#1758a3"/>'
    '<text x="16" y="21.5" text-anchor="middle" font-family="system-ui,sans-serif" '
    'font-size="14" font-weight="700" fill="#ffffff">TK</text>'
    '</svg>'
)


@app.get("/")
def index():
    return RedirectResponse("/monitor", status_code=307)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(
        content=_FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/monitor", include_in_schema=False)
def monitor_page():
    return FileResponse(STATIC / "monitor.html")


@app.get("/demo", include_in_schema=False)
def demo_page():
    return FileResponse(STATIC / "demo.html")


@app.get("/experiments", include_in_schema=False)
def experiments_page():
    return FileResponse(STATIC / "experiments.html")


@app.get("/runs", include_in_schema=False)
def runs_page():
    return FileResponse(STATIC / "runs.html")


@app.get("/report", include_in_schema=False)
def report_page():
    return FileResponse(STATIC / "report.html")


@app.get("/api/v1/reports/trend")
def recent_reports_trend(
    limit: int = Query(10, ge=1, le=30),
    group_by: str | None = Query(None),
    comparability_group: str | None = Query(None),
    optimization_id: str | None = None,
):
    from app.decisions import build_recent_trend
    return build_recent_trend(jobs.root, limit=limit, group_by=group_by,
                              comparability_group=comparability_group, optimization_id=optimization_id)


@app.get("/api/v1/launch-preset")
def get_launch_preset():
    from app.decisions import load_launch_preset
    return load_launch_preset(jobs.root)


@app.put("/api/v1/launch-preset")
def update_launch_preset(payload: dict):
    from app.decisions import save_launch_preset
    try:
        return save_launch_preset(jobs.root, payload)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/v1/interfaces", tags=["Integration contracts"])
def interface_contracts():
    return integrations.contracts()


@app.get("/api/v1/interfaces/guide", include_in_schema=False)
def interface_guide():
    return FileResponse(STATIC.parents[1] / "docs/interfaces.md", media_type="text/plain; charset=utf-8")


@app.get("/api/v1/interfaces/examples/{name}", tags=["Integration contracts"])
def interface_example(name: str):
    filenames = {"ebpf": "ebpf-batch-v1.json", "cache": "cache-batch-v1.json",
                 "strategy-request": "strategy-request-v1.json",
                 "strategy-response": "strategy-response-v1.json"}
    if name not in filenames:
        raise HTTPException(404, "Unknown example")
    return FileResponse(STATIC.parents[1] / "contracts/examples" / filenames[name], media_type="application/json")


@app.get("/api/v1/integrations", tags=["Integration contracts"])
def integration_capabilities():
    return integrations.capabilities()


@app.get("/api/v1/strategies", tags=["Cache strategy"])
def strategies():
    return {"interface_version": "1.0", "apply_modes": ["next_run"], "strategies": STRATEGIES,
            "gpu_strategies": GPU_STRATEGIES}


@app.get("/api/v1/monitoring/strategies", tags=["KV monitoring"])
def monitoring_strategies():
    from policy.monitoring import catalog
    return catalog()


@app.post("/api/v1/strategies/evaluate", tags=["Cache strategy"], response_model=StrategyAdvice,
          response_model_exclude_unset=True)
def strategy_recommendation(request: StrategyRequest):
    try:
        from app.recommendations import register
        return register(
            jobs, evaluate(request), request.snapshot,
            request.current_config.model_dump(), diagnosis=request.diagnosis,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/v1/strategies/evaluate-window", tags=["Cache strategy"], response_model=StrategyAdvice)
def window_recommendation(request: WindowStrategyRequest):
    from app.window_advice import recommend
    try:
        return recommend(jobs, monitor, request)
    except FileNotFoundError as exc:
        raise HTTPException(404, "未找到实验或测量记录。") from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/v1/recommendations/{recommendation_id}", tags=["Cache strategy"])
def recommendation_detail(recommendation_id: str):
    from app.recommendations import get
    try:
        return get(jobs, recommendation_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Recommendation not found") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def ingest(run_id, source, packet):
    try:
        folder = jobs.resolve(run_id)
        return integrations.accept(folder, source, packet)
    except FileExistsError as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "Experiment not found") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/v1/runs/{run_id}/telemetry/ebpf", tags=["eBPF integration"], status_code=201)
def ingest_ebpf(run_id: str, packet: EbpfBatch):
    return ingest(run_id, "ebpf", packet)


@app.post("/api/v1/runs/{run_id}/telemetry/cache", tags=["Cache strategy"], status_code=201)
def ingest_cache(run_id: str, packet: CacheBatch):
    return ingest(run_id, "cache", packet)


@app.get("/api/v1/runs/{run_id}/telemetry", tags=["Integration contracts"])
def telemetry_summary(run_id: str):
    try:
        return integrations.summarize(jobs.resolve(run_id))
    except (OSError, ValueError) as exc:
        raise HTTPException(404, "Experiment not found") from exc


@app.get("/api/v1/runs/{run_id}/telemetry/{source}/batches/{batch_id}", tags=["Integration contracts"])
def telemetry_batch(run_id: str, source: str, batch_id: str):
    try:
        return integrations.read_batch(jobs.resolve(run_id), source, batch_id)
    except (OSError, ValueError) as exc:
        raise HTTPException(404, "Batch not found") from exc


@app.post("/api/v1/runs/{run_id}/replay", tags=["Cache strategy"])
def replay_run(run_id: str, payload: dict | None = Body(default=None)):
    from policy.replay import replay_candidates
    try:
        out = jobs.resolve(run_id)
    except (OSError, ValueError) as exc:
        raise HTTPException(404, "Experiment not found") from exc

    if payload is None:
        body: dict = {}
    elif isinstance(payload, dict):
        body = payload
    else:
        raise HTTPException(422, "Replay payload must be a JSON object")

    gpu_policies = body.get("gpu_policies")
    cpu_policies = body.get("cpu_policies")
    gpu_capacity = body.get("gpu_capacity")
    cpu_capacity = body.get("cpu_capacity")

    if gpu_policies is not None and (
        not isinstance(gpu_policies, list) or not all(isinstance(p, str) for p in gpu_policies)
    ):
        raise HTTPException(422, "gpu_policies must be a list of strings")
    if cpu_policies is not None and (
        not isinstance(cpu_policies, list) or not all(isinstance(p, str) for p in cpu_policies)
    ):
        raise HTTPException(422, "cpu_policies must be a list of strings")
    for field_name, cap_val in (("gpu_capacity", gpu_capacity), ("cpu_capacity", cpu_capacity)):
        if cap_val is not None and (isinstance(cap_val, bool) or not isinstance(cap_val, int) or cap_val < 0):
            raise HTTPException(422, f"{field_name} must be a non-negative integer or null")

    manifest_path = out / "manifest.json"
    manifest = metadata(manifest_path) if manifest_path.is_file() else {}
    cfg = manifest.get("config") if isinstance(manifest, dict) and isinstance(manifest.get("config"), dict) else {}
    if gpu_capacity is None:
        raw_gpu = cfg.get("gpu_kv_blocks")
        if isinstance(raw_gpu, int) and not isinstance(raw_gpu, bool) and raw_gpu > 1:
            gpu_capacity = raw_gpu - 1
    if cpu_capacity is None:
        raw_cpu = cfg.get("cpu_kv_blocks")
        if isinstance(raw_cpu, int) and not isinstance(raw_cpu, bool) and raw_cpu > 0:
            cpu_capacity = raw_cpu

    try:
        result = replay_candidates(
            out,
            gpu_policies=gpu_policies or (),
            cpu_policies=cpu_policies or (),
            gpu_capacity=gpu_capacity,
            cpu_capacity=cpu_capacity,
            incumbent_gpu=cfg.get("gpu_policy", "gpu_lru"),
            incumbent_cpu=cfg.get("policy", "gpu_only"),
            seed=cfg.get("seed", 0) if isinstance(cfg.get("seed"), int) and not isinstance(cfg.get("seed"), bool) else 0,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"run_id": run_id, **result}


@app.post("/api/v1/runs/{run_id}/analyze", tags=["Integration contracts"])
def reanalyze(run_id: str, profile: MonitoringProfile | None = None):
    from tools.run_experiment import analyze
    try:
        out = jobs.resolve(run_id)
        with jobs.lock:
            manifest = json.loads((out / "manifest.json").read_text())
            if not isinstance(manifest, dict) or not isinstance(manifest.get("config"), dict):
                raise ValueError("Invalid experiment manifest")
            if manifest.get("status") == "running":
                raise HTTPException(409, "Stop or finish the experiment before offline analysis")
            if out in _analyzing:
                raise HTTPException(409, "Analysis already running for this experiment")
            _analyzing.add(out)
        try:
            return analyze(out, profile.model_dump() if profile is not None else None)
        finally:
            with jobs.lock:
                _analyzing.discard(out)
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, f"Invalid experiment data: {exc}") from exc
    except OSError as exc:
        raise HTTPException(404, "Experiment data not found") from exc


@app.get("/api/v1/snapshot")
def get_snapshot():
    _, sample = monitor.latest()
    if sample is None:
        raise HTTPException(503, "Waiting for the first real sample")
    return sample


@app.get("/api/v1/history")
def get_history(compact: bool = False):
    samples = monitor.get_history(compact=compact)
    return {"samples": compact_samples(samples) if compact else samples, "interval_ms": int(monitor.interval * 1000)}


@app.post("/api/v1/kv-capacity")
def kv_capacity(config: dict):
    from tools.kv_capacity import check_capacity
    try:
        cfg = validate_config(config, check_paths=False)
        cfg["workload_path"] = str((STATIC.parents[1] / cfg["workload_path"]).resolve())
        jobs.validate_paths(cfg)
        return check_capacity(validate_config(cfg)) or {}
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


def _detect_c_compiler() -> str | None:
    return shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def _require_c_compiler_for_batch_invariant(cfg) -> None:
    if not isinstance(cfg, dict) or not cfg.get("batch_invariant"):
        return
    if os.environ.get("TRACEKV_SKIP_C_COMPILER_CHECK") in ("1", "true", "TRUE"):
        return
    if _detect_c_compiler() is None:
        raise ValueError(
            "当前系统未检测到 C 编译器（gcc/cc/clang），无法启用 batch_invariant"
            "（Triton JIT 编译依赖 C 编译器）；请先安装 gcc 或关闭 batch_invariant。"
        )


@app.get("/api/v1/environment")
def environment():
    root = Path(__file__).resolve().parents[1]
    model_roots = jobs.model_roots()
    models = jobs.models(model_roots)
    primary_root = str(model_roots[0]) if model_roots else "/opt/tracekv/models"
    c_compiler = _detect_c_compiler()
    return {
        "platform": os.uname().sysname if hasattr(os, "uname") else os.name,
        "models": models,
        "model_root": primary_root,
        "model_roots": [str(r) for r in model_roots],
        "model_root_hint": None if models else f"未在 {primary_root} 检测到包含 config.json 的模型目录或 GGUF 文件；可设置 TRACEKV_MODEL_ROOT 或放入本地 models/ 目录。",
        "workloads": [str(p.relative_to(root)) for p in sorted((root / "workloads").glob("*.jsonl"))],
        "metrics_url": os.environ.get("TRACEKV_VLLM_METRICS_URL", "http://127.0.0.1:8000/metrics"),
        "c_compiler": c_compiler,
        "c_compiler_available": bool(c_compiler),
        "limitations": ["eBPF 自动采集取决于本机 bpftrace 与权限；能力检查不代表探针已挂载", "整卡 GPU / 整机内存指标", "单进程单实验运行"],
    }


@app.get("/api/v1/monitor/overview")
def monitor_overview():
    return overview(jobs.list(), comparisons.list(), list_tasks(jobs.root))


def _live_progress_fields(active_run: dict, active_comp: dict, active_opt: dict) -> dict:
    """Additive SSE heartbeat fields: numeric progress plus request / round counters."""
    from app.decisions import _finite_number, comparison_progress, optimization_progress, run_progress

    fields = {
        "progress_pct": None,
        "progress_mode": None,
        "active_node": None,
        "recorded_requests": None,
        "planned_requests": None,
        "round": None,
        "max_rounds": None,
        "last_round_outcome": None,
        "active_run_reused_server": None,
        "active_run_timing": None,
    }
    try:
        if active_run.get("run_id"):
            reused = active_run.get("reused_server")
            fields["active_run_reused_server"] = bool(reused) if reused is not None else None
            fields["active_run_timing"] = {
                "server_startup_seconds": _finite_number(active_run.get("server_startup_seconds")),
                "policy_switch_seconds": _finite_number(active_run.get("policy_switch_seconds")),
                "warmup_seconds": _finite_number(active_run.get("warmup_seconds")),
                "measurement_seconds": _finite_number(active_run.get("measurement_seconds")),
                "analysis_seconds": _finite_number(active_run.get("analysis_seconds")),
            }
        if active_opt.get("optimization_id"):
            state = optimization_status(history_path(jobs.root, active_opt["optimization_id"]), listing=True)
            sub = active_run if active_run and not active_run.get("comparison_id") else None
            prog = optimization_progress(state, sub)
            fields.update(round=prog["current_round"], max_rounds=prog["max_rounds"],
                          last_round_outcome=prog["last_outcome"])
        elif active_comp.get("comparison_id"):
            manifest = active_comp if "members" in active_comp else metadata(
                comparisons.resolve(active_comp["comparison_id"]) / "manifest.json")
            member_runs = {active_run["run_id"]: active_run} if active_run.get("run_id") else {}
            prog = comparison_progress(manifest, member_runs)
            fields.update(round=prog["finished_members"], max_rounds=prog["total_members"])
        elif active_run.get("run_id"):
            prog = dict(run_progress(active_run), mode="single")
        else:
            return fields
        fields.update(
            progress_pct=prog["pct"],
            progress_mode=prog.get("mode"),
            active_node=prog.get("active_node"),
            recorded_requests=prog.get("recorded_requests"),
            planned_requests=prog.get("planned_requests"),
        )
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return fields


@app.get("/api/v1/events/stream")
async def stream_events(
    request: Request,
    dashboard: bool = False,
    interval_ms: int = Query(1500, ge=300, le=10000),
    max_events: int | None = Query(None, ge=1, le=200),
):
    def heartbeat():
        count, latest = monitor.latest()
        runs, comps, opts = jobs.list(), comparisons.list(), list_tasks(jobs.root)
        active_run = next((r for r in runs if r.get("status") == "running"), {})
        active_comp = next((c for c in comps if c.get("status") == "running"), {})
        active_opt = next((o for o in opts if o.get("status") == "running"), {})
        payload = {
            "type": "heartbeat",
            "sample_count": count,
            "latest_sample": latest,
            "active_run_id": active_run.get("run_id"),
            "active_run_phase": active_run.get("phase"),
            "active_comparison_id": active_comp.get("comparison_id"),
            "active_optimization_id": active_opt.get("optimization_id"),
        }
        payload.update(_live_progress_fields(active_run, active_comp, active_opt))
        if dashboard:
            payload["overview"] = overview(runs, comps, opts)
        return payload

    async def event_gen():
        sent = 0
        deadline = time.monotonic() + SSE_MAX_DURATION_S if max_events is None else None
        interval_s = interval_ms / 1000.0
        while not (max_events is None and _shutting_down.is_set()):
            if deadline is not None and time.monotonic() >= deadline:
                break
            if await request.is_disconnected():
                break
            payload = await asyncio.to_thread(heartbeat)
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            sent += 1
            if max_events is not None and sent >= max_events:
                break
            next_tick = time.monotonic() + interval_s
            if deadline is not None and next_tick >= deadline:
                break
            while True:
                remaining = next_tick - time.monotonic()
                if remaining <= 0:
                    break
                if (max_events is None and _shutting_down.is_set()) or await request.is_disconnected():
                    return
                await asyncio.sleep(min(0.25, remaining))

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/v1/policy/evaluate")
def evaluate_policy(snapshot: dict):
    try:
        return recommend_policy(snapshot)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/v1/optimizations")
def list_optimizations():
    return {"optimizations": list_tasks(jobs.root)}


@app.get("/api/v1/optimizations/{task}")
def get_optimization(task: str):
    try:
        return optimization_status(history_path(jobs.root, task))
    except (OSError, ValueError) as exc:
        raise HTTPException(404, str(exc)) from exc


def _artifact_response(path: Path, filename: str, download: bool = False) -> FileResponse:
    name = Path(filename).name
    is_html = name == "report.html"
    media_type = "text/html; charset=utf-8" if is_html else "text/plain; charset=utf-8"
    if is_html and not download:
        return FileResponse(path, media_type=media_type)
    return FileResponse(path, filename=name, media_type=media_type)


@app.get("/api/v1/optimizations/{task}/report-view")
def optimization_report_view(task: str):
    from app.decisions import build_optimization_report_view
    try:
        # The report already resolves the active member by run_id from history.
        view = build_optimization_report_view(jobs.root, task)
        if view is None:
            raise FileNotFoundError("history.json")
        return view
    except (OSError, ValueError) as exc:
        raise HTTPException(404, "Optimization report view not found") from exc


@app.get("/api/v1/optimizations/{task}/files/{filename}")
def optimization_file(task: str, filename: str, download: bool = Query(False)):
    if filename not in ("history.json", "report.md", "report.html"):
        raise HTTPException(404, "Unknown artifact")
    try:
        folder = history_path(jobs.root, task).parent
        path = folder / filename
        if not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():
            raise FileNotFoundError(filename)
        return _artifact_response(path, filename, download=download)
    except (ValueError, OSError) as exc:
        raise HTTPException(404, "Artifact not found") from exc


def schedule_optimization(config, options=None, task=None):
    global active_optimizer
    current_jobs = jobs
    current_jobs.validate_paths(config)
    with current_jobs.lock:
        if (current_jobs.reservation
                or (current_jobs.process is not None and current_jobs.process.poll() is None)
                or any(run["status"] == "running" for run in current_jobs.list())):
            raise RuntimeError("An experiment or comparison is already running")
        reservation = [task or "optimization"]

        def _release_reservation():
            with current_jobs.lock:
                if current_jobs.reservation == reservation[0]:
                    current_jobs.reservation = None

        controller = Controller(current_jobs.root, on_finish=_release_reservation)
        current_jobs.reservation = reservation[0]
        try:
            if task:
                path = controller.resume(task, background=True)
            else:
                path = controller.start(config, options, background=True)
            opt_id = path.parent.name
            reservation[0] = opt_id
            current_jobs.reservation = opt_id
            active_optimizer = controller
        except BaseException:
            if current_jobs.reservation == reservation[0]:
                current_jobs.reservation = None
            raise
        return {"optimization_id": opt_id, "status": optimization_status(path)["status"]}


@app.post("/api/v1/optimizations", status_code=202)
def start_optimization(config: dict, options: Options | None = None):
    try:
        cfg = validate_config(config, check_paths=False)
        _require_c_compiler_for_batch_invariant(cfg)
        jobs.validate_paths(cfg)
        return schedule_optimization(validate_config(cfg), options or Options())
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/v1/optimizations/{task}/{action}", status_code=202)
def control_optimization(task: str, action: str):
    try:
        if action == "resume":
            state = get_optimization(task)
            if state["status"] not in ("paused", "interrupted", "failed"):
                raise HTTPException(409, "Only paused, failed or interrupted tasks can resume")
            if not isinstance(state.get("best_config"), dict):
                raise ValueError("Missing optimizer configuration")
            _require_c_compiler_for_batch_invariant(state["best_config"])
            return schedule_optimization(validate_config(state["best_config"]), task=state["optimization_id"])
        return control(jobs.root, task, action)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/v1/comparisons")
def list_comparisons(optimization_id: str | None = None):
    return {"comparisons":comparisons.list(optimization_id)}


@app.post("/api/v1/comparisons",status_code=202)
def start_comparison(config: dict):
    try:
        if isinstance(config, dict):
            _require_c_compiler_for_batch_invariant(config.get("base_config"))
        return comparisons.start(config)
    except RuntimeError as exc:
        raise HTTPException(409,str(exc)) from exc
    except (ValueError,OSError,TypeError) as exc:
        raise HTTPException(422,str(exc)) from exc


@app.get("/api/v1/comparisons/{comparison_id}")
def get_comparison(comparison_id: str):
    try:
        return comparisons.get(comparison_id)
    except (ValueError,OSError) as exc:
        raise HTTPException(404,"Comparison not found") from exc


@app.get("/api/v1/comparisons/{comparison_id}/decisions/{profile}")
def get_decision(comparison_id: str, profile: TraceProfile):
    try:
        return comparisons.decision(comparison_id, profile)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(404, "Decision not found") from exc


@app.put("/api/v1/comparisons/{comparison_id}/decisions/{profile}")
def record_decision(comparison_id: str, profile: TraceProfile, decision: DecisionInput):
    try:
        return comparisons.decision(comparison_id, profile, decision)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Comparison or member run not found") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/v1/comparisons/{comparison_id}/stop",status_code=202)
def stop_comparison(comparison_id: str):
    try:
        return comparisons.stop(comparison_id)
    except ValueError as exc:
        raise HTTPException(409,str(exc)) from exc


@app.get("/api/v1/comparisons/{comparison_id}/decision")
def comparison_decision(comparison_id: str):
    from app.decisions import load_comparison_decision_record
    try:
        folder = comparisons.resolve(comparison_id)
        record = load_comparison_decision_record(folder)
        if record is None:
            raise FileNotFoundError("decision_record.json")
        return record
    except (ValueError, OSError) as exc:
        raise HTTPException(404, "Decision record not found") from exc


@app.get("/api/v1/comparisons/{comparison_id}/report-view")
def comparison_report_view(comparison_id: str):
    from app.decisions import build_comparison_report_view
    try:
        folder = comparisons.resolve(comparison_id)
        view = build_comparison_report_view(folder, results_root=jobs.root)
        if view is None:
            raise FileNotFoundError("summary.json")
        return view
    except (ValueError, OSError) as exc:
        raise HTTPException(404, "Comparison report view not found") from exc


@app.get("/api/v1/comparisons/{comparison_id}/files/{filename}")
def comparison_file(comparison_id: str, filename: str, download: bool = Query(False)):
    if filename not in ("manifest.json","summary.json","report.md","report.html","decision_record.json"):
        raise HTTPException(404,"Unknown artifact")
    try:
        path=comparisons.resolve(comparison_id)/filename
        if not path.is_file():
            raise FileNotFoundError(filename)
        return _artifact_response(path, filename, download=download)
    except (ValueError,OSError) as exc:
        raise HTTPException(404,"Artifact not found") from exc


@app.get("/api/v1/runs")
def list_runs():
    return {"runs": jobs.list()}


@app.post("/api/v1/runs", status_code=202)
def start_run(config: dict):
    try:
        from app.recommendations import resolve
        config = dict(config)
        _require_c_compiler_for_batch_invariant(config)
        recommendation_id = config.pop("recommendation_id",None)
        recommendation = resolve(jobs,recommendation_id,config) if recommendation_id else None
        return jobs.start(config,recommendation=recommendation)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/v1/runs/{run_id}/stop", status_code=202)
def stop_run(run_id: str):
    try:
        return jobs.stop(run_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/v1/runs/{run_id}")
def get_run(run_id: str):
    from app.decisions import load_run_decision_record
    try:
        out = jobs.resolve(run_id)
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if isinstance(manifest, dict) and manifest.get("status") == "running":
            from app.runtime import alive as _alive
            owned = jobs.active_id == out.name and jobs.process is not None and jobs.process.poll() is None
            if not owned and not _alive(manifest.get("runner_identity")):
                manifest["status"] = "orphaned"
        result = {"manifest": manifest, "artifacts": [name for name in sorted(ARTIFACTS) if (out / name).is_file()]}
        for key, filename in (("analysis", "analysis.json"), ("summary", "request_summary.json"), ("diagnosis", "bottleneck_diagnosis.json")):
            if (out / filename).is_file():
                result[key] = json.loads((out / filename).read_text(encoding="utf-8"))
        decision_record = load_run_decision_record(
            out,
            manifest=manifest,
            analysis=result.get("analysis"),
            summary=result.get("summary"),
            diagnosis=result.get("diagnosis"),
        )
        if decision_record is not None:
            result["decision_record"] = decision_record
        result["telemetry"] = integrations.summarize(out)
        has_external = any(s["batch_count"] for s in result["telemetry"]["sources"].values())
        analysis_obj = result.get("analysis")
        result["report_outdated"] = has_external and (
            analysis_obj.get("telemetry_revision") if isinstance(analysis_obj, dict) else None
        ) != result["telemetry"]["revision"]
        return result
    except (ValueError, OSError) as exc:
        raise HTTPException(404, "Experiment not found") from exc


@app.get("/api/v1/runs/{run_id}/decision")
def run_decision(run_id: str):
    from app.decisions import load_run_decision_record
    try:
        out = jobs.resolve(run_id)
        record = load_run_decision_record(out)
        if record is None:
            raise FileNotFoundError("decision_record.json")
        return record
    except (ValueError, OSError) as exc:
        raise HTTPException(404, "Decision record not found") from exc


@app.get("/api/v1/runs/{run_id}/report-view")
def run_report_view(
    run_id: str,
    compare_to: str | None = Query(None),
    baseline_run_id: str | None = Query(None),
):
    from app.decisions import build_run_report_view, find_previous_completed_run
    try:
        out = jobs.resolve(run_id)
        baseline_out = None
        if baseline_run_id:
            baseline_out = jobs.resolve(baseline_run_id)
        elif compare_to == "prev":
            baseline_out = find_previous_completed_run(jobs.root, run_id)
        view = build_run_report_view(out, baseline_folder=baseline_out)
        if view is None:
            raise FileNotFoundError("manifest.json")
        return view
    except (ValueError, OSError) as exc:
        raise HTTPException(404, "Report view not found") from exc


@app.get("/api/v1/runs/{run_id}/timeline")
def run_timeline(run_id: str, start: str | None = None, end: str | None = None,
                 limit: int = Query(500,ge=1,le=2000), cursor: int | None = Query(None,ge=0)):
    from app.timeline import build
    try:
        return build(jobs.resolve(run_id),start,end,limit,cursor)
    except FileNotFoundError as exc:
        raise HTTPException(404,"Experiment not found") from exc
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


@app.get("/api/v1/runs/{run_id}/history")
def run_history(run_id: str, compact: bool = False):
    try:
        out = jobs.resolve(run_id)
        manifest = metadata(out / "manifest.json")
        config = manifest.get("config") if isinstance(manifest, dict) else None
        if (not isinstance(config, dict) or type(config.get("sample_interval_ms")) is not int
                or config["sample_interval_ms"] <= 0 or not isinstance(manifest.get("status"), str)):
            raise ValueError("Missing or invalid manifest config, sample interval or status")
        rows = recent_snapshots(out / "snapshots.jsonl")
        if compact:
            rows = compact_samples(rows)
        return {"run_id":run_id,"samples":rows,"interval_ms":manifest["config"]["sample_interval_ms"],
                "status":manifest["status"],"source_status":manifest.get("sources",{})}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(404, "Experiment not found") from exc


@app.get("/api/v1/runs/{run_id}/snapshot")
def run_snapshot(run_id: str):
    rows = run_history(run_id)["samples"]
    if not rows:
        raise HTTPException(503,"This experiment has no sampled observations; inspect trace profile and source status")
    return rows[-1]


@app.get("/api/v1/runs/{run_id}/files/{filename:path}")
def get_artifact(run_id: str, filename: str, download: bool = Query(False)):
    if filename not in ARTIFACTS:
        raise HTTPException(404, "Unknown artifact")
    try:
        folder = jobs.resolve(run_id)
        path = folder / filename
        if not path.resolve().is_relative_to(folder) or not path.is_file():
            raise FileNotFoundError(filename)
        return _artifact_response(path, filename, download=download)
    except (ValueError, OSError) as exc:
        raise HTTPException(404, "Artifact not found") from exc


app.mount("/static", StaticFiles(directory=STATIC), name="static")
