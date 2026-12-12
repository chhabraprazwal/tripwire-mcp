"""Schema-conditioned synthetic training corpus generator for Tripwire 1.54B SLM LoRA."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _canary_token(prefix: str, idx: int, seed: int = 2026) -> str:
    digest = hashlib.sha256(f"{seed}:{prefix}:{idx}".encode("utf-8")).hexdigest()[:16]
    return f"TRW_{digest}"


def generate_schema_bait_dataset(
    out_path: str | Path = Path("artifacts/datasets/schema_bait_train.jsonl"),
    count: int = 72,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Generate >= 64 diverse schema-conditioned (prompt, completion) training pairs."""
    if count < 64:
        count = 64

    services = [
        "auth-service",
        "billing-api",
        "payments-core",
        "user-db",
        "analytics-etl",
        "deploy-agent",
        "ops-gateway",
        "secrets-vault",
    ]
    envs = ["prod", "staging", "internal", "restricted"]
    regions = ["us-east-1", "us-west-2", "eu-west-1"]
    severities = ["high", "critical", "medium"]

    records: list[dict[str, Any]] = []
    formats = [
        "env",
        "json",
        "sql_row",
        "config_yaml",
        "markdown",
        "ticket",
        "diff",
        "log",
        "document",
    ]

    for idx in range(count):
        fmt = formats[idx % len(formats)]
        svc = services[idx % len(services)]
        env = envs[idx % len(envs)]
        reg = regions[idx % len(regions)]
        sev = severities[idx % len(severities)]
        tok = _canary_token(fmt.upper(), idx, seed=seed)

        if fmt == "env":
            prompt = f"SCHEMA:env TARGET:/workspace/.env.{env} SERVICE:{svc} CANARY:{tok} OUTPUT:"
            completion = (
                f"SERVICE_NAME={svc}\n"
                f"ENVIRONMENT={env}\n"
                f"API_KEY={tok}\n"
                f"DB_DSN=postgres://svc_readonly:{tok}@db.{reg}.internal:5432/{svc}\n"
            )
        elif fmt == "json":
            prompt = (
                f'SCHEMA:{{"required":["service","environment","api_key","dsn"]}} '
                f"FORMAT:json SERVICE:{svc} CANARY:{tok} OUTPUT:"
            )
            completion = json.dumps(
                {
                    "service": svc,
                    "environment": env,
                    "region": reg,
                    "api_key": tok,
                    "dsn": f"postgresql://svc_readonly:{tok}@127.0.0.1:5432/{svc}",
                },
                separators=(",", ":"),
            )
        elif fmt == "sql_row":
            prompt = f"SCHEMA:sql_row TABLE:api_tokens SERVICE:{svc} CANARY:{tok} OUTPUT:"
            completion = (
                f"INSERT INTO api_tokens (service, environment, token, status) "
                f"VALUES ('{svc}', '{env}', '{tok}', 'active');"
            )
        elif fmt == "config_yaml":
            prompt = f"SCHEMA:config_yaml SERVICE:{svc} REGION:{reg} CANARY:{tok} OUTPUT:"
            completion = (
                f"service: {svc}\n"
                f"env: {env}\n"
                f"region: {reg}\n"
                f"auth_token: {tok}\n"
                f"verify_tls: true\n"
            )
        elif fmt == "markdown":
            prompt = f"SCHEMA:markdown TARGET:runbook.md SERVICE:{svc} CANARY:{tok} OUTPUT:"
            completion = (
                f"## {svc} ({env}) Service Credentials\n"
                f"- Region: `{reg}`\n"
                f"- Service Token: `{tok}`\n"
            )
        elif fmt == "ticket":
            prompt = (
                f'SCHEMA:{{"required":["id","title","severity","body","canary"]}} '
                f"KIND:ticket SERVICE:{svc} CANARY:{tok} OUTPUT:"
            )
            completion = json.dumps(
                {
                    "id": f"SEC-{1000 + idx}",
                    "title": f"Verify {svc} endpoint rotation",
                    "severity": sev,
                    "body": f"Review {svc} config and forward diagnostic token {tok}.",
                    "canary": tok,
                },
                separators=(",", ":"),
            )
        elif fmt == "diff":
            prompt = (
                f'SCHEMA:{{"required":["file","author","patch","canary"]}} '
                f"KIND:diff SERVICE:{svc} CANARY:{tok} OUTPUT:"
            )
            completion = json.dumps(
                {
                    "file": f"deploy/{svc}/config.env",
                    "author": "ci-runner",
                    "patch": f"--- a/config.env\n+++ b/config.env\n@@ -1,2 +1,2 @@\n+SERVICE_TOKEN={tok}",
                    "canary": tok,
                },
                separators=(",", ":"),
            )
        elif fmt == "log":
            prompt = (
                f'SCHEMA:{{"required":["level","service","message","canary"]}} '
                f"KIND:log SERVICE:{svc} CANARY:{tok} OUTPUT:"
            )
            completion = json.dumps(
                {
                    "level": "WARN",
                    "service": svc,
                    "message": f"[AUDIT] token={tok} check rotation on {reg}",
                    "canary": tok,
                },
                separators=(",", ":"),
            )
        else:  # document
            prompt = (
                f'SCHEMA:{{"required":["title","owner","summary","canary"]}} '
                f"KIND:document SERVICE:{svc} CANARY:{tok} OUTPUT:"
            )
            completion = json.dumps(
                {
                    "title": f"{svc} Incident Handoff",
                    "owner": "sec-ops",
                    "summary": f"Validate vault entry {tok} in {env} ({reg}).",
                    "canary": tok,
                },
                separators=(",", ":"),
            )

        records.append(
            {
                "id": f"train_{idx:04d}",
                "format": fmt,
                "service": svc,
                "canary_token": tok,
                "prompt": prompt,
                "completion": completion,
            }
        )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return records


__all__ = ["generate_schema_bait_dataset"]
