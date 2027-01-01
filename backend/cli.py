"""Operator CLI. All writes go to the running loopback controller."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

from .gateway import Grant, summary
from .security import read_operator_token
from .settings import ROOT


def parser():
    root = argparse.ArgumentParser(prog="kinemetis", description=__doc__)
    root.add_argument("--port", type=int, default=8765)
    root.add_argument(
        "--data-dir", type=Path, default=Path(os.getenv("DATA_DIR", ROOT / ".data"))
    )
    groups = root.add_subparsers(dest="group", required=True)
    budgets = groups.add_parser("budget").add_subparsers(dest="action", required=True)
    status = budgets.add_parser("status")
    status.add_argument("--task")
    compute = budgets.add_parser(
        "compute", help="Active wall time and allocated GPU slot time"
    )
    compute.add_argument("--task")
    compute.add_argument("--limit", type=int, default=30)
    audit = budgets.add_parser("audit")
    audit.add_argument("--limit", type=int, default=30)
    update = budgets.add_parser("set")
    for scope in ("project", "daily"):
        update.add_argument(f"--{scope}-usd", type=float)
        update.add_argument(f"--{scope}-tokens", type=int)
    update.add_argument("--clear-daily", action="store_true")
    agent = budgets.add_parser("agent")
    agent.add_argument("role", choices=["engineer", "worker", "supervisor"])
    agent.add_argument("--clear", action="store_true")
    task = budgets.add_parser("task")
    task.add_argument("task_id")
    for sub in (task, agent):
        sub.add_argument("--usd", type=float)
        sub.add_argument("--tokens", type=int)

    research = groups.add_parser("research").add_subparsers(
        dest="action", required=True
    )
    run = research.add_parser(
        "run", help="Run a bounded simulation. Defaults to offline GridWorld."
    )
    run.add_argument("--protocol", choices=["grid", "reach", "world"], default="grid")
    run.add_argument("--budget-usd", type=float, default=0)
    run.add_argument("--tokens", type=int)
    run.add_argument(
        "--configured",
        action="store_true",
        help="Use the saved agent pair for GridWorld",
    )
    run.add_argument(
        "--allow-paid",
        action="store_true",
        help="Explicitly authorize a positive USD budget",
    )
    run.add_argument("--seed", type=int)
    run.add_argument(
        "--panel",
        action="store_true",
        help="Include the statistical audit and critical review",
    )
    run.add_argument(
        "--rates",
        type=float,
        nargs="+",
        help="Up to three additional GridWorld learning rates",
    )
    run.add_argument(
        "--replicate",
        action="store_true",
        help="Confirm the selected rate on fresh seeds",
    )
    run.add_argument(
        "--negotiate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Debate the evidence before publishing a GridWorld round. World studies always do",
    )
    run.add_argument("--rollouts", type=int, help="MuJoCo reaches, 216 to 408")
    run.add_argument(
        "--gpu",
        action="store_true",
        help="Approve one world model study on the GPU. Without it, world is a practice run on made-up data",
    )
    run.add_argument("--updates", type=int, help="World model training length")
    run.add_argument("--minutes", type=int, help="World model time limit")
    research.add_parser("status").add_argument("task_id")
    research.add_parser(
        "finding", help="Read a completed study's result and debate"
    ).add_argument("task_id")

    mcp = groups.add_parser("mcp").add_subparsers(dest="action", required=True)
    for action in ("serve", "list", "call", "config"):
        sub = mcp.add_parser(action)
        sub.add_argument(
            "--role", choices=["engineer", "supervisor"], default="supervisor"
        )
        sub.add_argument(
            "--allow-study",
            choices=["grid", "reach", "world-practice", "world"],
            help="Enable one study for the engineer. Choosing world approves one GPU study",
        )
        sub.add_argument(
            "--grant-id",
            help="Unique operator label, 8 to 64 letters, numbers, underscores or hyphens",
        )
        if action == "call":
            sub.add_argument(
                "tool",
                choices=[
                    "list_tasks",
                    "task_status",
                    "budget_status",
                    "compute_status",
                    "study_finding",
                    "run_study",
                ],
            )
            sub.add_argument("--task-id")
    return root


def limits(tokens, dollars, clear=False):
    values = {
        k: v for k, v in (("tokens", tokens), ("dollars", dollars)) if v is not None
    }
    if clear:
        if values:
            raise ValueError
        return dict(tokens=None, dollars=None)
    return values


def task_id(value):
    import re

    if not re.fullmatch(r"[a-f0-9]{12}", value):
        raise ValueError
    return value


async def dispatch(args, request):
    action = args.action
    if args.group == "mcp":
        from . import mcp_gateway

        if bool(args.allow_study) != bool(args.grant_id) or (
            args.allow_study and args.role != "engineer"
        ):
            raise ValueError
        grant = (
            Grant(grant_id=args.grant_id, protocol=args.allow_study)
            if args.allow_study
            else None
        )
        if action == "config":
            return {
                "mcpServers": {
                    "kinemetis-" + args.role: mcp_gateway.launch_config(args)
                }
            }
        if action == "serve":
            return await mcp_gateway.serve(request, args.role, grant)
        return await mcp_gateway.client(args)
    if args.group == "research":
        if action == "status":
            return await request("GET", "/api/gateway/tasks/" + task_id(args.task_id))
        if action == "finding":
            return await request(
                "GET", f"/api/gateway/tasks/{task_id(args.task_id)}/finding"
            )
        if args.protocol == "world":
            if (
                args.rates
                or args.panel
                or args.replicate
                or not args.negotiate
                or args.rollouts is not None
                or args.seed is not None
                or args.budget_usd < 0
                or args.allow_paid != (args.budget_usd > 0)
                or (args.allow_paid and not args.configured)
            ):
                raise ValueError
            body = dict(
                practice=not args.gpu,
                confirm=args.gpu,
                configured=args.configured,
                dollars=args.budget_usd,
            )
            for key, value in (
                ("updates", args.updates),
                ("minutes", args.minutes),
                ("budget", args.tokens),
            ):
                if value is not None:
                    body[key] = value
            return summary(await request("POST", "/api/world-studies", body))
        if args.gpu or args.updates is not None or args.minutes is not None:
            raise ValueError
        if args.protocol == "reach":
            if (
                args.configured
                or args.allow_paid
                or args.budget_usd
                or args.rates
                or args.panel
                or args.replicate
                or args.tokens is not None
            ):
                raise ValueError
            body = {
                k: v
                for k, v in (("budget", args.rollouts), ("seed", args.seed))
                if v is not None
            }
            return summary(await request("POST", "/api/reach-studies", body))
        if (
            args.rollouts is not None
            or args.budget_usd < 0
            or (args.allow_paid != (args.budget_usd > 0))
            or (args.allow_paid and not args.configured)
        ):
            raise ValueError
        body = dict(
            configured=args.configured,
            dollars=args.budget_usd,
            negotiate=args.negotiate,
            rates=args.rates or [],
            panel=args.panel,
            replicate=args.replicate,
        )
        if args.seed is not None:
            body["seeds"] = [args.seed]
        if args.tokens is not None:
            body["budget"] = args.tokens
        return summary(await request("POST", "/api/research", body))
    if action == "status":
        return await request(
            "GET",
            "/api/budget" + ("?task_id=" + task_id(args.task) if args.task else ""),
        )
    if action == "compute":
        query = f"?limit={args.limit}" + (
            "&task_id=" + task_id(args.task) if args.task else ""
        )
        return await request("GET", "/api/budget/compute" + query)
    if action == "audit":
        return await request("GET", f"/api/budget/audit?limit={args.limit}")
    if action == "task":
        return await request(
            "PATCH",
            "/api/budget/tasks/" + task_id(args.task_id),
            limits(args.tokens, args.usd),
        )
    if action == "agent":
        changes = {
            "worker" if args.role == "engineer" else args.role: limits(
                args.tokens, args.usd, args.clear
            )
        }
    else:
        changes = {
            "project": limits(args.project_tokens, args.project_usd),
            "daily": limits(args.daily_tokens, args.daily_usd, args.clear_daily),
        }
    changes = {k: v for k, v in changes.items() if v}
    if not changes:
        raise ValueError
    return await request("PATCH", "/api/budget", changes)


async def execute(args):
    if not 1 <= args.port <= 65535:
        raise ValueError
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{args.port}",
        trust_env=False,
        follow_redirects=False,
        timeout=15,
    ) as api:

        async def request(method, path, body=None):
            token = read_operator_token(args.data_dir)
            response = await api.request(
                method,
                path,
                headers={"Authorization": "Bearer " + token, "X-Control": "1"},
                json=body,
            )
            response.raise_for_status()
            return response.json()

        return await dispatch(args, request)


def main():
    args = parser().parse_args()
    try:
        output = asyncio.run(execute(args))
        if output is not None:
            print(json.dumps(output, indent=2, allow_nan=False))
    except (KeyboardInterrupt, BrokenPipeError):
        return 130
    except Exception as error:
        if type(error).__name__ == "Declined":
            print(error, file=sys.stderr)
        elif isinstance(error, httpx.ConnectError):
            print(
                f"The KineMetis controller is not running on port {args.port}. Start it, then try again.",
                file=sys.stderr,
            )
        elif isinstance(error, httpx.HTTPStatusError):
            print(
                f"Controller declined the request (HTTP {error.response.status_code}).",
                file=sys.stderr,
            )
        elif isinstance(error, FileNotFoundError):
            print("Start the controller or select its --data-dir.", file=sys.stderr)
        elif isinstance(error, ValueError):
            print(
                "Check limits and arguments. Paid rounds require --configured --allow-paid and a positive --budget-usd.",
                file=sys.stderr,
            )
        else:
            print(
                "Request unavailable. Check the controller, permissions and task history before retrying.",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
