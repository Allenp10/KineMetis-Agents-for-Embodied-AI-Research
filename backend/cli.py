"""Operator CLI. All writes go to the running loopback controller."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

from . import campaign, world_study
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
    run.add_argument(
        "--protocol",
        choices=["grid", "reach", "world_study", "world_campaign"],
        default="grid",
    )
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
    run.add_argument("--seed", type=int, help="The seed, or a campaign's first one")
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
        action="store_true",
        help="Enable a bounded evidence challenge on GridWorld",
    )
    run.add_argument("--rollouts", type=int, help="MuJoCo reaches, 216 to 408")
    world_options(run)
    run.add_argument(
        "--seeds",
        type=int,
        nargs=3,
        help="Three training seeds for a world model study",
    )
    research.add_parser("status").add_argument("task_id")

    mcp = groups.add_parser("mcp").add_subparsers(dest="action", required=True)
    for action in ("serve", "list", "call", "config"):
        sub = mcp.add_parser(action)
        sub.add_argument(
            "--role", choices=["engineer", "supervisor"], default="supervisor"
        )
        sub.add_argument(
            "--allow-study",
            choices=["grid", "reach", "world_study", "world_campaign"],
            help="Enable a single study or campaign for the engineer",
        )
        world_options(sub)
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
                    "run_study",
                ],
            )
            sub.add_argument("--task-id")
    return root


def world_options(sub):
    sub.add_argument(
        "--data",
        choices=["table_center", "practice", "practice_random"],
        help="Recordings for a world model study. Practice data is made up and needs no GPU.",
    )
    sub.add_argument(
        "--compare",
        choices=["actions", "encoder", "history", "updates", "recordings"],
        help="The one setting that differs between the two versions. Default: real or shuffled actions.",
    )
    sub.add_argument(
        "--candidate", help="What the new version uses, for example dinov2"
    )
    sub.add_argument(
        "--encoder",
        help="vjepa2 or dinov2. The agents choose every setting that you leave out.",
    )
    sub.add_argument("--history", type=int, help="Past frames the model sees, 1 to 5")
    sub.add_argument(
        "--updates", type=int, help="Most training updates per model, 100 to 4000"
    )
    sub.add_argument("--recordings", type=int, help="Training recordings, 4 or more")
    sub.add_argument(
        "--gpu-minutes", type=int, help="GPU limit for a world model study or campaign"
    )
    sub.add_argument(
        "--allow-gpu",
        action="store_true",
        help="Explicitly authorize the GPU limit",
    )
    sub.add_argument(
        "--tries",
        type=int,
        help="Campaign only. How often to try, 1 to 20, before the best try is repeated",
    )
    sub.add_argument(
        "--confirm",
        metavar="TASK_ID",
        help="Campaign only. Repeat this finished study instead of searching",
    )


def world_choice(args, protocol):
    """The given options of a study or campaign. GPU time needs its limit and its approval."""
    if args.allow_gpu != bool(args.gpu_minutes):
        raise ValueError
    given = {k: getattr(args, k) for k in world_study.Request.model_fields if k in args}
    given = {k: v for k, v in given.items() if v is not None and v is not False}
    own = {"tries": args.tries, "study": args.confirm, "seed": vars(args).get("seed")}
    own = {k: v for k, v in own.items() if v is not None}
    if protocol == campaign.STUDY:
        idea = {k: given.pop(k) for k in world_study.Idea.model_fields if k in given}
        if "seeds" in given or ("data" in given) == ("study" in own):
            raise ValueError
        if args.confirm:
            task_id(args.confirm)
        return given | own | ({"ideas": [idea]} if idea else {})
    if args.tries is not None or args.confirm:
        raise ValueError
    if given and "data" not in given:
        raise ValueError
    return given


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
        chosen = world_choice(args, args.allow_study)
        field = "campaign" if args.allow_study == campaign.STUDY else "study"
        if chosen and not args.allow_study:
            raise ValueError
        grant = None
        if args.allow_study:
            grant = Grant(
                grant_id=args.grant_id,
                protocol=args.allow_study,
                **{field: chosen or None},
            )
        if action == "config":
            return {
                "mcpServers": {
                    "kinemetis-" + args.role: mcp_gateway.launch_config(args, grant)
                }
            }
        if action == "serve":
            return await mcp_gateway.serve(request, args.role, grant)
        return await mcp_gateway.client(args, grant)
    if args.group == "research":
        if action == "status":
            return await request("GET", "/api/gateway/tasks/" + task_id(args.task_id))
        chosen = world_choice(args, args.protocol)
        if args.protocol in (world_study.STUDY, campaign.STUDY):
            single = args.protocol == world_study.STUDY
            others = ("configured", "allow_paid", "budget_usd", "negotiate", "rates")
            others += ("panel", "replicate", "tokens", "rollouts")
            if any(getattr(args, k) not in (None, False, 0) for k in others):
                raise ValueError
            if single and (not args.data or args.seed is not None):
                raise ValueError
            path = "/api/world-model/" + ("studies" if single else "campaigns")
            return summary(await request("POST", path, chosen))
        if chosen:
            raise ValueError
        if args.protocol == "reach":
            if (
                args.configured
                or args.allow_paid
                or args.budget_usd
                or args.negotiate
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


def reason(response):
    """The controller's own explanation, if it sent a short one."""
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return []
    return [detail] if isinstance(detail, str) and len(detail) <= 300 else []


def main():
    args = parser().parse_args()
    try:
        output = asyncio.run(execute(args))
        if output is not None:
            print(json.dumps(output, indent=2, allow_nan=False))
    except (KeyboardInterrupt, BrokenPipeError):
        return 130
    except Exception as error:
        if isinstance(error, httpx.HTTPStatusError):
            print(
                f"Controller declined the request (HTTP {error.response.status_code}).",
                *reason(error.response),
                file=sys.stderr,
            )
        elif isinstance(error, httpx.ConnectError):
            print(
                f"KineMetis is not running on port {args.port}, so nothing was read or started. Start it with Launch KineMetis.cmd, then try again.",
                file=sys.stderr,
            )
        elif isinstance(error, FileNotFoundError):
            print(
                "No KineMetis data was found in that folder. Start the controller or select its --data-dir.",
                file=sys.stderr,
            )
        elif isinstance(error, ValueError):
            print(
                "Check limits and arguments. Paid rounds require --configured --allow-paid and a positive --budget-usd. World model studies require --data, campaigns require --data or --confirm, and GPU time requires --gpu-minutes with --allow-gpu.",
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
