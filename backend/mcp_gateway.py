"""Local stdio MCP tools. The launch arguments are the operator's authority."""

import sys
from datetime import timedelta

import httpx
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import Field

from . import campaign, world_study
from .gateway import Grant
from .messages import Strict
from .settings import ROOT


class Empty(Strict):
    pass


class TaskId(Strict):
    task_id: str = Field(pattern=r"^[a-f0-9]{12}$")


def build_server(request, role="supervisor", grant: Grant | None = None):
    if role not in ("supervisor", "engineer") or (grant and role != "engineer"):
        raise ValueError("Invalid tool permissions")
    server = Server("kinemetis", version="0.1.0")
    allowed = {
        "budget_status": (
            Empty,
            "Read project, UTC day and agent spending limits and reservations.",
        ),
        "compute_status": (
            Empty,
            "Read active wall time, GPU slot time and interrupted spans.",
        ),
        "list_tasks": (
            Empty,
            "Read the latest 25 task IDs, states and numeric study results.",
        ),
        "task_status": (TaskId, "Read one task state and its available study metrics."),
    }
    if grant and grant.study:
        plan = world_study.preview(grant.study)
        allowed["run_study"] = (
            Empty,
            f"Submit one preauthorized world model study on {grant.study.data}, using at most {grant.study.gpu_minutes} GPU minutes. {plan['question']} It then runs by itself. Follow it with task_status. Never retry an uncertain submission.",
        )
    elif grant and grant.campaign:
        plan = grant.campaign
        allowed["run_study"] = (
            Empty,
            f"Submit one preauthorized campaign, using at most {plan.gpu_minutes} GPU minutes. {campaign.told(plan)} It then runs by itself. Follow it with task_status. Never retry an uncertain submission.",
        )
    elif grant:
        allowed["run_study"] = (
            Empty,
            f"Submit one preauthorized offline {grant.protocol} simulation with fixed defaults. Never retry an uncertain submission.",
        )

    @server.list_tools()
    async def list_tools():
        return [
            types.Tool(
                name=name,
                description=description,
                inputSchema=schema.model_json_schema(),
                annotations=types.ToolAnnotations(
                    readOnlyHint=name != "run_study",
                    destructiveHint=False,
                    openWorldHint=False,
                ),
            )
            for name, (schema, description) in allowed.items()
        ]

    # Validate here so the SDK never echoes rejected payloads into errors.
    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        text = "Tool unavailable, denied or invalid. Inspect task history before any new submission."
        try:
            spec = allowed[name][0].model_validate(arguments, strict=True)
            if name == "budget_status":
                return await request("GET", "/api/budget")
            if name == "compute_status":
                return await request("GET", "/api/budget/compute")
            if name == "list_tasks":
                return await request("GET", "/api/gateway/tasks")
            if name == "task_status":
                return await request("GET", "/api/gateway/tasks/" + spec.task_id)
            if name == "run_study" and grant and role == "engineer":
                return await request("POST", "/api/gateway/studies", grant.model_dump())
        except (httpx.ConnectError, FileNotFoundError):
            text = "KineMetis is not running, so nothing was read or started. Ask the operator to start it, then try again."
        except Exception:
            pass
        return types.CallToolResult(
            isError=True,
            content=[types.TextContent(type="text", text=text)],
        )

    return server


async def serve(request, role, grant):
    server = build_server(request, role, grant)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def launch_config(args, grant):
    cmd = [
        "-I",
        str(ROOT / "scripts" / "kinemetis.py"),
        "--port",
        str(args.port),
        "--data-dir",
        str(args.data_dir.resolve()),
        "mcp",
        "serve",
        "--role",
        args.role,
    ]
    if grant:
        cmd.extend(["--allow-study", grant.protocol, "--grant-id", grant.grant_id])
        chosen = grant.study or grant.campaign
        chosen = chosen.model_dump(exclude_unset=True) if chosen else {}
        if grant.campaign:
            # The command line names one idea by its settings, and a finished study by --confirm.
            (idea,) = chosen.pop("ideas", [{}])
            chosen |= idea
            if "study" in chosen:
                chosen["confirm"] = chosen.pop("study")
        for key, value in chosen.items():
            cmd.append("--" + key.replace("_", "-"))
            if value is not True:
                cmd.append(str(value))
    return {"command": sys.executable, "args": cmd}


async def client(args, grant):
    """The built-in client can only launch the bundled gateway."""
    parameters = StdioServerParameters(**launch_config(args, grant))
    async with (
        stdio_client(parameters) as streams,
        ClientSession(*streams, read_timeout_seconds=timedelta(seconds=20)) as session,
    ):
        await session.initialize()
        if args.action == "list":
            return {
                "tools": [
                    t.model_dump(exclude_none=True, mode="json")
                    for t in (await session.list_tools()).tools
                ]
            }
        data = {"task_id": args.task_id} if args.task_id else {}
        result = await session.call_tool(args.tool, data)
        if result.isError:
            raise ValueError("MCP call declined")
        return result.structuredContent
