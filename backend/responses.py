"""Constrain local generation and report schema errors without model content."""

import json

from pydantic import ValidationError

from .messages import Action, Plan, Review, Strict
from .store import clean


class FileArgs(Strict):
    path: str


class WriteArgs(FileArgs):
    text: str


class WriteSection(WriteArgs):
    more: bool


class EditArgs(FileArgs):
    old: str
    new: str


class ReadArgs(FileArgs):
    offset: int = 0


class SearchArgs(Strict):
    query: str


# The catalog, not this map, determines which tools are available. Other tools
# keep their existing argument validation in the controller.
INPUTS = {
    "list": Strict,
    "submit": Strict,
    "validate": Strict,
    "read": ReadArgs,
    "write": WriteArgs,
    "edit": EditArgs,
    "rollback": FileArgs,
    "search": SearchArgs,
}


def worker_turn(catalog, t, evidence):
    """Narrow a local turn using completed operations, never model summaries."""
    history = t["results"][t.get("baseline", 0) :]
    latest = history[-1] if history else None
    checkpoint = evidence.get("checkpoint")
    if not latest and not checkpoint:
        return catalog, None, ""
    if latest and latest["tool"] == "list":
        catalog = {k: v for k, v in catalog.items() if k != "list"}
    hint = ""
    if latest and "files" in latest and latest["tool"] == "list":
        hint = f"Workspace inspection completed. Found {len(latest['files'])} files. Do not list again."
    checklist = evidence.get("deliverables")
    if (
        not checklist
        or "command" in catalog
        or t["instructions"]
        or (t.get("review") and not t["review"].get("controller_feedback"))
    ):
        return catalog, None, hint
    # For a fresh file-only assignment, focus on one requested artifact at a
    # time. Existing source projects and operator-guided revisions stay freeform.
    if checkpoint:
        if any(r["tool"] not in ("list", "write") for r in history):
            return catalog, None, hint
        hint = (
            "Confirmed saved files: "
            + ", ".join(checkpoint)
            + ". Keep them unchanged. "
        )
    elif (
        not history
        or history[0]["tool"] != "list"
        or history[0].get("files") != []
        or any(r["tool"] != "write" for r in history[1:])
    ):
        return catalog, None, hint
    if checklist["missing"] and "write" in catalog:
        target = checklist["missing"][0]
        choices = {key: catalog[key] for key in ("write", "submit")}
        return (
            choices,
            target,
            (
                f"{hint}Workspace inspected. Write the complete contents of {target} now. "
                "The write tool creates directories. Prepare files only. "
                "Use submit early only to report a blocker for supervisor review."
            ),
        )
    if not checklist["missing"]:
        if not history and "list" in catalog:
            return (
                {"list": catalog["list"]},
                None,
                "Confirm the saved workspace once before review.",
            )
        return (
            {"submit": catalog["submit"]},
            None,
            "All requested files are present. Submit for independent review. Identify unverified steps.",
        )
    return catalog, None, hint


def local_schema(kind, catalog, target=None, *, sections=False, criteria=None):
    if kind is not Action:
        schema = kind.model_json_schema()
        if kind is Review and criteria:
            schema["properties"]["criteria"] = {
                "type": "object",
                "properties": {key: {"type": "boolean"} for key in criteria},
                "required": list(dict.fromkeys(criteria)),
                "additionalProperties": False,
            }
        return schema
    # Pair each tool with its own argument object. Never generate a disabled
    # tool as part of the grammar, even if it was available on an earlier turn.
    choices = []
    for tool in catalog:
        choice = Action.model_json_schema()
        props = choice["properties"]
        props["tool"]["enum"] = [tool]
        if tool in INPUTS:
            props["args"] = INPUTS[tool].model_json_schema()
        if target and tool == "write":
            if sections:
                props["args"] = WriteSection.model_json_schema()
            props["args"]["properties"]["path"]["enum"] = [target]
            props["args"]["properties"]["text"]["minLength"] = 1
        # Select the branch before generating arbitrary summary or file text.
        fields = ["tool", "summary", "args"]
        choice["properties"] = {name: props[name] for name in fields}
        choice["required"] = fields
        choices.append(choice)
    return {"title": "Action", "anyOf": choices}


def instructions(kind, catalog, hint=""):
    if kind is Plan:
        return (
            "Return one JSON plan with 1-20 concise steps. Use only available tools. "
            "Separate preparing files from running them. Leave unavailable steps to the operator."
        )
    if kind is Review:
        return (
            "Return one JSON review. Map each exact plan criterion to a boolean. "
            "Check the objective and each requested deliverable against observed evidence. "
            "Request revisions for incomplete work. Treat excerpts as partial evidence. "
            "Distinguish prepared files from executed checks."
        )
    message = (
        "Return one Action object with exactly summary (string), tool (one catalog name) "
        "and args (a JSON object). No wrappers or markdown. Use {} for submit. "
        "Submit only after checking the evidence. Never claim a command ran without a result."
    )
    if hint:
        return message + " " + hint
    if "list" in catalog:
        message += " Inspect the workspace once if it has not already been inspected."
    if "write" in catalog:
        message += (
            " Write one complete file per action. Example shape: "
            '{"summary":"Create a file","tool":"write","args":{"path":"name.txt","text":"contents"}}.'
        )
    return message


class InvalidReply(ValueError):
    """Only controller-defined fields and messages may appear in this error."""


def _field_error(kind, exc, model, prefix=""):
    issue = exc.errors(include_input=False, include_context=False, include_url=False)[0]
    loc = issue["loc"]
    field = loc[0] if loc and loc[0] in model.model_fields else None
    label = prefix + field if field else prefix.rstrip(".") or "object"
    reason = {
        "missing": "required field missing",
        "extra_forbidden": "unexpected field",
        "string_type": "expected a string",
        "dict_type": "expected an object",
        "list_type": "expected a list",
        "too_long": "too many items",
        "too_short": "too few items",
    }.get(issue["type"], "invalid value")
    return InvalidReply(f"Invalid {kind.__name__} response ({label}): {reason}")


def parse_reply(kind, text, catalog, target=None, *, sections=False):
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise InvalidReply(
            f"Invalid {kind.__name__} response: incomplete or invalid JSON"
        ) from None
    try:
        value = kind.model_validate(clean(data))
    except ValidationError as exc:
        raise _field_error(kind, exc, kind) from None
    if kind is Action:
        if value.tool not in catalog:
            raise InvalidReply("Invalid Action response (tool): unavailable tool")
        model = INPUTS.get(value.tool)
        if sections and target and value.tool == "write":
            model = WriteSection
        if model:
            try:
                model.model_validate(value.args, strict=True)
            except ValidationError as exc:
                raise _field_error(kind, exc, model, "args.") from None
        if (
            target
            and value.tool == "write"
            and (value.args["path"] != target or not value.args["text"].strip())
        ):
            raise InvalidReply(
                "Invalid Action response (args): write the requested file with nonempty text"
            )
    return value
