def measure(raw, prompt, answer, rates):
    i = raw.get("input_tokens", raw.get("prompt_tokens"))
    o = raw.get("output_tokens", raw.get("completion_tokens"))
    estimated = i is None or o is None
    if i is None:
        i = (len(prompt.encode()) + 2) // 3
    if o is None:
        o = (len(answer.encode()) + 2) // 3
    cached = min(
        i,
        raw.get("prompt_cache_hit_tokens")
        or (
            raw.get("input_tokens_details") or raw.get("prompt_tokens_details") or {}
        ).get("cached_tokens", 0),
    )
    reasoning = (
        raw.get("output_tokens_details") or raw.get("completion_tokens_details") or {}
    ).get("reasoning_tokens", 0)
    cost = ((i - cached) * rates[0] + cached * rates[1] + o * rates[2]) / 1e6
    return dict(
        input=i,
        output=o,
        cached=cached,
        reasoning=reasoning,
        tokens=raw.get("total_tokens") or i + o,
        cost=cost,
        estimated=estimated,
    )


def reserve(e, t, amount, cost):
    cfg = e.config
    for key, n, cap, total in [
        ("tokens", amount, "budget", "project_tokens"),
        ("cost", cost, "dollars", "project_dollars"),
    ]:
        current = sum(x[key] for x in e.s.tasks.values()) + sum(
            v[key] for v in e.holds.values()
        )
        if current + n > cfg[total] or t[key] + n > t[cap]:
            raise OverflowError
        if current + n >= cfg[total] * 0.8 or t[key] + n >= t[cap] * 0.8:
            e.s.log(t, "system", "warning", f"Approaching {key} limit")
    e.holds[t["id"]] = dict(tokens=amount, cost=cost)
