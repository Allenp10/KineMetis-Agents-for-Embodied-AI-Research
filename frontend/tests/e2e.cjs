const { chromium } = require("@playwright/test");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    channel: process.env.BROWSER || "chrome",
    headless: true,
  });
  try {
    const base = "http://127.0.0.1:" + (process.env.CHECK_PORT || 8765);
    const file = require("node:path").resolve(
      process.env.CHECK_DIR ||
        require("node:path").join(__dirname, "../../.data"),
      ".operator-token",
    );
    const password = require("node:fs").readFileSync(file, "utf8").trim();
    const p = await browser.newPage({
      viewport: { width: 1440, height: 980 },
      httpCredentials: { username: "operator", password, origin: base },
    });
    const errors = [];
    p.on("pageerror", (e) => {
      console.log(e.stack);
      errors.push(e.message);
    });
    const state = async () => (await p.request.get(base + "/api/state")).json();
    const d = await state();
    assert.equal(d.config.worker.provider, "mock");
    assert.equal(d.config.supervisor.provider, "mock");
    await p.goto(base + "/docs");
    await p.locator("#reference .opblock").first().waitFor({ timeout: 10000 });
    await p.goto(base);
    const button = (name) =>
      p
        .getByRole("button", { name, exact: true })
        .first()
        .click({ timeout: 20000 });
    await p.getByText("Connected", { exact: true }).waitFor({ timeout: 6000 });
    if (process.argv.includes("--demo")) {
      const ids = [];
      for (const [objective, demo] of [
        ["Train a GridWorld navigation policy", "training"],
        ["Repair an incomplete grid route", "revision"],
        ["Validate a shortest path across a grid", "navigation"],
      ]) {
        const r = await p.request.post(base + "/api/tasks", {
          headers: { "X-Control": "1" },
          data: { objective, demo },
        });
        assert.equal(r.status(), 200);
        ids.push((await r.json()).id);
      }
      const completed = async () => {
        const tasks = (await state()).tasks;
        return ids.every((k) =>
          tasks.some((t) => t.id === k && t.state === "COMPLETED"),
        );
      };
      for (let i = 0; i < 100 && !(await completed()); i++)
        await p.waitForTimeout(500);
      assert.ok(
        await completed(),
        "Demo tasks did not complete within 50 seconds",
      );
    }
    if (process.argv.includes("--exercise")) {
      await button("New task");
      await p
        .locator("textarea[name=objective]")
        .fill("Check the grid route with operator approval");
      await p.locator("input[name=approval]").check();
      await button("Create task");
      await button("Approve once");
      await p.locator(".modal .COMPLETED").waitFor({ timeout: 10000 });
      await button("Close");
      await button("History");
      await button("Replay");
      await button("Live");
      await button("Experiments");
      await p
        .getByRole("link", { name: /Checkpoint/ })
        .first()
        .waitFor({ timeout: 5000 });
      await button("Code & artifacts");
      await p
        .getByText("route.txt", { exact: true })
        .first()
        .click({ timeout: 5000 });
      await p
        .getByText("RRRDDD", { exact: true })
        .first()
        .waitFor({ timeout: 5000 });
      await button("Experiments");
      await p.getByLabel("Training seeds").fill("11, 22, 33");
      await button("Start study");
      await p
        .getByText("3 / 3 evaluated", { exact: true })
        .first()
        .waitFor({ timeout: 30000 });
      await p.screenshot({ path: ".test-study.png" });
      await button("Settings");
      await p
        .getByText(/CartPole PPO/)
        .first()
        .waitFor({ timeout: 6000 });
      const local = p.getByRole("button", { name: "Ollama pair" });
      if (await local.isEnabled()) {
        await local.click();
        assert.equal(
          await p
            .locator("main details select")
            .first()
            .inputValue({ timeout: 4000 }),
          "ollama",
        );
        await button("Mock pair");
      }
      for (const title of [
        "Tasks",
        "Conversations",
        "Usage & costs",
        "Memory",
        "Settings",
        "Agents",
        "Overview",
      ]) {
        await p
          .locator('aside button[title="' + title + '"]')
          .click({ timeout: 5000 });
        await p.waitForTimeout(200);
      }
    }
    await p.waitForTimeout(1000);
    await p.screenshot({ path: ".test-desktop.png" });
    await p.setViewportSize({ width: 390, height: 844 });
    await p.waitForTimeout(400);
    await p.screenshot({ path: ".test-mobile.png" });
    assert.equal(
      await p.evaluate(() => document.documentElement.scrollWidth),
      390,
    );
    assert.deepEqual(errors, []);
    console.log(
      (await state()).tasks.map((t) => [t.objective, t.state, t.tokens]),
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
