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
          data: { objective, demo, negotiate: demo === "revision" },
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
      assert.equal(
        (await state()).tasks.find((t) => t.id === ids[1]).exchanges[0].ruling
          .decision,
        "adopt",
      );
    }
    if (process.argv.includes("--exercise")) {
      await button("World Models");
      await p.getByText(/^Synthetic test data/).waitFor({ timeout: 10000 });
      const figure = (label) =>
        p
          .locator("dt", { hasText: label })
          .locator("xpath=following-sibling::dd[1]")
          .innerText();
      await p.getByLabel("Starting moment", { exact: true }).fill("10");
      await p.getByLabel("Forecast length", { exact: true }).fill("5");
      // Made-up forecasts drift by 0.4 mm a step on every axis.
      assert.equal(await figure("Prediction error, per axis"), "2.0 mm");
      assert.equal(await figure("Real movement"), "33.5 mm");
      await button("Shuffled actions");
      assert.equal(await figure("Prediction error, per axis"), "7.0 mm");
      await button("Real actions");
      await p
        .getByLabel("Actions given to the model")
        .selectOption({ label: "Hold" });
      await p.getByText(/never carried out/).waitFor({ timeout: 3000 });
      assert.equal(await p.getByText("Real movement").count(), 0);
      assert.equal(await p.getByText("Real path", { exact: true }).count(), 0);
      await p
        .getByLabel("Actions given to the model")
        .selectOption({ label: "Recorded" });
      await p.getByLabel("Recording", { exact: true }).selectOption("1");
      await button("Play");
      await p
        .getByRole("button", { name: "Play", exact: true })
        .waitFor({ timeout: 6000 });
      await p.getByText(/^Not reviewed yet/).waitFor({ timeout: 3000 });
      await button("Start review");
      await p
        .getByText("Claim accepted, with limits")
        .waitFor({ timeout: 15000 });
      await p
        .getByText(/leads of 10\.0, 10\.0, 10\.0 mm/)
        .waitFor({ timeout: 3000 });
      await p
        .getByText(/^The agent review used scripted agents/)
        .waitFor({ timeout: 3000 });
      await p.getByText("New study", { exact: true }).click();
      const begin = p.getByRole("button", { name: "Start study", exact: true });
      // GPU time needs an explicit yes, and changing the limit takes it back.
      await p.getByText(/of GPU time, cooling included/).waitFor({
        timeout: 5000,
      });
      assert.ok(await begin.isDisabled());
      await p.getByLabel(/^Allow up to/).check();
      assert.ok(await begin.isEnabled());
      await p.getByLabel("GPU limit in minutes").fill("60");
      assert.ok(await begin.isDisabled());
      await p.getByText(/will shorten the training/).waitFor({ timeout: 3000 });
      // The controller explains a comparison before anything can start.
      const compare = p.getByLabel("Compare", { exact: true });
      await compare.selectOption("encoder");
      await p
        .getByText(/with DINOv2 than with V-JEPA 2\?/)
        .waitFor({ timeout: 3000 });
      await p.getByText(/bowl error 25 steps ahead/).waitFor({ timeout: 3000 });
      await compare.selectOption("history");
      await p.getByText(/^Choose what the new version/).waitFor({
        timeout: 3000,
      });
      assert.ok(await begin.isDisabled());
      await p.getByLabel("New version", { exact: true }).fill("9");
      await p.getByText(/must be from 1 to 5/).waitFor({ timeout: 3000 });
      await p.getByLabel("New version", { exact: true }).fill("5");
      await p
        .getByText(/with 5 past frames than with 3 past frames\?/)
        .waitFor({ timeout: 3000 });
      await compare.selectOption("actions");
      await p
        .getByLabel("Recordings", { exact: true })
        .selectOption("practice");
      await p.getByText(/doesn't use the GPU/).waitFor({ timeout: 3000 });
      await begin.click();
      await p
        .getByText("Looks better", { exact: true })
        .waitFor({ timeout: 60000 });
      await p.getByText(/so it is not confirmed\.$/).waitFor({ timeout: 3000 });
      await p.getByText("What the agents said").click();
      await p.getByText(/^Which result would show/).waitFor({ timeout: 3000 });
      await p.getByText("Jobs and time").click();
      await button("Show its forecasts");
      await p
        .getByText(/^Showing the forecasts of the study/)
        .waitFor({ timeout: 10000 });
      await p.getByLabel("Starting moment", { exact: true }).fill("10");
      await p.getByLabel("Forecast length", { exact: true }).fill("5");
      assert.equal(await figure("Prediction error, per axis"), "2.0 mm");
      assert.equal(
        await p.getByText("Agent review", { exact: true }).count(),
        0,
      );
      await p.screenshot({ path: ".test-world-study.png", fullPage: true });
      // The same page shows two encoders, each with its own position reader.
      await p.getByText("New study", { exact: true }).click();
      await p
        .getByLabel("Recordings", { exact: true })
        .selectOption("practice");
      await compare.selectOption("encoder");
      await p
        .getByText(/with Encoder B \(blurred\) than with/)
        .waitFor({ timeout: 3000 });
      await begin.click();
      await p
        .getByText("Looks better with Encoder A (sharp)", { exact: true })
        .waitFor({ timeout: 60000 });
      await p
        .getByRole("button", { name: "Show its forecasts", exact: true })
        .first()
        .click();
      await p
        .getByText(/^The model using Encoder A \(sharp\) predicted/)
        .waitFor({ timeout: 10000 });
      await p.getByText(/^Each encoder has its own/).waitFor({ timeout: 3000 });
      await p.getByLabel("Starting moment", { exact: true }).fill("10");
      await p.getByLabel("Forecast length", { exact: true }).fill("5");
      assert.equal(await figure("Prediction error, per axis"), "7.0 mm");
      await button("Encoder A (sharp)");
      assert.equal(await figure("Prediction error, per axis"), "2.0 mm");
      await p.screenshot({ path: ".test-world-encoders.png", fullPage: true });
      await button("Back to the saved result");
      await p
        .getByText("Claim accepted, with limits")
        .waitFor({ timeout: 10000 });
      // A campaign counts every try, and a lucky one does not survive its repeat.
      const part = p.locator("section.world-campaigns");
      const row = (name) => part.locator("tr", { hasText: name });
      const choice = (name) => part.getByLabel(name, { exact: true });
      await part.getByText("New campaign", { exact: true }).click();
      await part.getByText(/can't be chosen yet/).waitFor({ timeout: 3000 });
      await choice("Recordings").selectOption("practice_random");
      await choice("Number of tries").fill("2");
      await part.getByText("More settings", { exact: true }).click();
      await choice("First seed").fill("10");
      await part
        .getByText(/2 tries with seeds 10 to 15/)
        .waitFor({ timeout: 3000 });
      await part.getByRole("button", { name: "Add another idea" }).click();
      const begun = part.getByRole("button", { name: "Start campaign" });
      await part
        .getByText(/^Choose what the new version/)
        .waitFor({ timeout: 3000 });
      assert.ok(await begun.isDisabled());
      await choice("New version").fill("5");
      await part
        .getByText(/Does any of 2 ideas help/)
        .waitFor({ timeout: 3000 });
      await p.screenshot({ path: ".test-world-form.png", fullPage: true });
      await begun.click();
      await part.getByText("Try 1 of 2", { exact: true }).waitFor({
        timeout: 10000,
      });
      // Only one study or campaign can be open.
      assert.equal(await p.getByText("New study", { exact: true }).count(), 0);
      await part
        .getByText("Not confirmed", { exact: true })
        .waitFor({ timeout: 90000 });
      await part
        .getByText(/^Not confirmed\. In try 2 of 2, the model/)
        .waitFor({ timeout: 3000 });
      assert.match(await row("Try 1:").innerText(), /Not better/);
      assert.match(
        await row("Try 2:").innerText(),
        /25\.0 mm[\s\S]*Looks better/,
      );
      assert.match(
        await row("Repeat of try 2").innerText(),
        /Does not hold[\s\S]*Hidden/,
      );
      assert.equal(await row("Test recordings").count(), 0);
      await part
        .getByRole("button", { name: "Show the forecasts of try 2" })
        .click();
      await p
        .getByText(/^Showing the forecasts of the study from \d/)
        .waitFor({ timeout: 10000 });
      await button("Back to the saved result");
      await p.screenshot({ path: ".test-world-luck.png", fullPage: true });
      // A single finished study can be repeated once. This one holds, so the test set opens.
      const studies = p.locator("section", {
        has: p.getByRole("heading", { name: "Studies", exact: true }),
      });
      await studies.getByText("New study", { exact: true }).click();
      await studies
        .getByLabel("Recordings", { exact: true })
        .selectOption("practice");
      await begin.click();
      await studies
        .getByText("Looks better", { exact: true })
        .waitFor({ timeout: 60000 });
      await studies.getByText("Repeat it on new recordings").click();
      await button("Repeat once");
      await part
        .getByText("Confirmed", { exact: true })
        .waitFor({ timeout: 90000 });
      assert.match(await row("Repeat of try 1").innerText(), /Holds/);
      assert.match(
        await row("Test recordings").innerText(),
        /Holds[\s\S]*Hidden/,
      );
      await studies
        .getByText(/^A campaign has since repeated this study\. The result was/)
        .waitFor({ timeout: 3000 });
      const evidence = p.waitForEvent("download", { timeout: 15000 });
      await part.getByRole("button", { name: "Verify & export ZIP" }).click();
      assert.match((await evidence).suggestedFilename(), /^research-\w+\.zip$/);
      await p.screenshot({ path: ".test-world.png", fullPage: true });
      await p.setViewportSize({ width: 390, height: 844 });
      assert.equal(
        await p.evaluate(() => document.documentElement.scrollWidth),
        390,
      );
      await p.screenshot({ path: ".test-world-mobile.png", fullPage: true });
      await p.setViewportSize({ width: 1440, height: 980 });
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
      await button("Research Center");
      await button("Run one round");
      await p.getByText("Verified comparison").waitFor({ timeout: 20000 });
      await button("Prepare fresh seeds");
      assert.equal(
        await p.locator('input[name="seeds"]').inputValue(),
        "34, 35, 36",
      );
      await button("Close setup");
      await p.getByRole("slider").fill("3");
      await p.screenshot({ path: ".test-research.png", fullPage: true });
      await p.setViewportSize({ width: 390, height: 844 });
      assert.equal(
        await p.evaluate(() => document.documentElement.scrollWidth),
        390,
      );
      await p.setViewportSize({ width: 1440, height: 980 });
      await button("New experiment");
      await p
        .getByLabel("Minimum final evaluation", { exact: false })
        .fill("11");
      await button("Create task");
      await p.locator(".modal .COMPLETED").waitFor({ timeout: 20000 });
      await p
        .getByText(/Required experiment · grid · Independent replay/)
        .first()
        .waitFor({ timeout: 4000 });
      await button("Close");
      await button("Research Center");
      if (await p.getByText("New comparison", { exact: true }).isVisible())
        await button("New comparison");
      await p.locator('input[name="seeds"]').fill("7");
      await p
        .getByText("Automate follow-up rounds and specialist reviews")
        .click();
      await p.locator('input[name="rates"]').fill("0.7");
      await p.locator('input[name="replicate"]').check();
      await p.locator('input[name="panel"]').check();
      await p.locator('input[name="negotiate"]').check();
      await button("Run 3 rounds");
      await p.getByText(/Fresh-seed confirmation/).waitFor({ timeout: 30000 });
      await p
        .getByText("Statistical audit", { exact: true })
        .waitFor({ timeout: 10000 });
      await p
        .getByText("Repeat this pair", { exact: true })
        .waitFor({ timeout: 10000 });
      await p
        .getByText("Evidence negotiation", { exact: true })
        .last()
        .waitFor({ timeout: 5000 });
      await p.screenshot({ path: ".test-confirmation.png", fullPage: true });
      const bundle = p.waitForEvent("download", { timeout: 10000 });
      await button("Verify & export ZIP");
      assert.match((await bundle).suggestedFilename(), /^research-\w+\.zip$/);
      await button("Model Registry");
      await p.locator("main details summary").first().click({ timeout: 8000 });
      const download = p.waitForEvent("download", { timeout: 8000 });
      await button("Verify & download");
      assert.match((await download).suggestedFilename(), /^q-\d+\.json$/);
      await button("Simulation Lab");
      if (d.simulation?.reach) {
        await button("Run reach benchmark");
        await p.getByText("Kinematics checked").waitFor({ timeout: 20000 });
        await p.getByLabel("Simulation time").fill("24");
        const files = p.waitForEvent("download", { timeout: 10000 });
        await button("Verify & export simulation");
        assert.match(
          (await files).suggestedFilename(),
          /^simulation-\w+\.zip$/,
        );
        await p.screenshot({ path: ".test-simulation.png", fullPage: true });
        await p.setViewportSize({ width: 390, height: 844 });
        assert.equal(
          await p.evaluate(() => document.documentElement.scrollWidth),
          390,
        );
        await p.setViewportSize({ width: 1440, height: 980 });
      }
      if (d.simulation?.reach_study) {
        await button("Run adaptive study");
        await p
          .getByText("Reproduce this study", { exact: true })
          .waitFor({ timeout: 90000 });
        await p
          .getByText("Reduction in mean tip error", { exact: true })
          .waitFor({ timeout: 5000 });
        const downloadStudy = p.waitForEvent("download", { timeout: 15000 });
        await button("Verify & export simulation");
        assert.match(
          (await downloadStudy).suggestedFilename(),
          /^simulation-\w+\.zip$/,
        );
        await p.screenshot({ path: ".test-adaptive.png", fullPage: true });
        await p.setViewportSize({ width: 390, height: 844 });
        assert.equal(
          await p.evaluate(() => document.documentElement.scrollWidth),
          390,
        );
        await p.setViewportSize({ width: 1440, height: 980 });
      }
      await button("Memory");
      await p.getByLabel("Search notes").fill("alternate-start");
      await p.getByLabel("Memory source").selectOption("task");
      await p
        .locator("main .tile")
        .filter({ hasText: /alternate-start/ })
        .first()
        .click({ timeout: 5000 });
      await button("Add linked note");
      await p
        .getByLabel("Note text")
        .fill("Review these training seeds again.");
      await button("Save note");
      await p
        .getByText("Edit memory", { exact: true })
        .waitFor({ timeout: 5000 });
      await p.getByLabel("Memory source").selectOption("operator");
      await p
        .locator("main .tile")
        .filter({ hasText: /Review these training seeds/ })
        .waitFor({ timeout: 5000 });
      await p.getByRole("button", { name: /View source task/ }).click();
      await p.locator(".modal").waitFor({ timeout: 5000 });
      await button("Close");
      await p.route("**/api/runtime", (route) =>
        route.fulfill({ json: { models: [], hosted_enabled: true } }),
      );
      await p.route("**/api/providers/*/models", (route) =>
        route.fulfill({
          json: {
            models: route.request().url().includes("openai")
              ? ["gpt-6.3-astra", "another-model"]
              : ["deepseek-v4-pro"],
            session: true,
          },
        }),
      );
      await button("Settings");
      for (const [label, role, model] of [
        ["OpenAI", "worker", "gpt-6.3-astra"],
        ["DeepSeek", "supervisor", "deepseek-v4-pro"],
      ]) {
        await p.getByLabel(label + " API key").fill("fixture-only");
        await button("Load " + label + " models");
        await p
          .getByRole("dialog")
          .getByRole("button", { name: new RegExp(model) })
          .click();
        assert.equal(
          await p.getByLabel(role + " model", { exact: true }).inputValue(),
          model,
        );
        assert.equal(await p.getByLabel(label + " API key").inputValue(), "");
      }
      await p.screenshot({ path: ".test-pair.png", fullPage: true });
      await p.unroute("**/api/runtime");
      await p.unroute("**/api/providers/*/models");
      await button("Overview");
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
        if (title === "Usage & costs") {
          await p
            .getByText("Compute usage", { exact: true })
            .waitFor({ timeout: 5000 });
          await p.getByLabel("Compute task").selectOption({ index: 1 });
          await p
            .getByText("GPU 0 slot time", { exact: true })
            .waitFor({ timeout: 5000 });
          await p
            .getByText("Spending limits", { exact: true })
            .waitFor({ timeout: 5000 });
          await p
            .getByText("Today (UTC)", { exact: true })
            .first()
            .waitFor({ timeout: 5000 });
        }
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
