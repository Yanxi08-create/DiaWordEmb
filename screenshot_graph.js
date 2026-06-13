const path = require("path");

(async () => {
  const { chromium } = require("./frontend/node_modules/playwright");
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });

  // 截图 diabetes 图
  await page.goto("http://127.0.0.1:5173", { waitUntil: "networkidle" });
  await page.waitForSelector(".chart-area canvas", { timeout: 15000 });
  await page.waitForTimeout(4000);
  await page.screenshot({ path: path.resolve(__dirname, "graph_diabetes.png"), fullPage: false });
  console.log("diabetes done");

  // 切换到 lung_cancer
  await page.click(".disease-pill:nth-child(2)");  // lung_cancer is 2nd pill
  await page.waitForTimeout(4000);
  await page.screenshot({ path: path.resolve(__dirname, "graph_lung_cancer.png"), fullPage: false });
  console.log("lung_cancer done");

  // 切换到 hepatitis
  await page.click(".disease-pill:nth-child(3)");
  await page.waitForTimeout(4000);
  await page.screenshot({ path: path.resolve(__dirname, "graph_hepatitis.png"), fullPage: false });
  console.log("hepatitis done");

  await browser.close();
  console.log("All done");
})();
