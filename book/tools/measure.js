// measure.js: open the public app, press each sample 3 times, print the status line (ms + backend) of each run
const BASE = "https://soul-brews-studio.github.io/rasi-web/";
const task = await useTaskSpace("rasi-web book captures");
const page = task.page("p1");
const samples = ["คนตัวอย่าง", "ผังลายมือจากตำรา", "ผังนวางศ์", "หน้าที่มี 3 ผัง"];
for (const flag of ["", "?ep=wasm", "?fp32"]) {
  await page.goto(BASE + flag);
  for (const s of samples) {
    const ms = [];
    let line = "";
    for (let i = 0; i < 3; i++) {
      await page.evaluate(() => { document.querySelector('#status').textContent = ''; });
      if (i === 0) await page.click(`text=${s}`); else await page.click("text=อ่านใหม่");
      await page.waitForFunction(() => / ms · /.test(document.querySelector('#status').textContent), undefined, {timeout: 180000});
      line = await page.evaluate(() => document.querySelector('#status').textContent);
      ms.push(+line.match(/(\d+) ms/)[1]);
    }
    console.log(`${flag || "(default)"} | ${s} | runs ${ms.join(", ")} ms | ${line.split(" · ").slice(-3).join(" · ")}`);
  }
}
const keys = await page.evaluate(async () => (await (await caches.open('rasi-models-v1')).keys()).map(r => r.url.replace(location.origin, '')));
console.log("Cache API rasi-models-v1:", keys.join("  "));
